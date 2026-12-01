"""
The flight-price regression: candidate models, honest evaluation, and the quality gate.

Used by 02_regression_mlflow/train_regression.py now, and by the Airflow DAG (Phase 8) later,
so the weekly retraining applies exactly the same rules.

How models are judged (the Phase 3 finding behind it): every (from, to, class, agency)
combination has one fixed price, so a random row split would put the same combination in both
train and test, and any model would look perfect by remembering it. Instead we hold out whole
COMBINATIONS: the model must price a combination it has never seen on a route it knows.
That matches real use (e.g. an agency starts selling a class on a route) and can't be faked by memory.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from voyage.features import KEYS

SEED = 42


# ---------------------------------------------------------------------------- baselines
class RateCardRegressor(BaseEstimator, RegressorMixin):
    """Baseline a travel agent could apply by hand: price = (average price per km of the class)
    × distance. Ignores which cities and which agency."""

    def fit(self, X, y, sample_weight=None):
        d = pd.DataFrame({"cls": X["flightType"].to_numpy(),
                          "per_km": np.asarray(y) / X["distance"].to_numpy(),
                          "w": np.ones(len(X)) if sample_weight is None else sample_weight})
        self.rate_ = {c: float(np.average(g["per_km"], weights=g["w"])) for c, g in d.groupby("cls")}
        self.default_ = float(np.average(d["per_km"], weights=d["w"]))
        return self

    def predict(self, X):
        rate = X["flightType"].map(self.rate_).fillna(self.default_).to_numpy(dtype=float)
        return rate * X["distance"].to_numpy(dtype=float)


# ---------------------------------------------------------------------------- candidates
def _onehot(cols, dense=False, numeric=()):
    parts = [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense), list(cols))]
    if numeric:
        parts.append(("num", "passthrough", list(numeric)))
    return ColumnTransformer(parts)


@dataclass
class Candidate:
    name: str
    kind: str              # "baseline" or "model"
    params: dict
    make: Callable[[], Pipeline]
    explain: str


def candidates() -> list[Candidate]:
    """Every pipeline ends in a step called "model", so they all train the same way:
    pipe.fit(X, y, model__sample_weight=n)."""
    cands = [
        Candidate("mean_price", "baseline", {"strategy": "mean"},
                  lambda: Pipeline([("model", DummyRegressor(strategy="mean"))]),
                  "Always predict the average price"),
        Candidate("rate_card", "baseline", {"rule": "class price per km × distance"},
                  lambda: Pipeline([("model", RateCardRegressor())]),
                  "Average price per km of the class × distance"),
        Candidate("linear", "model", {"alpha": 1.0, "inputs": "from, to, class, agency (one-hot) + distance"},
                  lambda: Pipeline([("prep", _onehot(["from", "to", "flightType", "agency"], numeric=["distance"])),
                                    ("model", Ridge(alpha=1.0))]),
                  "Price = sum of a value per city, class, agency, plus a value per km"),
        Candidate("log_linear_route", "model", {"alpha": 0.001, "inputs": "route, class, agency (one-hot)",
                                                "target": "log(price)"},
                  lambda: Pipeline([("prep", _onehot(["route", "flightType", "agency"])),
                                    ("model", TransformedTargetRegressor(
                                        regressor=Ridge(alpha=0.001), func=np.log, inverse_func=np.exp))]),
                  "Price = base price of the directed route × class factor × agency factor"),
        Candidate("random_forest", "model", {"n_estimators": 500, "inputs": "from, to, route, class, agency + distance"},
                  lambda: Pipeline([("prep", _onehot(["from", "to", "route", "flightType", "agency"],
                                                     numeric=["distance"])),
                                    ("model", RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1))]),
                  "Average of 500 decision trees"),
    ]
    for lr, leaves in [(0.05, 7), (0.1, 7), (0.05, 31)]:
        cands.append(Candidate(
            f"gradient_boosting_lr{lr}_leaves{leaves}", "model",
            {"learning_rate": lr, "max_iter": 1000, "max_leaf_nodes": leaves,
             "inputs": "from, to, route, class, agency + distance"},
            lambda lr=lr, leaves=leaves: Pipeline([
                ("prep", _onehot(["from", "to", "route", "flightType", "agency"], dense=True, numeric=["distance"])),
                ("model", HistGradientBoostingRegressor(learning_rate=lr, max_iter=1000, max_leaf_nodes=leaves,
                                                        random_state=SEED))]),
            "Trees added one after another, each fixing the previous ones' errors"))
    return cands


# ---------------------------------------------------------------------------- metrics
def metrics(y_true, y_pred, weight=None) -> dict:
    """MAE, RMSE, R² and MAPE, weighted by flight legs sold (so: per flight leg)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    w = np.ones_like(y_true) if weight is None else np.asarray(weight, float)
    err = y_pred - y_true
    mse = np.average(err ** 2, weights=w)
    var = np.average((y_true - np.average(y_true, weights=w)) ** 2, weights=w)
    return {"mae": float(np.average(np.abs(err), weights=w)),
            "rmse": float(np.sqrt(mse)),
            "r2": float(1 - mse / var),
            "mape_pct": float(np.average(np.abs(err) / y_true, weights=w) * 100)}


def fit(pipe: Pipeline, X, y, w) -> Pipeline:
    return pipe.fit(X, y, model__sample_weight=w)


# ---------------------------------------------------------------------------- splits
def combo_ids(combos: pd.DataFrame) -> pd.Series:
    return combos[KEYS].astype(str).agg(" | ".join, axis=1)


def route_ids(combos: pd.DataFrame) -> pd.Series:
    return combos["from"].astype(str) + " > " + combos["to"].astype(str)


def train_test_split_combos(combos: pd.DataFrame, test_size=0.2, seed=SEED):
    """Hold out 20% of the COMBINATIONS (not rows) as the final test set."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(combos, groups=combo_ids(combos)))
    return combos.iloc[tr].reset_index(drop=True), combos.iloc[te].reset_index(drop=True)


def cross_validate(cand: Candidate, X, y, w, groups, n_splits=5) -> tuple[dict, np.ndarray, float]:
    """Out-of-fold predictions: each combination is predicted by a model that never saw its group."""
    oof = np.zeros(len(X))
    t0 = time.perf_counter()
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        pipe = fit(cand.make(), X.iloc[tr], y[tr], w[tr])
        oof[te] = pipe.predict(X.iloc[te])
    return metrics(y, oof, w), oof, time.perf_counter() - t0


# ---------------------------------------------------------------------------- quality gate
def quality_gate(candidate_rmse: float, baseline_rmse: float, champion_rmse: float | None,
                 min_gain_vs_baseline=0.5, max_loss_vs_champion=0.50) -> tuple[bool, list[str]]:
    """Should the new model replace the one in service? Both rules must pass:
      1. it beats the best simple baseline's test RMSE by at least 50%;
      2. it is no more than 5% worse than the current champion (if there is one).
    Returns (passed, reasons)."""
    reasons = []
    ok1 = candidate_rmse <= baseline_rmse * (1 - min_gain_vs_baseline)
    reasons.append(f"{'PASS' if ok1 else 'FAIL'}: RMSE {candidate_rmse:.2f} vs best baseline {baseline_rmse:.2f} "
                   f"(must be ≤ {baseline_rmse * (1 - min_gain_vs_baseline):.2f})")
    ok2 = True
    if champion_rmse is None:
        reasons.append("PASS: no champion yet")
    else:
        ok2 = candidate_rmse <= champion_rmse * (1 + max_loss_vs_champion)
        reasons.append(f"{'PASS' if ok2 else 'FAIL'}: RMSE {candidate_rmse:.2f} vs champion {champion_rmse:.2f} "
                       f"(must be ≤ {champion_rmse * (1 + max_loss_vs_champion):.2f})")
    return ok1 and ok2, reasons
