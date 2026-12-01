"""
The flight-price retraining pipeline as separate steps (Phase 8).

Used by BOTH:
  * the Airflow DAG (06_airflow/dags/flight_price_retraining.py): one task per step, on a schedule;
  * the manual script (02_regression_mlflow/train_regression.py): all steps in one go, plus charts.
So scheduled and manual training can never follow different rules.

Steps
  check_new_data   is flights.csv different from the data the champion was trained on?
  validate_data    the data contract (voyage.data.validate); stops the pipeline if broken
  train_and_log    cross-validate candidates, choose, test, refit on all data, log everything to MLflow
  quality_gate     may this model replace the champion?
  register         new registry version; if it passed the gate, move the "champion" alias to it
  export_champion  write the champion from the registry to models/flight_price/ for the API image

Between steps only small facts travel (run id, metrics). The model itself travels through MLflow:
logged by train_and_log, registered from its run, loaded back from the registry by export_champion.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from voyage import data, features, regression

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
REGISTERED_NAME = "flight-price-regressor"
# Types skops may rebuild beyond its safe list (each reviewed):
#   scikit-learn's own tree storage (tree models, Phase 4), and our own rate-card baseline
#   (a dict of prices per km; only ever "chosen" when the pipeline is told to try baselines alone,
#   found by tests/test_pipeline.py in Phase 8).
TRUSTED_TYPES = ["sklearn.tree._tree.Tree",
                 "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
                 "voyage.regression.RateCardRegressor"]


def _mlflow(tracking_uri: str):
    import mlflow
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    mlflow.set_tracking_uri(tracking_uri)
    return mlflow


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo: Path) -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else "not a git repository"
    except (FileNotFoundError, NotADirectoryError):
        return "git not available"


def champion(tracking_uri: str) -> dict | None:
    """The registry version holding the 'champion' alias, with its run's test RMSE and data fingerprint."""
    from mlflow.tracking import MlflowClient
    _mlflow(tracking_uri)
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(REGISTERED_NAME, "champion")
    except Exception:  # noqa: BLE001 - nothing registered yet
        return None
    run = client.get_run(mv.run_id)
    return {"version": mv.version, "run_id": mv.run_id, "test_rmse": run.data.metrics.get("test_rmse"),
            "data_sha256": run.data.tags.get("data_sha256")}


# ---------------------------------------------------------------------------- 1. new data?
def check_new_data(raw_dir: Path, tracking_uri: str) -> dict:
    sha = file_sha256(Path(raw_dir) / "flights.csv")
    champ = champion(tracking_uri)
    seen = champ["data_sha256"] if champ else None
    return {"data_sha256": sha, "champion_version": champ["version"] if champ else None,
            "champion_data_sha256": seen, "changed": sha != seen}


# ---------------------------------------------------------------------------- 2. data contract
def validate_data(raw_dir: Path) -> dict:
    users, flights, hotels = data.load_all(Path(raw_dir))
    problems = data.validate(users, flights, hotels)
    if problems:
        raise ValueError(f"data contract broken: {problems}")
    return {"users": len(users), "flights": len(flights), "hotels": len(hotels),
            "combinations": int(flights.groupby(features.KEYS).ngroups)}


# ---------------------------------------------------------------------------- 3. train
def train_and_log(raw_dir: Path, tracking_uri: str, experiment: str = "flight-price",
                  run_name: str | None = None, only: list[str] | None = None, tags: dict | None = None,
                  repo: Path | None = None, log: Callable[[str], None] = print) -> tuple[dict, dict]:
    """Cross-validate the candidates, pick the best, score it once on the held-out test set, refit it on
    all data and log the final model to MLflow (NOT registered yet).

    only: restrict to these candidate names (e.g. ["rate_card"] to demonstrate a failing gate).
    Returns (summary, extras): summary is small and JSON-safe (for Airflow); extras holds the tables
    and fitted model the manual script needs for its charts.
    """
    from mlflow.models import infer_signature
    mlflow = _mlflow(tracking_uri)
    mlflow.set_experiment(experiment)
    flights = data.load_flights(Path(raw_dir))
    combos = features.combo_table(flights)
    train, test = regression.train_test_split_combos(combos)
    Xtr, ytr, wtr = features.prepare(train), train["price"].to_numpy(), train["n"].to_numpy()
    Xte, yte, wte = features.prepare(test), test["price"].to_numpy(), test["n"].to_numpy()
    cands = [c for c in regression.candidates() if only is None or c.name in only]
    if not cands:
        raise ValueError(f"no candidates match {only}")
    sha = file_sha256(Path(raw_dir) / "flights.csv")
    run_name = run_name or "train-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log(f"Data: {len(flights):,} legs → {len(combos)} combinations; train {len(train)} / test {len(test)}")

    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.set_tags({"stage": "training", "data_sha256": sha,
                         "git_commit": git_commit(repo) if repo else "unknown",
                         "split": "20% of combinations held out (GroupShuffleSplit, seed 42)",
                         "cv": "5-fold GroupKFold by combination; stress test: by route", **(tags or {})})
        mlflow.log_params({"n_flight_legs": len(flights), "n_combinations": len(combos),
                           "n_train_combinations": len(train), "n_test_combinations": len(test),
                           "features": ", ".join(features.FEATURES), "target": features.TARGET,
                           "candidates": ", ".join(c.name for c in cands)})
        rows = []
        for cand in cands:
            with mlflow.start_run(run_name=cand.name, nested=True):
                cv, _, secs = regression.cross_validate(cand, Xtr, ytr, wtr, regression.combo_ids(train))
                stress, _, _ = regression.cross_validate(cand, Xtr, ytr, wtr, regression.route_ids(train))
                mlflow.set_tags({"kind": cand.kind, "explanation": cand.explain})
                mlflow.log_params(cand.params)
                mlflow.log_metrics({f"cv_{k}": v for k, v in cv.items()})
                mlflow.log_metrics({f"route_{k}": v for k, v in stress.items()})
                mlflow.log_metric("cv_seconds", secs)
            rows.append({"candidate": cand.name, "kind": cand.kind, **{f"cv_{k}": v for k, v in cv.items()},
                         **{f"route_{k}": v for k, v in stress.items()}, "cv_seconds": round(secs, 1)})
            log(f"  {cand.name:<36} CV MAE {cv['mae']:7.1f}  RMSE {cv['rmse']:7.1f}  R² {cv['r2']:.4f}"
                f" | unseen route MAE {stress['mae']:6.1f}  ({secs:.1f}s)")
        cv = pd.DataFrame(rows)

        pool = cv[cv["kind"] == "model"] if (cv["kind"] == "model").any() else cv
        best = pool.sort_values("cv_rmse").iloc[0]["candidate"]
        cand = next(c for c in cands if c.name == best)
        pred_te = regression.fit(cand.make(), Xtr, ytr, wtr).predict(Xte)
        test_m = regression.metrics(yte, pred_te, wte)
        baselines = {}      # baselines are always scored on the test set, even if not in `only`
        for b in [c for c in regression.candidates() if c.kind == "baseline"]:
            bp = regression.fit(b.make(), Xtr, ytr, wtr).predict(Xte)
            baselines[b.name] = (regression.metrics(yte, bp, wte), bp)
        best_base = min(baselines, key=lambda k: baselines[k][0]["rmse"])

        Xall, yall, wall = features.prepare(combos), combos["price"].to_numpy(), combos["n"].to_numpy()
        final = regression.fit(cand.make(), Xall, yall, wall)
        fit_all = regression.metrics(yall, final.predict(Xall), wall)
        mlflow.log_params({"chosen_model": best, **{f"chosen_{k}": v for k, v in cand.params.items()}})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
        mlflow.log_metrics({f"baseline_{best_base}_test_{k}": v for k, v in baselines[best_base][0].items()})
        mlflow.log_metric("best_baseline_test_rmse", baselines[best_base][0]["rmse"])
        mlflow.log_metrics({f"fit_all_{k}": v for k, v in fit_all.items()})
        mlflow.sklearn.log_model(final, name="model", input_example=Xall.head(3),
                                 signature=infer_signature(Xall.head(50), final.predict(Xall.head(50))),
                                 skops_trusted_types=TRUSTED_TYPES)
        log(f"Chosen: {best} → TEST MAE {test_m['mae']:.2f}, RMSE {test_m['rmse']:.2f}, "
            f"R² {test_m['r2']:.4f}, MAPE {test_m['mape_pct']:.2f}% | best baseline {best_base} "
            f"RMSE {baselines[best_base][0]['rmse']:.2f}")

    summary = {"run_id": parent.info.run_id, "run_name": run_name, "chosen_model": best, "params": cand.params,
               "test_metrics": test_m, "fit_all_metrics": fit_all, "best_baseline": best_base,
               "best_baseline_test_rmse": baselines[best_base][0]["rmse"],
               "baselines_test": {k: v[0] for k, v in baselines.items()}, "data_sha256": sha,
               "n_combinations": len(combos), "n_train": len(train), "n_test": len(test)}
    extras = {"cv": cv, "train": train, "test": test, "pred_test": pred_te,
              "rate_card_pred_test": baselines["rate_card"][1], "final_model": final, "flights": flights}
    return summary, extras


# ---------------------------------------------------------------------------- 4. gate
def quality_gate(tracking_uri: str, test_rmse: float, baseline_rmse: float) -> dict:
    champ = champion(tracking_uri)
    passed, reasons = regression.quality_gate(test_rmse, baseline_rmse, champ["test_rmse"] if champ else None)
    return {"passed": passed, "reasons": reasons, "champion_version": champ["version"] if champ else None}


# ---------------------------------------------------------------------------- 5. register
def register(tracking_uri: str, run_id: str, passed: bool, model_type: str, reasons: list[str]) -> str:
    """Every trained model gets a registry version (for the record); only one that passed the gate
    gets the 'champion' alias, i.e. goes into service."""
    from mlflow.tracking import MlflowClient
    mlflow = _mlflow(tracking_uri)
    mv = mlflow.register_model(f"runs:/{run_id}/model", REGISTERED_NAME)
    client = MlflowClient()
    client.set_model_version_tag(REGISTERED_NAME, mv.version, "quality_gate", "passed" if passed else "failed")
    client.set_model_version_tag(REGISTERED_NAME, mv.version, "model_type", model_type)
    client.set_model_version_tag(REGISTERED_NAME, mv.version, "gate_reasons", " | ".join(reasons))
    client.set_tag(run_id, "quality_gate", "passed" if passed else "failed")
    if passed:
        client.set_registered_model_alias(REGISTERED_NAME, "champion", mv.version)
    return mv.version


# ---------------------------------------------------------------------------- 6. export
def export_champion(tracking_uri: str, raw_dir: Path, out_dir: Path) -> dict:
    """Load the champion FROM THE REGISTRY and write what the API image needs: model.skops,
    model_card.json, catalog.json. models/flight_price/ therefore always equals the registry's champion."""
    import skops.io as sio
    from mlflow.tracking import MlflowClient
    mlflow = _mlflow(tracking_uri)
    champ = champion(tracking_uri)
    if champ is None:
        raise RuntimeError("no champion to export")
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_NAME}@champion")
    run = MlflowClient().get_run(champ["run_id"])
    m, p, t = run.data.metrics, run.data.params, run.data.tags
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sio.dump(model, out_dir / "model.skops")
    card = {
        "trained_at": dt.datetime.fromtimestamp(run.info.start_time / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mlflow_run_id": champ["run_id"], "registered_model": REGISTERED_NAME,
        "registered_version": champ["version"], "chosen_model": p.get("chosen_model"),
        "params": {k.removeprefix("chosen_"): v for k, v in p.items() if k.startswith("chosen_") and k != "chosen_model"},
        "features": features.FEATURES,
        "test_metrics": {k.removeprefix("test_"): v for k, v in m.items() if k.startswith("test_")},
        "fit_all_metrics": {k.removeprefix("fit_all_"): v for k, v in m.items() if k.startswith("fit_all_")},
        "data_sha256": t.get("data_sha256"), "git_commit": t.get("git_commit"),
        "trusted_types": TRUSTED_TYPES, "skops_file": "model.skops",
    }
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    flights = data.load_flights(Path(raw_dir))
    (out_dir / "catalog.json").write_text(json.dumps(features.catalog(flights), indent=2), encoding="utf-8")
    # sanity check: the written file predicts like the registry model
    reloaded = sio.load(out_dir / "model.skops", trusted=TRUSTED_TYPES)
    X = features.prepare(features.combo_table(flights))
    same = bool(np.allclose(model.predict(X), reloaded.predict(X)))
    if not same:
        raise RuntimeError("exported file does not reproduce the registry model")
    return {"version": champ["version"], "out_dir": str(out_dir), "identical_to_registry": same}
