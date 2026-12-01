"""
Phase 4 (rewired in Phase 8): train the flight-price model by hand, with charts.

    <venv python> -I 02_regression_mlflow/train_regression.py
    (the MLflow server must be running: setup/start_mlflow.ps1)

Runs exactly the same steps as the weekly Airflow pipeline, from src/voyage/pipeline.py:
  1. validate_data    the data contract (stop if broken)
  2. train_and_log    271,888 legs → 490 combinations; hold out 20% of COMBINATIONS as the test
                      set; cross-validate 2 baselines + 6 models (one MLflow child run each);
                      pick the lowest CV RMSE; score it once on the test set; refit on all data;
                      log the final model to MLflow
  3. quality_gate     ≥ 50% better than the best baseline, ≤ 5% worse than the champion
  4. register         new registry version; "champion" alias only if the gate passed
  5. export_champion  champion from the registry → models/flight_price/ for the API
...and additionally draws the 5 Phase 4 charts and writes results/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from voyage import features, pipeline, style  # noqa: E402

OUT = ROOT / "02_regression_mlflow" / "results"
IMG = ROOT / "docs" / "images"
EXPORT = ROOT / "models" / "flight_price"
RAW = ROOT / "data" / "raw"


# ---------------------------------------------------------------------------- charts
def chart_cv(cv: pd.DataFrame, winner: str) -> Path:
    d = cv.sort_values("cv_mae", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    colors = [style.AXIS if k == "baseline" else (style.DARK_BLUE if n == winner else style.BLUE)
              for n, k in zip(d["candidate"], d["kind"])]
    ax.barh(d["candidate"], d["cv_mae"], color=colors, height=0.65)
    for y, v in enumerate(d["cv_mae"]):
        ax.text(v, y, f" {v:,.1f}", va="center", fontsize=8, color=style.INK2)
    style.legend_patches(ax, {"baseline": style.AXIS, "model": style.BLUE, "chosen model": style.DARK_BLUE},
                         loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Cross-validated error on combinations the model never saw")
    ax.set_xlabel("Mean absolute error per flight leg (price units)")
    return style.save(fig, IMG / "p4_c01_cv_comparison.png")


def chart_stress(cv: pd.DataFrame) -> Path:
    d = cv[cv["kind"] == "model"].sort_values("cv_mae")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(d))
    ax.barh(y + 0.2, d["cv_mae"], height=0.38, color=style.BLUE, label="unseen combination (known route)")
    ax.barh(y - 0.2, d["route_mae"], height=0.38, color=style.ORANGE, label="unseen route (stress test)")
    for yi, (a, b) in enumerate(zip(d["cv_mae"], d["route_mae"])):
        ax.text(a, yi + 0.2, f" {a:.0f}", va="center", fontsize=8, color=style.INK2)
        ax.text(b, yi - 0.2, f" {b:.0f}", va="center", fontsize=8, color=style.INK2)
    ax.set_yticks(y, d["candidate"])
    ax.invert_yaxis()
    ax.set_title("No model wins both tests: the route-based model can't price a route it never saw")
    ax.set_xlabel("Mean absolute error per flight leg (price units)")
    ax.legend(loc="lower right")
    return style.save(fig, IMG / "p4_c02_stress_test.png")


def chart_pred_vs_actual(test: pd.DataFrame, pred: np.ndarray, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(5.8, 5.6))
    for cls in style.CLASS_ORDER:
        m = (test["flightType"] == cls).to_numpy()
        ax.scatter(test.loc[m, "price"], pred[m], s=28, color=style.CLASS_COLORS[cls], label=cls,
                   edgecolor=style.SURFACE, linewidth=0.6)
    lim = [min(test["price"].min(), pred.min()) * 0.95, max(test["price"].max(), pred.max()) * 1.03]
    ax.plot(lim, lim, color=style.MUTED, linewidth=1, linestyle="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title(f"Test set: predicted vs actual ({name})")
    ax.set_xlabel("Actual price"); ax.set_ylabel("Predicted price")
    ax.legend(title="Class", loc="upper left")
    return style.save(fig, IMG / "p4_c03_pred_vs_actual.png")


def chart_error_by_class(test: pd.DataFrame, pred: np.ndarray, base_pred: np.ndarray) -> Path:
    rows = []
    for cls in style.CLASS_ORDER:
        m = (test["flightType"] == cls).to_numpy()
        w = test.loc[m, "n"]
        rows.append((cls, np.average(np.abs(pred[m] - test.loc[m, "price"]), weights=w),
                     np.average(np.abs(base_pred[m] - test.loc[m, "price"]), weights=w)))
    d = pd.DataFrame(rows, columns=["cls", "model", "rate_card"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(d))
    ax.bar(x - 0.2, d["rate_card"], width=0.38, color=style.AXIS, label="rate-card baseline")
    ax.bar(x + 0.2, d["model"], width=0.38, color=style.BLUE, label="chosen model")
    for xi, (a, b) in enumerate(zip(d["rate_card"], d["model"])):
        ax.text(xi - 0.2, a, f"{a:.0f}", ha="center", va="bottom", fontsize=8, color=style.INK2)
        ax.text(xi + 0.2, b, f"{b:.0f}", ha="center", va="bottom", fontsize=8, color=style.INK2)
    ax.set_xticks(x, d["cls"])
    ax.set_title("Test error by class: the model vs the simple rate card")
    ax.set_ylabel("Mean absolute error (price units)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return style.save(fig, IMG / "p4_c04_error_by_class.png")


def chart_factors(pipe) -> tuple[Path | None, dict]:
    """For the log-linear model the coefficients ARE the explanation: exp(coef) is a price factor."""
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    if not hasattr(model, "regressor_") or not hasattr(model.regressor_, "coef_"):
        return None, {}
    names = prep.get_feature_names_out()
    coef = pd.Series(model.regressor_.coef_, index=[n.split("__", 1)[1] for n in names])
    out = {}
    for prefix, ref in [("flightType_", "economic"), ("agency_", "CloudFy")]:
        s = coef[coef.index.str.startswith(prefix)]
        s.index = s.index.str.replace(prefix, "", regex=False)
        out[prefix.rstrip("_")] = (np.exp(s - s[ref])).round(3).to_dict()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, (key, title) in zip(axes, [("flightType", "Class factor (economic = 1.00)"),
                                       ("agency", "Agency factor (CloudFy = 1.00)")]):
        s = pd.Series(out[key])
        if key == "flightType":
            s = s.reindex(style.CLASS_ORDER)
            colors = [style.CLASS_COLORS[c] for c in s.index]
        else:
            colors = [style.BLUE] * len(s)
        ax.bar(s.index, s.values, color=colors, width=0.6)
        for x, v in enumerate(s.values):
            ax.text(x, v, f"×{v:.2f}", ha="center", va="bottom", fontsize=9, color=style.INK2)
        ax.axhline(1, color=style.MUTED, linewidth=1, linestyle="--")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(2.0, s.max() * 1.15))
    fig.suptitle("What the chosen model learned: price = route base price × class factor × agency factor",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    return style.save(fig, IMG / "p4_c05_price_factors.png"), out


# ---------------------------------------------------------------------------- main
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    ap.add_argument("--experiment", default="flight-price")
    ap.add_argument("--no-register", action="store_true", help="track only; don't register or export")
    args = ap.parse_args()
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    facts = pipeline.validate_data(RAW)
    print(f"Data contract OK: {facts}")
    s, x = pipeline.train_and_log(RAW, args.tracking_uri, args.experiment, repo=ROOT,
                                  tags={"trigger": "manual script"})
    gate = pipeline.quality_gate(args.tracking_uri, s["test_metrics"]["rmse"], s["best_baseline_test_rmse"])
    for r in gate["reasons"]:
        print("  gate:", r)

    charts = [chart_cv(x["cv"], s["chosen_model"]), chart_stress(x["cv"]),
              chart_pred_vs_actual(x["test"], x["pred_test"], s["chosen_model"]),
              chart_error_by_class(x["test"], x["pred_test"], x["rate_card_pred_test"])]
    fpath, factors = chart_factors(x["final_model"])
    if fpath:
        charts.append(fpath)
    import mlflow
    mlflow.set_tracking_uri(args.tracking_uri)
    x["cv"].to_csv(OUT / "cv_results.csv", index=False)
    with mlflow.start_run(run_id=s["run_id"]):
        for c in charts:
            mlflow.log_artifact(str(c), artifact_path="charts")
        mlflow.log_artifact(str(OUT / "cv_results.csv"), artifact_path="reports")

    version, export = None, None
    if not args.no_register:
        version = pipeline.register(args.tracking_uri, s["run_id"], gate["passed"], s["chosen_model"], gate["reasons"])
        print(f"Registered {pipeline.REGISTERED_NAME} version {version}"
              f"{' → alias champion' if gate['passed'] else ' (gate failed: champion unchanged)'}")
        if gate["passed"]:
            export = pipeline.export_champion(args.tracking_uri, RAW, EXPORT)
            print(f"Exported champion v{export['version']} to {EXPORT.relative_to(ROOT)} "
                  f"(identical to registry: {export['identical_to_registry']})")

    report = {**{k: v for k, v in s.items()}, "registered_version": version, "quality_gate_passed": gate["passed"],
              "gate_reasons": gate["reasons"], "previous_champion_version": gate["champion_version"],
              "registered_model": pipeline.REGISTERED_NAME, "features": features.FEATURES,
              "learned_factors": factors, "export": export}
    (OUT / "regression_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    test = x["test"]
    pd.DataFrame({**test[features.KEYS + ["distance", "n"]].to_dict("list"), "actual": test["price"].to_numpy(),
                  "predicted": np.round(x["pred_test"], 2)}).to_csv(OUT / "test_predictions.csv", index=False)
    print(f"\nDone in {time.perf_counter() - t0:.0f} s. MLflow run: {s['run_id']}")


if __name__ == "__main__":
    main()
