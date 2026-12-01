"""
Phase 11: build, evaluate, track and register the hotel recommender; export it for the API.

    <venv python> -I 09_recommendation_streamlit/train_recommender.py
    <venv python> -I 09_recommendation_streamlit/train_recommender.py --approve-manual-promotion "reason…"
    (the MLflow server must be running: setup/start_mlflow.ps1)

Evaluation = predict each user's NEXT booking from their past (no peeking at the future):
  * validation: each user's second-to-last booking (users with ≥ 3 bookings), trained on earlier ones
    → choose the candidate (best hit@3, i.e. "the booked hotel was among the 3 shown");
  * test: each user's last booking, trained on everything before it → scored once;
  * every candidate excludes the hotel in the city the trip starts from (0% of real bookings), so
    8 hotels remain; a RANDOM ranking then has exact expected scores (hit@3 = 3/8 = 37.5%).
Quality gate: compared with the STRONGER of the two baselines (popularity, random), the gain in
hit@3 must have a 95% bootstrap interval above 0; and ≤ 0.01 below the champion.

If the automatic gate fails, the model is registered as "failed" and NOT promoted, unless a person
approves it with --approve-manual-promotion "<reason>": then it is promoted with that decision
recorded on the registry version (who, when, why). In Phase 11 that was done for a model served as
"your favourites", not as a prediction of the next trip (see NOTES.md).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from voyage import data, pipeline, style  # noqa: E402
from voyage.recommendation import (Recommender, bookings_table, bootstrap_diff, evaluate, holdout,  # noqa: E402
                                   random_expectation)

logging.getLogger("mlflow").setLevel(logging.WARNING)
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
IMG = ROOT / "docs" / "images"
EXPORT = ROOT / "models" / "hotel_recommender"
RAW = ROOT / "data" / "raw"
REGISTERED = "hotel-recommender"
WEIGHTS = {"origin_popularity": 0.0, "blend_0.3": 0.3, "blend_0.5": 0.5, "blend_0.7": 0.7, "personal_frequency": 1.0}
PURPOSE = ("Ranks the 9 hotels for a traveller by their OWN past stays (popular hotels from their departure "
           "city fill the gaps), never the departure city's hotel, within an optional nightly budget. "
           "It shows a traveller's favourites; it does NOT predict their next trip (no model here beats a "
           "random pick at that).")


def candidates(train: pd.DataFrame) -> tuple[dict, list[str]]:
    """name -> (kind, scoring function(user_code, origin)). Random is handled exactly, not sampled."""
    base = Recommender.fit(train, weight=0.0)
    glob = Recommender(weight=0.0, hotels=base.hotels, user_counts={}, origin_counts={}, total_counts=base.total_counts)
    out = {"global_popularity": ("baseline", glob.scores)}
    for name, w in WEIGHTS.items():
        out[name] = ("baseline" if w == 0.0 else "model", Recommender.fit(train, weight=w).scores)
    return out, base.names


def chart_validation(df: pd.DataFrame, winner: str) -> Path:
    d = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    colors = [style.DARK_BLUE if n == winner else (style.AXIS if k == "baseline" else style.BLUE)
              for n, k in zip(d["candidate"], d["kind"])]
    ax.barh(d["candidate"], d["val_hit_at_3"] * 100, color=colors, height=0.65)
    for y, v in enumerate(d["val_hit_at_3"]):
        ax.text(v * 100, y, f" {v:.1%}", va="center", fontsize=8, color=style.INK2)
    ax.axvline(37.5, color=style.INK2, linewidth=1, linestyle="--")
    ax.text(37.5, -0.95, " random pick: 37.5%", fontsize=8, color=style.INK2)
    ax.set_ylim(-1.2, len(d) - 0.4)
    style.legend_patches(ax, {"baseline": style.AXIS, "model": style.BLUE, "chosen": style.DARK_BLUE},
                         loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_xlim(0, 50)
    ax.set_title("Validation: is the next booking among the 3 hotels shown? Nothing beats a random pick")
    ax.set_xlabel("Hit rate @3 (%)")
    return style.save(fig, IMG / "p11_c01_validation.png")


def chart_hit_at_k(ranks: dict) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ks = np.arange(1, 9)
    ax.plot(ks, ks / 8 * 100, color=style.INK2, linestyle="--", linewidth=1, label="random pick (exact)")
    colors = {"chosen model": style.BLUE, "global popularity": style.ORANGE}
    for name, r in ranks.items():
        ax.plot(ks, [np.mean(r <= k) * 100 for k in ks], marker="o", markersize=4, color=colors[name], label=name)
    ax.set_xticks(range(1, 9))
    ax.set_title("Test: share of users whose next hotel is in the top k suggestions")
    ax.set_xlabel("k = number of hotels shown (8 possible)"); ax.set_ylabel("Users (%)")
    ax.legend(loc="lower right")
    return style.save(fig, IMG / "p11_c02_hit_at_k.png")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    ap.add_argument("--approve-manual-promotion", metavar="REASON",
                    help="promote even if the automatic gate fails, recording this reason")
    ap.add_argument("--approved-by", default="Suman Sadhukhan")
    args = ap.parse_args()
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("hotel-recommendation")
    client = MlflowClient()

    users, flights, hotels = data.load_all(RAW)
    b = bookings_table(data.build_trips(flights, hotels))
    tr_val, val = holdout(b, position=1)
    tr_test, test = holdout(b, position=0)
    print(f"{len(b):,} bookings, {b['userCode'].nunique():,} users | validation users {len(val):,}, test users {len(test):,}")
    rnd = random_expectation(8)

    with mlflow.start_run(run_name="train-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")) as parent:
        mlflow.set_tags({"data_sha256": pipeline.file_sha256(RAW / "hotels.csv"), "git_commit": pipeline.git_commit(ROOT),
                         "evaluation": "next booking per user: validation = 2nd-to-last, test = last; origin city excluded",
                         "purpose": PURPOSE})
        cands, names = candidates(tr_val)
        rows = [{"candidate": "random (exact)", "kind": "baseline", **{f"val_{k}": v for k, v in rnd.items()}}]
        for name, (kind, fn) in cands.items():
            m, _ = evaluate(fn, val, names)
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tag("kind", kind)
                mlflow.log_param("weight_personal", WEIGHTS.get(name, "n/a"))
                mlflow.log_metrics({f"val_{k}": v for k, v in m.items()})
            rows.append({"candidate": name, "kind": kind, **{f"val_{k}": v for k, v in m.items()}})
        vdf = pd.DataFrame(rows)
        for r in vdf.itertuples():
            print(f"  {r.candidate:<20} val hit@1 {r.val_hit_at_1:.3f} hit@3 {r.val_hit_at_3:.3f} "
                  f"NDCG@3 {r.val_ndcg_at_3:.3f} MRR {r.val_mrr:.3f} | hotels shown {r.val_hotels_shown}/9")
        vdf.to_csv(OUT / "validation_results.csv", index=False)
        best = vdf[vdf["kind"] == "model"].sort_values(["val_hit_at_3", "val_ndcg_at_3"], ascending=False).iloc[0]["candidate"]

        # test once
        test_cands, names = candidates(tr_test)
        results, ranks = {"random (exact)": rnd}, {}
        for name in ["global_popularity", "origin_popularity", best]:
            results[name], ranks[name] = evaluate(test_cands[name][1], test, names)
        tm = results[best]
        hits = ranks[best] <= 3
        vs_pop = bootstrap_diff(hits, ranks["global_popularity"] <= 3)
        vs_rnd = bootstrap_diff(hits, 3 / 8)
        stronger = "random (exact)" if 3 / 8 >= results["global_popularity"]["hit_at_3"] else "global_popularity"
        diff, lo, hi = vs_rnd if stronger == "random (exact)" else vs_pop
        print(f"Chosen: {best} → TEST hit@1 {tm['hit_at_1']:.3f}, hit@3 {tm['hit_at_3']:.3f}, NDCG@3 {tm['ndcg_at_3']:.3f}"
              f" | popularity hit@3 {results['global_popularity']['hit_at_3']:.3f}, random 0.375")
        print(f"gain vs popularity: {vs_pop[0]:+.3f} (95% CI {vs_pop[1]:+.3f} to {vs_pop[2]:+.3f}) | "
              f"gain vs random: {vs_rnd[0]:+.3f} (95% CI {vs_rnd[1]:+.3f} to {vs_rnd[2]:+.3f})")

        try:
            champ_v = client.get_model_version_by_alias(REGISTERED, "champion")
            champ = client.get_run(champ_v.run_id).data.metrics.get("test_hit_at_3")
        except Exception:  # noqa: BLE001
            champ_v, champ = None, None
        reasons = [f"{'PASS' if lo > 0 else 'FAIL'}: gain over the stronger baseline ({stronger}) {diff:+.3f}, "
                   f"95% CI lower bound {lo:+.3f} (must be > 0)"]
        ok2 = champ is None or tm["hit_at_3"] >= champ - 0.01
        reasons.append("PASS: no champion yet" if champ is None else
                       f"{'PASS' if ok2 else 'FAIL'}: hit@3 {tm['hit_at_3']:.3f} vs champion {champ:.3f} (must be ≥ {champ - 0.01:.3f})")
        auto_passed = lo > 0 and ok2
        manual = bool(args.approve_manual_promotion) and not auto_passed
        promote = auto_passed or manual
        for r in reasons:
            print("  gate:", r)
        if manual:
            print(f"  automatic gate FAILED; promoted by a recorded human decision: {args.approve_manual_promotion}")

        # final model on ALL bookings
        final = Recommender.fit(b, weight=WEIGHTS[best])
        state = OUT / "recommender_state.json"
        final.to_json(state)
        charts = [chart_validation(vdf, best),
                  chart_hit_at_k({"chosen model": ranks[best], "global popularity": ranks["global_popularity"]})]
        mlflow.log_params({"chosen_model": best, "weight_personal": WEIGHTS[best]})
        mlflow.log_metrics({f"test_{k}": v for k, v in tm.items()})
        mlflow.log_metrics({"test_gain_vs_popularity": vs_pop[0], "test_gain_vs_popularity_ci_low": vs_pop[1],
                            "test_gain_vs_random": vs_rnd[0], "test_gain_vs_random_ci_low": vs_rnd[1],
                            "test_gain_vs_random_ci_high": vs_rnd[2],
                            "test_popularity_hit_at_3": results["global_popularity"]["hit_at_3"]})
        mlflow.set_tags({"quality_gate": "passed" if auto_passed else "failed", "gate_reasons": " | ".join(reasons)})
        for c in charts:
            mlflow.log_artifact(str(c), artifact_path="charts")
        example = pd.DataFrame({"user_code": ["0", ""], "origin": ["Recife (PE)", "Natal (RN)"]})
        mlflow.pyfunc.log_model(name="model", python_model=str(HERE / "mlflow_model.py"),
                                artifacts={"state": str(state)}, code_paths=[str(ROOT / "src" / "voyage")],
                                input_example=example)
        mv = mlflow.register_model(f"runs:/{parent.info.run_id}/model", REGISTERED)
        tags = {"quality_gate": "passed" if auto_passed else "failed", "model_type": best,
                "gate_reasons": " | ".join(reasons), "purpose": PURPOSE}
        if manual:
            tags.update({"promotion": "manual", "approved_by": args.approved_by,
                         "approved_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "approval_reason": args.approve_manual_promotion})
        for k, v in tags.items():
            client.set_model_version_tag(REGISTERED, mv.version, k, v)
        if promote:
            client.set_registered_model_alias(REGISTERED, "champion", mv.version)
        print(f"Registered {REGISTERED} v{mv.version}: "
              + ("champion (automatic gate)" if auto_passed else "champion (MANUAL promotion, gate failed)" if manual
                 else "NOT promoted (gate failed, no approval)"))

        loaded = mlflow.pyfunc.load_model(f"models:/{REGISTERED}/{mv.version}")
        reg_out = loaded.predict(example)
        local = [[x["hotel"] for x in final.recommend(u, o)] for u, o in zip(example["user_code"], example["origin"])]
        same = [list(r) for r in reg_out[["hotel_1", "hotel_2", "hotel_3"]].itertuples(index=False)] == local
        print(f"Registry model answers like the local one: {same}")

        report = {"run_id": parent.info.run_id, "registered_version": mv.version, "purpose": PURPOSE,
                  "automatic_gate_passed": auto_passed, "gate_reasons": reasons, "promoted": promote,
                  "manual_promotion": tags if manual else None, "chosen_model": best,
                  "weight_personal": WEIGHTS[best], "test_metrics": tm,
                  "test_baselines": {k: v for k, v in results.items() if k != best},
                  "gain_vs_popularity_hit_at_3": {"value": vs_pop[0], "ci95": [vs_pop[1], vs_pop[2]]},
                  "gain_vs_random_hit_at_3": {"value": vs_rnd[0], "ci95": [vs_rnd[1], vs_rnd[2]]},
                  "n_test_users": len(test), "n_val_users": len(val), "registry_matches_local": same}
        (OUT / "recommendation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if promote:
            EXPORT.mkdir(parents=True, exist_ok=True)
            final.to_json(EXPORT / "recommender.json")
            (EXPORT / "model_card.json").write_text(json.dumps({
                "registered_model": REGISTERED, "registered_version": mv.version, "mlflow_run_id": parent.info.run_id,
                "trained_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "purpose": PURPOSE, "chosen_model": best, "weight_personal": WEIGHTS[best],
                "state_file": "recommender.json", "test_metrics": tm,
                "gain_vs_random_hit_at_3": {"value": vs_rnd[0], "ci95": [vs_rnd[1], vs_rnd[2]]},
                "gain_vs_popularity_hit_at_3": {"value": vs_pop[0], "ci95": [vs_pop[1], vs_pop[2]]},
                "automatic_gate_passed": auto_passed, "promotion": "manual" if manual else "automatic",
                "approval": {k: tags[k] for k in ["approved_by", "approved_at", "approval_reason"]} if manual else None,
                "limitations": ["Not a prediction of the next trip: in this data no model beats a random pick at that "
                                f"(gain {vs_rnd[0]:+.3f} hit@3, 95% CI {vs_rnd[1]:+.3f} to {vs_rnd[2]:+.3f}).",
                                "9 hotels, one per city: suggesting a hotel means suggesting a destination.",
                                "Bookings are implicit signals (what people did), not ratings (what they liked).",
                                "No live availability or prices: nightly prices are the fixed historical ones."]},
                indent=2), encoding="utf-8")
            print("Exported to models/hotel_recommender")
    print(f"Done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
