"""
End-to-end test of the retraining pipeline (src/voyage/pipeline.py), the code Airflow runs.

Uses a throwaway MLflow store (SQLite + files in a temp folder: no server needed, nothing left
behind) and only the fast candidates, so it takes seconds. Skipped if the data isn't downloaded.

    <venv python> -m pytest -q
"""
from pathlib import Path

import pytest

from voyage import pipeline

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
pytestmark = pytest.mark.skipif(not (RAW / "flights.csv").exists(), reason="data not downloaded")
FAST = ["mean_price", "rate_card", "linear", "log_linear_route"]


@pytest.fixture()
def tracking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                    # MLflow writes run files under the current folder
    return f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


def test_good_model_becomes_champion_bad_model_is_kept_out(tracking, tmp_path):
    assert pipeline.validate_data(RAW)["combinations"] == 490
    assert pipeline.check_new_data(RAW, tracking)["changed"] is True          # nothing trained yet

    # 1. a real model: passes the gate, becomes champion, is exported
    s, _ = pipeline.train_and_log(RAW, tracking, "test", only=FAST, log=lambda *_: None)
    assert s["chosen_model"] == "log_linear_route"
    gate = pipeline.quality_gate(tracking, s["test_metrics"]["rmse"], s["best_baseline_test_rmse"])
    assert gate["passed"] and gate["champion_version"] is None
    v1 = pipeline.register(tracking, s["run_id"], gate["passed"], s["chosen_model"], gate["reasons"])
    export = pipeline.export_champion(tracking, RAW, tmp_path / "export")
    assert export["version"] == v1 and export["identical_to_registry"]
    assert (tmp_path / "export" / "model.skops").exists()

    # 2. same data again: the pipeline notices nothing changed
    assert pipeline.check_new_data(RAW, tracking)["changed"] is False

    # 3. a deliberately bad "model" (the rate card alone): fails the gate, registered but NOT champion
    bad, _ = pipeline.train_and_log(RAW, tracking, "test", only=["rate_card"], log=lambda *_: None)
    gate2 = pipeline.quality_gate(tracking, bad["test_metrics"]["rmse"], bad["best_baseline_test_rmse"])
    assert not gate2["passed"] and gate2["champion_version"] == v1
    v2 = pipeline.register(tracking, bad["run_id"], gate2["passed"], bad["chosen_model"], gate2["reasons"])
    assert v2 != v1 and pipeline.champion(tracking)["version"] == v1           # service unchanged


def test_broken_data_stops_the_pipeline(tmp_path):
    bad = tmp_path / "raw"
    bad.mkdir()
    for name in ["users.csv", "hotels.csv"]:
        (bad / name).write_bytes((RAW / name).read_bytes())
    lines = (RAW / "flights.csv").read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace("firstClass", "business")                     # an unknown class
    (bad / "flights.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="data contract broken"):
        pipeline.validate_data(bad)
