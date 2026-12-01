"""
Tests for the gender-label classifier code (src/voyage/classification.py) and its exported model.

    <venv python> -m pytest -q
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from voyage import classification as C

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
EXPORT = ROOT / "models" / "gender_classifier"


def test_first_name_is_the_first_word_lower_case_letters_only():
    assert C.first_name("Wilma Mcinnis") == "wilma"
    assert C.first_name("  JOSÉ  da Silva") == "josé"
    assert C.first_name("Mary-Ann Lee") == "maryann"
    assert C.first_name("") == ""


def test_prepare_works_with_only_a_name():
    X = C.prepare([{"name": "Ana Lima"}])
    assert list(X.columns) == C.INPUTS and X.loc[0, "first_name"] == "ana"
    with pytest.raises(ValueError, match="name"):
        C.prepare(pd.DataFrame({"company": ["4You"]}))


def test_metrics_count_every_label_equally():
    m = C.metrics(["female", "male", "none", "none"], ["female", "male", "none", "female"])
    assert m["accuracy"] == 0.75 and 0 < m["macro_f1"] < 1


def test_quality_gate_rules():
    assert C.quality_gate(0.52, 0.33, None)[0]
    assert not C.quality_gate(0.40, 0.33, None)[0]          # not 0.10 above the best baseline
    assert not C.quality_gate(0.52, 0.33, 0.56)[0]          # more than 0.02 below the champion
    assert C.quality_gate(0.55, 0.33, 0.56)[0]              # within tolerance


def test_coverage_curve_trades_answers_for_accuracy():
    proba = np.array([[0.9, 0.05, 0.05], [0.4, 0.35, 0.25], [0.34, 0.33, 0.33]])
    curve = C.coverage_curve(proba, ["female", "male", "none"], ["female", "male", "none"], thresholds=[0.3, 0.5])
    assert curve["coverage"].tolist() == [1.0, pytest.approx(1 / 3)]
    assert curve["accuracy"].tolist()[1] == 1.0


@pytest.mark.skipif(not (RAW / "users.csv").exists(), reason="data not downloaded")
def test_only_the_first_name_beats_guessing_on_real_data():
    from voyage import data
    users = data.load_users(RAW)
    X, y = C.prepare(users), users["gender"].astype(str).to_numpy()
    by = {c.name: c for c in C.candidates()}
    name = C.cross_validate(by["name_logistic"], X, y, repeats=1)["macro_f1"]
    company_age = C.cross_validate(by["company_age_logistic"], X, y, repeats=1)["macro_f1"]
    assert name > 0.45 and company_age < 0.40


@pytest.mark.skipif(not (EXPORT / "model.skops").exists(), reason="no exported gender model")
def test_exported_model_loads_safely_with_its_card():
    import skops.io as sio
    card = json.loads((EXPORT / "model_card.json").read_text(encoding="utf-8"))
    model = sio.load(EXPORT / "model.skops", trusted=card["trusted_types"])
    assert sorted(model.classes_) == C.CLASSES
    assert 0.34 <= card["confidence_threshold"] <= 0.9 and card["limitations"]
