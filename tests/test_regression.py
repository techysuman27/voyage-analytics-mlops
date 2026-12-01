"""
Tests for the flight-price model code (src/voyage/features.py, src/voyage/regression.py)
and for the exported champion in models/flight_price/.

    <venv python> -m pytest -q
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from voyage import features, regression

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "models" / "flight_price"


# ---------------------------------------------------------------- features
def test_prepare_builds_directed_route_and_fixed_column_order():
    raw = pd.DataFrame({"agency": ["Rainbow"], "flightType": ["economic"], "to": ["Natal (RN)"],
                        "from": ["Recife (PE)"], "distance": [250]})
    X = features.prepare(raw)
    assert list(X.columns) == features.FEATURES
    assert X.loc[0, "route"] == "Recife (PE) > Natal (RN)"      # direction kept: from > to
    assert X["distance"].dtype == float


def test_prepare_gives_the_same_table_from_a_dataframe_or_a_list_of_dicts():
    rows = [{"from": "Recife (PE)", "to": "Natal (RN)", "flightType": "premium", "agency": "CloudFy",
             "distance": 250}, {"from": "Natal (RN)", "to": "Recife (PE)", "flightType": "economic",
                                "agency": "Rainbow", "distance": 250.0}]
    pd.testing.assert_frame_equal(features.prepare(rows), features.prepare(pd.DataFrame(rows)))


def test_prepare_rejects_missing_inputs():
    with pytest.raises(ValueError, match="missing columns"):
        features.prepare(pd.DataFrame({"from": ["A"], "to": ["B"]}))


def test_combo_table_counts_legs_and_refuses_two_prices_for_one_combination():
    f = pd.DataFrame({"from": ["A", "A", "B"], "to": ["B", "B", "A"], "flightType": ["economic"] * 3,
                      "agency": ["Rainbow"] * 3, "distance": [100.0] * 3, "price": [200.0, 200.0, 180.0]})
    c = features.combo_table(f)
    assert len(c) == 2 and c.loc[c["from"] == "A", "n"].item() == 2
    f.loc[1, "price"] = 999.0
    with pytest.raises(ValueError, match="more than one price"):
        features.combo_table(f)


# ---------------------------------------------------------------- metrics and baselines
def test_weighted_metrics_count_each_flight_leg():
    m = regression.metrics([100, 200], [110, 200], weight=[3, 1])
    assert m["mae"] == pytest.approx(7.5)                 # (3×10 + 1×0) / 4
    assert m["rmse"] == pytest.approx(np.sqrt(75))        # (3×100) / 4 = 75
    assert m["mape_pct"] == pytest.approx(7.5)            # (3×10% + 0) / 4


def test_rate_card_is_class_price_per_km_times_distance():
    X = pd.DataFrame({"flightType": ["economic", "economic", "firstClass"], "distance": [100.0, 200.0, 100.0]})
    rc = regression.RateCardRegressor().fit(X, [150.0, 300.0, 400.0])
    assert rc.predict(pd.DataFrame({"flightType": ["economic", "firstClass"], "distance": [50.0, 50.0]})) \
        == pytest.approx([75.0, 200.0])


def test_log_linear_model_recovers_multiplicative_prices():
    """On data built as route price × class factor × agency factor, the chosen model type
    must learn exactly those factors, which is what makes its coefficients explainable."""
    rng = np.random.default_rng(0)
    rows = []
    for r in range(12):
        base, dist = rng.uniform(300, 900), rng.uniform(150, 900)
        for cls, cf in {"economic": 1.0, "premium": 1.4, "firstClass": 1.8}.items():
            for ag, af in {"CloudFy": 1.0, "Rainbow": 1.1}.items():
                rows.append({"from": f"C{r}", "to": f"D{r}", "flightType": cls, "agency": ag,
                             "distance": dist, "price": base * cf * af, "n": 1})
    d = pd.DataFrame(rows)
    cand = next(c for c in regression.candidates() if c.name == "log_linear_route")
    pipe = regression.fit(cand.make(), features.prepare(d), d["price"].to_numpy(), d["n"].to_numpy())
    pred = pipe.predict(features.prepare(d))
    assert regression.metrics(d["price"], pred)["mape_pct"] < 0.5


def test_quality_gate_rules():
    ok, _ = regression.quality_gate(40, baseline_rmse=200, champion_rmse=None)
    assert ok
    ok, reasons = regression.quality_gate(150, baseline_rmse=200, champion_rmse=None)
    assert not ok and reasons[0].startswith("FAIL")       # not 50% better than the baseline
    ok, reasons = regression.quality_gate(50, baseline_rmse=200, champion_rmse=40)
    assert not ok and reasons[1].startswith("FAIL")       # > 5% worse than the champion
    ok, _ = regression.quality_gate(41, baseline_rmse=200, champion_rmse=40)
    assert ok                                             # within the 5% tolerance


def test_train_test_split_never_shares_a_combination():
    c = pd.DataFrame({"from": list("ABCDEFGHIJ") * 2, "to": ["Z"] * 20,
                      "flightType": ["economic"] * 10 + ["premium"] * 10, "agency": ["Rainbow"] * 20})
    tr, te = regression.train_test_split_combos(c)
    assert not set(regression.combo_ids(tr)) & set(regression.combo_ids(te))
    assert len(te) == 4


# ---------------------------------------------------------------- the exported champion
needs_model = pytest.mark.skipif(not (EXPORT / "model.skops").exists(),
                                 reason="no exported model (run 02_regression_mlflow/train_regression.py)")


@needs_model
def test_exported_model_loads_safely_and_prices_a_known_route():
    import skops.io as sio
    card = json.loads((EXPORT / "model_card.json").read_text(encoding="utf-8"))
    model = sio.load(EXPORT / "model.skops", trusted=card["trusted_types"])
    cat = json.loads((EXPORT / "catalog.json").read_text(encoding="utf-8"))
    route = next(r for r in cat["routes"] if r["from"] == "Recife (PE)" and r["to"] == "Florianopolis (SC)")
    X = features.prepare(pd.DataFrame([{"from": route["from"], "to": route["to"], "flightType": "firstClass",
                                        "agency": "FlyingDrops", "distance": route["distance"]}]))
    pred = model.predict(X)[0]
    assert abs(pred - 1434.38) / 1434.38 < 0.15          # real price of this combination: 1434.38
    assert card["features"] == features.FEATURES


@needs_model
def test_catalog_lists_70_routes_and_which_classes_each_agency_sells():
    cat = json.loads((EXPORT / "catalog.json").read_text(encoding="utf-8"))
    assert len(cat["routes"]) == 70 and len(cat["cities"]) == 9
    assert cat["agency_classes"]["FlyingDrops"] == ["firstClass"]
