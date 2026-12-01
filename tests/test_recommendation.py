"""
Tests for the hotel recommender (src/voyage/recommendation.py) and its API endpoints.

    <venv python> -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from voyage.recommendation import Recommender, bootstrap_diff, evaluate, holdout, random_expectation

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "models" / "hotel_recommender"


def tiny():
    rows = []
    for hotel, city, n in [("Hotel A", "Recife (PE)", 1), ("Hotel B", "Natal (RN)", 5), ("Hotel C", "Salvador (BH)", 2)]:
        rows += [{"userCode": 7, "origin": "Aracaju (SE)", "hotel": hotel, "hotel_place": city,
                  "hotel_price_per_day": {"Hotel A": 300.0, "Hotel B": 100.0, "Hotel C": 200.0}[hotel]}] * n
    rows += [{"userCode": 8, "origin": "Natal (RN)", "hotel": "Hotel C", "hotel_place": "Salvador (BH)",
              "hotel_price_per_day": 200.0}] * 3
    return pd.DataFrame(rows)


def test_personal_history_ranks_first_and_origin_city_never_appears():
    rec = Recommender.fit(tiny(), weight=1.0)
    names = [r["hotel"] for r in rec.recommend(7, "Aracaju (SE)", k=3)]
    assert names == ["Hotel B", "Hotel C", "Hotel A"]                         # 5 > 2 > 1 stays
    assert "Hotel B" not in [r["hotel"] for r in rec.recommend(7, "Natal (RN)", k=3)]   # Natal is the origin


def test_budget_filter_and_stay_cost():
    rec = Recommender.fit(tiny(), weight=1.0)
    out = rec.recommend(7, "Aracaju (SE)", k=3, max_nightly_price=150, nights=4)
    assert [r["hotel"] for r in out] == ["Hotel B"] and out[0]["stay_total"] == 400.0


def test_new_traveller_gets_popular_choices_from_their_city():
    rec = Recommender.fit(tiny(), weight=1.0)
    out = rec.recommend(None, "Natal (RN)", k=1)
    assert out[0]["hotel"] == "Hotel C" and out[0]["reason"].startswith("popular")


def test_json_round_trip(tmp_path):
    rec = Recommender.fit(tiny(), weight=0.5)
    rec.to_json(tmp_path / "r.json")
    back = Recommender.from_json(tmp_path / "r.json")
    assert back.recommend(7, "Aracaju (SE)") == rec.recommend(7, "Aracaju (SE)")


def test_random_expectation_is_exact():
    r = random_expectation(8)
    assert r["hit_at_3"] == 3 / 8 and r["hit_at_1"] == 1 / 8


def test_holdout_never_trains_on_the_future():
    b = pd.DataFrame({"userCode": [1] * 4, "hotel": list("ABCD"), "rank_from_end": [3, 2, 1, 0], "n_user": [4] * 4})
    train, target = holdout(b, position=0)
    assert target["hotel"].tolist() == ["D"] and "D" not in train["hotel"].tolist()


def test_evaluate_and_bootstrap():
    rec = Recommender.fit(tiny(), weight=1.0)
    target = pd.DataFrame({"userCode": [7], "origin": ["Aracaju (SE)"], "hotel": ["Hotel B"]})
    m, ranks = evaluate(rec.scores, target, rec.names)
    assert m["hit_at_1"] == 1.0 and ranks.tolist() == [1]
    d, lo, hi = bootstrap_diff(np.array([1, 0, 1, 1]), 0.375)
    assert lo <= d <= hi


# ---------------------------------------------------------------- API endpoints
needs_model = pytest.mark.skipif(not (EXPORT / "recommender.json").exists(), reason="no exported recommender")


@pytest.fixture(scope="module")
def client():
    sys.path.insert(0, str(ROOT / "03_flask_api"))
    from voyage_api import create_app
    return create_app().test_client()


@needs_model
def test_recommend_endpoint(client):
    body = client.post("/api/v1/hotels/recommend", json={"origin": "Recife (PE)", "user_code": 0, "nights": 3}).get_json()
    assert len(body["recommendations"]) == 3 and body["known_traveller"]
    assert all(r["city"] != "Recife (PE)" for r in body["recommendations"])
    assert "not predict" in body["purpose"] or "NOT predict" in body["purpose"]


@needs_model
@pytest.mark.parametrize("payload, status", [
    ({"origin": "Paris"}, 422), ({"origin": "Recife (PE)", "user_code": -1}, 400),
    ({"origin": "Recife (PE)", "k": 9}, 400), ({"origin": "Recife (PE)", "max_nightly_price": 0}, 400),
    ({"origin": "Recife (PE)", "nights": 31}, 400),
])
def test_recommend_bad_requests(client, payload, status):
    assert client.post("/api/v1/hotels/recommend", json=payload).status_code == status


@needs_model
def test_unknown_user_and_impossible_budget(client):
    new = client.post("/api/v1/hotels/recommend", json={"origin": "Natal (RN)", "user_code": 999999}).get_json()
    assert not new["known_traveller"]
    none = client.post("/api/v1/hotels/recommend", json={"origin": "Natal (RN)", "max_nightly_price": 10}).get_json()
    assert none["recommendations"] == [] and none["note"]


@needs_model
def test_catalogue(client):
    assert len(client.get("/api/v1/hotels").get_json()["hotels"]) == 9
