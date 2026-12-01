"""
Tests for the Flask API (03_flask_api/voyage_api.py), using Flask's built-in test client:
real HTTP requests and responses, without starting a server.

    <venv python> -m pytest -q
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "03_flask_api"))
from voyage_api import create_app  # noqa: E402

MODEL_DIR = ROOT / "models" / "flight_price"
pytestmark = pytest.mark.skipif(not (MODEL_DIR / "model.skops").exists(),
                                reason="no exported model (run 02_regression_mlflow/train_regression.py)")
GOOD = {"from": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "firstClass", "agency": "FlyingDrops"}


@pytest.fixture(scope="module")
def client():
    return create_app(MODEL_DIR).test_client()


def post(client, body):
    return client.post("/api/v1/flights/predict", json=body)


# ---------------------------------------------------------------- health and info
def test_liveness_and_readiness(client):
    assert client.get("/health/live").get_json() == {"status": "alive"}
    r = client.get("/health/ready")
    assert r.status_code == 200 and r.get_json()["status"] == "ready"


def test_model_info_reports_version_and_test_metrics(client):
    info = client.get("/api/v1/model-info").get_json()
    assert info["name"] == "flight-price-regressor" and info["version"]
    assert 0 < info["test_metrics"]["mape_pct"] < 10


def test_catalog_lists_routes_for_the_app(client):
    cat = client.get("/api/v1/catalog").get_json()
    assert len(cat["routes"]) == 70 and "Recife (PE)" in cat["cities"]


# ---------------------------------------------------------------- predictions
def test_predict_one_flight_close_to_the_known_price(client):
    r = post(client, GOOD)
    body = r.get_json()
    assert r.status_code == 200
    assert abs(body["price"] - 1434.38) / 1434.38 < 0.15        # real price: 1434.38
    assert body["route"]["distance_km"] == 676.53               # looked up, not supplied
    assert body["model"]["version"] and body["request_id"] == r.headers["X-Request-ID"]
    assert r.headers["X-Served-By"]                              # which copy answered (pod name)


def test_predict_a_batch(client):
    other = {**GOOD, "flightType": "economic", "agency": "Rainbow"}
    body = post(client, [GOOD, other]).get_json()
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["price"] > body["predictions"][1]["price"]   # first class costs more


def test_same_request_same_answer(client):
    assert post(client, GOOD).get_json()["price"] == post(client, GOOD).get_json()["price"]


def test_text_is_trimmed(client):
    assert post(client, {**GOOD, "agency": "  FlyingDrops "}).status_code == 200


# ---------------------------------------------------------------- bad requests are refused clearly
@pytest.mark.parametrize("body, status, message", [
    ({k: v for k, v in GOOD.items() if k != "agency"}, 400, "missing field(s): agency"),
    ({**GOOD, "flightType": 3}, 400, "must be text"),
    ({**GOOD, "from": "Paris"}, 422, "unknown city"),
    ({**GOOD, "to": "Recife (PE)"}, 422, "must be different"),
    ({**GOOD, "flightType": "business"}, 422, "unknown flightType"),
    ({**GOOD, "agency": "SkyHigh"}, 422, "unknown agency"),
    ({**GOOD, "from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)"}, 422, "no flights are sold"),
    ({**GOOD, "flightType": "economic"}, 422, "FlyingDrops does not sell economic"),
    ([], 400, "empty list"),
    ([GOOD] * 101, 400, "at most 100"),
])
def test_bad_requests_get_a_clear_error(client, body, status, message):
    r = post(client, body)
    assert r.status_code == status
    assert message in r.get_json()["error"]


def test_not_json_is_refused(client):
    r = client.post("/api/v1/flights/predict", data="from=Recife", content_type="text/plain")
    assert r.status_code == 400 and "must be JSON" in r.get_json()["error"]


def test_unknown_path_and_wrong_method_answer_in_json(client):
    assert client.get("/nope").get_json()["status"] == 404
    assert client.get("/api/v1/flights/predict").status_code == 405


# ---------------------------------------------------------------- no model: start, but say "not ready"
def test_missing_model_means_not_ready_instead_of_a_crash(tmp_path):
    c = create_app(tmp_path).test_client()                    # empty folder: nothing to load
    assert c.get("/health/live").status_code == 200           # process is up...
    r = c.get("/health/ready")
    assert r.status_code == 503 and "model not loaded" in r.get_json()["error"]   # ...but not ready
    assert post(c, GOOD).status_code == 503
