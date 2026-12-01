"""
Runs the Streamlit app against a REAL API (started on a free local port) with Streamlit's AppTest,
clicks its buttons and checks what it shows.

    <venv python> -m pytest -q
"""
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "09_recommendation_streamlit" / "app.py"
# The CI image (Jenkins) installs only the API's packages: skip, don't fail, where Streamlit is absent
pytest.importorskip("streamlit")
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "hotel_recommender" / "recommender.json").exists(),
                                reason="models not exported")


@pytest.fixture(scope="module")
def api_url():
    from werkzeug.serving import make_server
    sys.path.insert(0, str(ROOT / "03_flask_api"))
    from voyage_api import create_app
    server = make_server("127.0.0.1", 0, create_app(), threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture()
def app(api_url, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("API_URL", api_url)
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_starts_and_shows_status_and_tabs(app):
    assert app.title[0].value.endswith("Voyage Analytics")
    assert any("is ready" in s.value for s in app.sidebar.success)
    assert len(app.tabs) == 4


def test_plan_a_trip_shows_three_suggestions_with_trip_totals(app):
    app.button[0].click().run()                    # "Suggest hotels"
    assert not app.exception
    assert len(app.metric) >= 3
    assert all(m.value != "n/a" for m in app.metric[:3])
    assert any("favourites" in i.value or "NOT predict" in i.value for i in app.info)


def test_flight_price_tab(app):
    app.button[1].click().run()                    # "Estimate price"
    assert not app.exception
    assert any(m.label == "Estimated price" for m in app.metric)
