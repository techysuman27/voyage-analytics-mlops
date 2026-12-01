"""
Phase 5: the Voyage Analytics REST API (Flask), serving the flight-price model in real time.

    Run with a production server (waitress):   <venv python> 03_flask_api/serve.py
    Flask's built-in server is for development only (single-threaded, no hardening).

Endpoints
    GET  /                        what this service is + list of endpoints
    GET  /health/live             liveness: the process is up (Kubernetes restarts it if not)
    GET  /health/ready            readiness: the model is loaded (Kubernetes only sends traffic if so)
    GET  /api/v1/model-info       which model version is serving, and how good it was on test data
    GET  /api/v1/catalog          valid cities, routes and agency classes (used by the Streamlit app)
    POST /api/v1/flights/predict  price for one flight (JSON object) or up to 100 (JSON list)

Request → response flow for /predict:
    JSON body → validate (fields, types, known city/route/class/agency, agency sells that class)
    → look up the route's distance in the catalogue → features.prepare() (same code as training)
    → model.predict() → JSON answer with the price, the model version and a request id.

Design choices
  * Application factory (create_app): tests and the server each build their own app, and the
    model folder is a parameter (MODEL_DIR), so Docker can point it elsewhere.
  * The model is loaded ONCE at start-up, not per request (loading takes far longer than predicting).
  * If the model can't be loaded, the app still starts but reports "not ready" (503) instead of
    crashing, so the platform can see the problem and keep traffic away.
  * Every response carries an X-Request-ID, and every request is logged as one JSON line
    (request id, path, status, latency): the raw material for monitoring.
"""
from __future__ import annotations

import json
import logging
import os
import socket
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:          # local runs; in Docker the package is installed
    sys.path.insert(0, str(ROOT / "src"))
from voyage import features  # noqa: E402

API_VERSION = "1.3.0"   # 1.1.0: X-Served-By header; 1.2.0: gender-label endpoint; 1.3.0 (Phase 11): hotel suggestions
HOSTNAME = socket.gethostname()   # in Kubernetes this is the pod's name
MAX_BATCH = 100
REQUIRED = ["from", "to", "flightType", "agency"]

log = logging.getLogger("voyage.api")


# ---------------------------------------------------------------------------- the model bundle
class FlightPriceService:
    """Loads the exported champion (model + card + catalogue) and answers price requests."""

    def __init__(self, model_dir: Path):
        import skops.io as sio
        self.model_dir = Path(model_dir)
        self.card = json.loads((self.model_dir / "model_card.json").read_text(encoding="utf-8"))
        self.catalog = json.loads((self.model_dir / "catalog.json").read_text(encoding="utf-8"))
        # skops: only the reviewed types listed in the model card may be rebuilt
        self.model = sio.load(self.model_dir / self.card["skops_file"], trusted=self.card["trusted_types"])
        self.routes = {(r["from"], r["to"]): r for r in self.catalog["routes"]}
        self.cities = set(self.catalog["cities"])
        self.agency_classes = {a: set(c) for a, c in self.catalog["agency_classes"].items()}
        self.classes = set().union(*self.agency_classes.values())

    def check(self, item) -> tuple[dict | None, str | None, int]:
        """Validate one request item. Returns (clean item, error message, HTTP status)."""
        if not isinstance(item, dict):
            return None, "each flight must be a JSON object", 400
        missing = [k for k in REQUIRED if k not in item]
        if missing:
            return None, f"missing field(s): {', '.join(missing)}", 400
        bad_type = [k for k in REQUIRED if not isinstance(item[k], str)]
        if bad_type:
            return None, f"field(s) must be text: {', '.join(bad_type)}", 400
        f, t, cls, ag = (item[k].strip() for k in REQUIRED)
        for value, name in [(f, "from"), (t, "to")]:
            if value not in self.cities:
                return None, f"unknown city in '{name}': {value!r}. Valid: {sorted(self.cities)}", 422
        if f == t:
            return None, "'from' and 'to' must be different cities", 422
        if cls not in self.classes:
            return None, f"unknown flightType {cls!r}. Valid: {sorted(self.classes)}", 422
        if ag not in self.agency_classes:
            return None, f"unknown agency {ag!r}. Valid: {sorted(self.agency_classes)}", 422
        if (f, t) not in self.routes:
            return None, f"no flights are sold from {f} to {t}", 422
        if cls not in self.agency_classes[ag]:
            return None, f"{ag} does not sell {cls} (sells: {sorted(self.agency_classes[ag])})", 422
        route = self.routes[(f, t)]
        return {"from": f, "to": t, "flightType": cls, "agency": ag,
                "distance": route["distance"], "time": route["time"]}, None, 200

    def predict(self, clean: list[dict]) -> list[float]:
        X = features.prepare(clean)                         # same function as in training
        return [round(float(p), 2) for p in self.model.predict(X)]

    def info(self) -> dict:
        c = self.card
        return {"name": c["registered_model"], "version": c["registered_version"], "type": c["chosen_model"],
                "trained_at": c["trained_at"], "mlflow_run_id": c["mlflow_run_id"],
                "test_metrics": {k: round(v, 4) for k, v in c["test_metrics"].items()},
                "features": c["features"], "data_sha256": c["data_sha256"]}


class GenderLabelService:
    """Loads the exported gender-label classifier (Phase 10). Optional: if it is missing, only its
    endpoint answers 503; the flight-price service is unaffected."""

    def __init__(self, model_dir: Path):
        import skops.io as sio
        from voyage import classification
        self.cls = classification
        self.card = json.loads((Path(model_dir) / "model_card.json").read_text(encoding="utf-8"))
        self.model = sio.load(Path(model_dir) / self.card["skops_file"], trusted=self.card["trusted_types"])
        self.threshold = float(self.card["confidence_threshold"])

    @staticmethod
    def check(item) -> tuple[str | None, str | None]:
        if not isinstance(item, dict) or "name" not in item:
            return None, "each item must be a JSON object with a 'name'"
        name = item["name"]
        if not isinstance(name, str) or not name.strip():
            return None, "'name' must be non-empty text"
        if len(name) > 100:
            return None, "'name' is longer than 100 characters"
        if not any(ch.isalpha() for ch in name):
            return None, "'name' must contain letters"
        return name, None

    def predict(self, names: list[str]) -> list[dict]:
        X = self.cls.prepare([{"name": n} for n in names])
        proba = self.model.predict_proba(X)
        out = []
        for first, p in zip(X["first_name"], proba):
            top = int(np.argmax(p))
            out.append({"label": str(self.model.classes_[top]),
                        "probabilities": {str(c): round(float(v), 3) for c, v in zip(self.model.classes_, p)},
                        "confident": bool(p[top] >= self.threshold),
                        "first_name_used": first})
        return out


class HotelRecommenderService:
    """Loads the exported hotel recommender (Phase 11): plain JSON counts, no pickle. Optional."""

    def __init__(self, model_dir: Path):
        from voyage.recommendation import Recommender
        self.card = json.loads((Path(model_dir) / "model_card.json").read_text(encoding="utf-8"))
        self.rec = Recommender.from_json(Path(model_dir) / self.card["state_file"])
        self.cities = set(self.rec.cities)

    def check(self, body) -> tuple[dict | None, str | None]:
        if not isinstance(body, dict):
            return None, "body must be a JSON object"
        origin = body.get("origin")
        if not isinstance(origin, str) or origin not in self.cities:
            return None, f"'origin' must be one of {sorted(self.cities)}"
        user = body.get("user_code")
        if user is not None and (isinstance(user, bool) or not isinstance(user, int) or user < 0):
            return None, "'user_code' must be a whole number ≥ 0, or null for a new traveller"
        k = body.get("k", 3)
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 8:
            return None, "'k' must be a whole number from 1 to 8"
        budget = body.get("max_nightly_price")
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget <= 0):
            return None, "'max_nightly_price' must be a positive number or null"
        nights = body.get("nights")
        if nights is not None and (isinstance(nights, bool) or not isinstance(nights, int) or not 1 <= nights <= 30):
            return None, "'nights' must be a whole number from 1 to 30, or null"
        return {"origin": origin, "user_code": user, "k": k, "max_nightly_price": budget, "nights": nights}, None

    def recommend(self, q: dict) -> dict:
        known = q["user_code"] is not None and str(q["user_code"]) in self.rec.user_counts
        recs = self.rec.recommend(q["user_code"] if known else None, q["origin"], k=q["k"],
                                  max_nightly_price=q["max_nightly_price"], nights=q["nights"])
        basis = ("your past stays (popular hotels from your city fill the gaps)" if known else
                 f"popular with travellers from {q['origin']} (no booking history for this traveller)")
        return {"recommendations": recs, "basis": basis, "known_traveller": known}


# ---------------------------------------------------------------------------- the app
def create_app(model_dir: str | Path | None = None, gender_model_dir: str | Path | None = None,
               recommender_dir: str | Path | None = None) -> Flask:
    app = Flask("voyage_api")
    app.json.sort_keys = False
    model_dir = Path(model_dir or os.environ.get("MODEL_DIR", ROOT / "models" / "flight_price"))
    rec_dir = Path(recommender_dir or os.environ.get("RECOMMENDER_DIR", ROOT / "models" / "hotel_recommender"))
    try:
        app.config["HOTELS"] = HotelRecommenderService(rec_dir)
        log.info(json.dumps({"event": "recommender_loaded", "version": app.config["HOTELS"].card["registered_version"]}))
    except Exception as e:  # noqa: BLE001 - optional model
        app.config["HOTELS"] = None
        log.warning(json.dumps({"event": "recommender_not_loaded", "error": f"{type(e).__name__}: {e}"}))
    gender_dir = Path(gender_model_dir or os.environ.get("GENDER_MODEL_DIR", ROOT / "models" / "gender_classifier"))
    try:
        app.config["GENDER"] = GenderLabelService(gender_dir)
        log.info(json.dumps({"event": "gender_model_loaded", "version": app.config["GENDER"].card["registered_version"]}))
    except Exception as e:  # noqa: BLE001 - optional model
        app.config["GENDER"] = None
        log.warning(json.dumps({"event": "gender_model_not_loaded", "error": f"{type(e).__name__}: {e}"}))

    try:
        t0 = time.perf_counter()
        service = FlightPriceService(model_dir)
        app.config["LOAD_ERROR"] = None
        log.info(json.dumps({"event": "model_loaded", "version": service.card["registered_version"],
                             "seconds": round(time.perf_counter() - t0, 3)}))
    except Exception as e:  # noqa: BLE001 - start anyway, report "not ready"
        service = None
        app.config["LOAD_ERROR"] = f"{type(e).__name__}: {e}"
        log.error(json.dumps({"event": "model_load_failed", "error": app.config["LOAD_ERROR"]}))
    app.config["SERVICE"] = service

    # -------------------------------------------------------------- request id + timing + log line
    @app.before_request
    def _start():
        g.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        g.t0 = time.perf_counter()

    @app.after_request
    def _finish(resp):
        ms = (time.perf_counter() - g.t0) * 1000
        resp.headers["X-Request-ID"] = g.request_id
        resp.headers["X-Served-By"] = HOSTNAME     # which copy answered (Kubernetes: the pod name)
        log.info(json.dumps({"event": "request", "request_id": g.request_id, "method": request.method,
                             "path": request.path, "status": resp.status_code, "ms": round(ms, 2)}))
        return resp

    def error(status: int, message: str, **extra):
        return jsonify({"error": message, "status": status, "request_id": g.request_id, **extra}), status

    @app.errorhandler(HTTPException)
    def _http_error(e):              # 404, 405, ... as JSON instead of HTML pages
        return error(e.code, e.description)

    @app.errorhandler(Exception)
    def _unexpected(e):              # never leak a stack trace to the caller; log it instead
        log.exception("unhandled error")
        return error(500, "internal error")

    # -------------------------------------------------------------- endpoints
    @app.get("/")
    def index():
        return jsonify({"service": "Voyage Analytics API", "api_version": API_VERSION,
                        "endpoints": {"GET /health/live": "process is up", "GET /health/ready": "model loaded",
                                      "GET /api/v1/model-info": "model in service",
                                      "GET /api/v1/catalog": "valid cities, routes, agency classes",
                                      "POST /api/v1/flights/predict": "flight price (object or list of objects)",
                                      "POST /api/v1/users/gender/predict": "gender label from a name (see limitations)",
                                      "GET /api/v1/hotels": "the hotel catalogue",
                                      "POST /api/v1/hotels/recommend": "hotel suggestions for a traveller (favourites, not a prediction)"}})

    @app.get("/health/live")
    def live():
        return jsonify({"status": "alive"})

    @app.get("/health/ready")
    def ready():
        if app.config["SERVICE"] is None:
            return error(503, "model not loaded", detail=app.config["LOAD_ERROR"])
        gender = app.config["GENDER"]
        hotels_svc = app.config["HOTELS"]
        return jsonify({"status": "ready", "model_version": app.config["SERVICE"].card["registered_version"],
                        "gender_model_version": gender.card["registered_version"] if gender else None,
                        "recommender_version": hotels_svc.card["registered_version"] if hotels_svc else None,
                        "api_version": API_VERSION, "served_by": HOSTNAME})

    @app.get("/api/v1/model-info")
    def model_info():
        if app.config["SERVICE"] is None:
            return error(503, "model not loaded")
        info = app.config["SERVICE"].info()
        gender = app.config["GENDER"]
        if gender:
            c = gender.card
            info["gender_classifier"] = {
                "name": c["registered_model"], "version": c["registered_version"], "type": c["chosen_model"],
                "test_metrics": {k: round(v, 4) for k, v in c["test_metrics"].items()},
                "confidence_threshold": c["confidence_threshold"], "limitations": c["limitations"]}
        hotels_svc = app.config["HOTELS"]
        if hotels_svc:
            c = hotels_svc.card
            info["hotel_recommender"] = {
                "name": c["registered_model"], "version": c["registered_version"], "type": c["chosen_model"],
                "purpose": c["purpose"], "promotion": c["promotion"], "approval": c["approval"],
                "test_metrics": {k: round(v, 4) for k, v in c["test_metrics"].items()},
                "gain_vs_random_hit_at_3": c["gain_vs_random_hit_at_3"], "limitations": c["limitations"]}
        return jsonify(info)

    @app.get("/api/v1/hotels")
    def hotels_catalogue():
        svc = app.config["HOTELS"]
        if svc is None:
            return error(503, "recommender not loaded")
        return jsonify({"hotels": svc.rec.hotels})

    @app.post("/api/v1/hotels/recommend")
    def recommend_hotels():
        svc = app.config["HOTELS"]
        if svc is None:
            return error(503, "recommender not loaded")
        body = request.get_json(silent=True)
        if body is None:
            return error(400, "body must be JSON (Content-Type: application/json)")
        q, msg = svc.check(body)
        if msg:
            return error(400 if "origin" not in msg else 422, msg)
        out = svc.recommend(q)
        model = {"name": svc.card["registered_model"], "version": svc.card["registered_version"]}
        note = None if out["recommendations"] else "no hotel matches the budget"
        return jsonify({**out, "purpose": svc.card["purpose"], "note": note, "model": model,
                        "request_id": g.request_id})

    @app.post("/api/v1/users/gender/predict")
    def predict_gender():
        """Gender LABEL from a name. Never logged (the request log has no body). See limitations."""
        svc = app.config["GENDER"]
        if svc is None:
            return error(503, "gender model not loaded")
        body = request.get_json(silent=True)
        if body is None:
            return error(400, "body must be JSON (Content-Type: application/json)")
        items = body if isinstance(body, list) else [body]
        if not items:
            return error(400, "empty list")
        if len(items) > MAX_BATCH:
            return error(400, f"at most {MAX_BATCH} names per request")
        names = []
        for i, item in enumerate(items):
            name, msg = svc.check(item)
            if msg:
                return error(400, msg if len(items) == 1 else f"item {i}: {msg}")
            names.append(name)
        results = svc.predict(names)
        model = {"name": svc.card["registered_model"], "version": svc.card["registered_version"],
                 "confidence_threshold": svc.threshold}
        note = ("Predicts the data's gender LABEL from the first name only. 'none' is an undocumented "
                "category. Test accuracy about 53% (3 labels); use for aggregate analysis only.")
        payload = results[0] if not isinstance(body, list) else {"predictions": results}
        return jsonify({**payload, "model": model, "note": note, "request_id": g.request_id})

    @app.get("/api/v1/catalog")
    def catalog():
        if app.config["SERVICE"] is None:
            return error(503, "model not loaded")
        return jsonify(app.config["SERVICE"].catalog)

    @app.post("/api/v1/flights/predict")
    def predict():
        svc = app.config["SERVICE"]
        if svc is None:
            return error(503, "model not loaded")
        body = request.get_json(silent=True)
        if body is None:
            return error(400, "body must be JSON (Content-Type: application/json)")
        items = body if isinstance(body, list) else [body]
        if not items:
            return error(400, "empty list")
        if len(items) > MAX_BATCH:
            return error(400, f"at most {MAX_BATCH} flights per request")
        clean = []
        for i, item in enumerate(items):
            ok, msg, status = svc.check(item)
            if msg:
                return error(status, msg if len(items) == 1 else f"flight {i}: {msg}")
            clean.append(ok)
        prices = svc.predict(clean)
        results = [{"price": p, "currency": "price units (not stated in the data)",
                    "input": {k: c[k] for k in ["from", "to", "flightType", "agency"]},
                    "route": {"distance_km": c["distance"], "duration_h": c["time"]}}
                   for p, c in zip(prices, clean)]
        model = {"name": svc.card["registered_model"], "version": svc.card["registered_version"]}
        payload = results[0] if not isinstance(body, list) else {"predictions": results}
        return jsonify({**payload, "model": model, "request_id": g.request_id})

    return app
