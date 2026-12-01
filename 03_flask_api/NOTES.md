# Phase 5: REST API with Flask (real-time flight prices)

> **One-line summary for the video:** "The model is served by a Flask REST API. A client POSTs a flight as JSON;
> the API checks it against the route catalogue, looks up the distance, builds the features with the same
> function used in training, and returns the price with the model version and a request id, in about 10 ms.
> Bad requests get a clear 400 or 422, and separate live/ready checks tell Kubernetes when to restart the
> service and when to send it traffic."

---

## 1. Where this sits in the pipeline

```
 4 regression + MLflow ──(models/flight_price/)──▶ [5 Flask API] → 6 Docker → 7 Kubernetes → 9 Jenkins
                                                        ▲
                                    11 Streamlit app calls it over HTTP
```
Phase 4 produced a model file; this phase turns it into a **service** other programs can call. Docker (Phase 6)
packages exactly this app, Kubernetes (Phase 7) runs copies of it, Jenkins (Phase 9) tests and deploys it, and the
Streamlit app (Phase 11) is its first user. Brief objective covered: **2 (REST API for the regression model)**.

## 2. Files

| File | What it does |
|---|---|
| `03_flask_api/voyage_api.py` | The API: `FlightPriceService` (loads model + card + catalogue, validates, predicts) and `create_app()` (endpoints, error handling, request ids, logging) |
| `03_flask_api/serve.py` | Starts the API with **waitress** (production server), settings from environment variables |
| `03_flask_api/demo_requests.ps1` | Calls the running API with 3 valid and 3 invalid requests |
| `03_flask_api/benchmark.py` | Measures latency and throughput against the running API |
| `03_flask_api/results/` | `demo_requests.txt` (real requests and answers), `benchmark.json` (after), `benchmark_before_lean_prepare.json`, `latency_breakdown_before_lean_prepare.json` |
| `tests/test_api.py` | 20 tests: health, info, predictions, 12 kinds of bad request, "model missing" |
| `src/voyage/features.py` | `prepare()` made faster and now also accepts a list of dicts (see problem 3) |

## 3. Concepts, explained simply

### API and REST
- **API** (application programming interface): a way for one program to ask another for something.
- **REST**: the most common style of web API. Each thing has an address (**endpoint**, e.g.
  `/api/v1/flights/predict`), you use standard **HTTP methods** (`GET` = read, `POST` = send data to be processed),
  and data travels as **JSON** text.
- **Analogy:** a restaurant counter. The menu lists what you can ask for (endpoints), you hand in an order slip
  in a fixed format (JSON), and you get a numbered receipt (request id) with your answer or a clear "we don't
  serve that".

### Request → response flow (our `/predict`)
```
POST JSON {"from","to","flightType","agency"}
  → is it JSON?                         no → 400
  → all 4 fields, all text?             no → 400
  → known cities / class / agency?      no → 422
  → route exists? agency sells class?   no → 422
  → distance + duration from catalogue (never typed by the user)
  → features.prepare()  (same function as training: no training/serving skew)
  → model.predict()
  → 200 {"price", "input", "route", "model": {name, version}, "request_id"}
```

### HTTP status codes we use
| Code | Meaning | Example |
|---|---|---|
| 200 | OK | a price |
| 400 | Bad request: the request itself is malformed | not JSON, missing field, number instead of text |
| 422 | Understood, but impossible | unknown city, Rio → Salvador, FlyingDrops + economic |
| 404 / 405 | No such address / wrong method | `GET /predict` |
| 503 | Service unavailable | model not loaded |
| 500 | Our bug | never shows a stack trace; logged instead |

### Flask and the application factory
- **Flask** is a small Python library for web apps: you write a function and attach it to an address with
  `@app.post("/api/v1/flights/predict")`.
- **Application factory** (`create_app(model_dir)`): the app is built by a function, so tests can build one with a
  test model folder or an empty one, and Docker can choose the folder with `MODEL_DIR`.

### WSGI and waitress (why not `flask run`)
- **WSGI** is the standard plug between Python web apps and web servers.
- Flask's own server prints a warning: development only (one request at a time, not hardened).
- **waitress** is a production WSGI server: several requests at once (threads), protection against slow clients,
  pure Python so it runs the same on Windows and in Linux containers.

### Liveness vs readiness
- **Liveness** (`/health/live`): "is the process running?" If not, Kubernetes **restarts** it.
- **Readiness** (`/health/ready`): "can it do its job?" (model loaded). If not, Kubernetes **stops sending traffic**
  but doesn't restart it.
- **In our project:** with no model, the API starts, says alive = 200, ready = 503, and refuses predictions with
  503 instead of crashing (tested).

### Load once, predict many
- Loading the model takes **about 3 s**; one prediction takes a few milliseconds. So the model is loaded once at
  start-up and kept in memory. That 3 s is also why Kubernetes must wait before sending traffic (Phase 7).

### Request id and structured logs (the start of monitoring)
- Every response carries `X-Request-ID`; every request is logged as one JSON line (id, path, status, ms). A user's
  complaint can be traced to the exact log line, and the lines can be counted and graphed (error rate, latency).

### Validation and the route catalogue
- The API only quotes what exists: 9 cities, 70 routes, and the classes each agency actually sells
  (`catalog.json`, saved with the model). Refusing impossible requests beats returning a confident nonsense price.

## 4. Results

### Real HTTP requests to the running server (`results/demo_requests.txt`)
| Request | Status | Answer |
|---|---|---|
| `GET /health/ready` | 200 | `{"status": "ready", "model_version": "2"}` |
| Recife → Florianopolis, firstClass, FlyingDrops | 200 | **price 1391.01** (real price in the data 1434.38: 3.0% off, in line with the 3.9% average) |
| Batch of 2 (same route, firstClass/FlyingDrops and economic/Rainbow) | 200 | 1391.01 and 776.84 |
| Missing `agency` | 400 | `missing field(s): agency` |
| Rio de Janeiro → Salvador | 422 | `no flights are sold from Rio de Janeiro (RJ) to Salvador (BH)` |
| FlyingDrops + economic | 422 | `FlyingDrops does not sell economic (sells: ['firstClass'])` |

### Speed (`results/benchmark.json`; 20 warm-up requests, then medians)
| Measure | Before optimisation | After |
|---|---|---|
| One flight per request, median (p95) | 11.8 ms (16.8) | **9.7 ms (15.1)** |
| 100 flights per request, median | 16.5 ms | **12.5 ms** (0.125 ms per flight) |
| 8 clients at once, throughput | 69 req/s, median 113 ms | **97 req/s, median 78 ms**, 0 errors |
| Model load at start-up | about 3.1 s | (unchanged) |
Measured a few minutes apart on the same PC; background load varies, so treat differences under ~2 ms as noise.

What the numbers say:
- **Batching** 100 flights costs barely more than 1: the fixed cost is per request, not per flight.
- **Under concurrency latency climbs** (10 ms alone → 78 ms with 8 clients): one Python process mostly computes
  one prediction at a time, so requests queue. More **copies** of the service is the fix: Kubernetes, Phase 7.

### Tests
**45 passed** in about 6 s (20 API tests + 25 earlier).

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | The demo script showed status 400/422 but an **empty** error body | In Windows PowerShell 5.1, 4xx/5xx answers become exceptions and the body stream is already consumed | The status code was right, only the text was missing; the API tests showed the body exists | Read `$_.ErrorDetails.Message` | Check whether the bug is in the service or in the tool you look through |
| 2 | One request took ~12 ms, most of it **not** the model | Timing each step showed building the one-row input table (8.2 ms) took longer than predicting (7.2 ms) | Per-step medians after warm-up | `prepare()` builds the table from plain Python lists (0.8 ms vs 3.5 ms measured side by side); identical predictions on all 490 combinations | Measure before optimising; the slow part is often not where you expect |
| 3 | (Risk) The faster `prepare()` might change predictions | Any change to feature code can cause training/serving skew | Checked the model's error on all 490 combinations: MAE 28.4986 before and after; new test that DataFrame and list inputs give identical tables | None needed | Prove an optimisation changed nothing that matters |

## 6. How to run it

Start the API (leave the window open):

```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" 03_flask_api\serve.py
```
In a second window, from the repo folder:

```powershell
powershell -ExecutionPolicy Bypass -File 03_flask_api\demo_requests.ps1
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I 03_flask_api\benchmark.py
```
One request by hand:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/flights/predict -ContentType "application/json" -Body '{"from": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "firstClass", "agency": "FlyingDrops"}'
```

## 7. What to show in the video (section 4, *Model Development & Serving Design*)
1. The request → response flow diagram (section 3 above).
2. Run `demo_requests.ps1`: one good price (with model version and request id), then the three refusals.
3. One sentence on the design: "the model loads once; training and the API share `prepare()`; live and ready are
   separate checks; every request gets an id and a log line."
4. The benchmark: "about 10 ms per request; 100 flights in 12.5 ms; under 8 parallel clients latency grows, which
   is why the next step runs several copies on Kubernetes."

## 8. Check yourself (likely interview questions)
1. **How would you productionise an ML model for real-time travel pricing?** Export the trained model with its
   catalogue, serve it behind a REST API with input validation, a production WSGI server, health checks and
   request logging; package it in Docker; run several replicas on Kubernetes; retrain and redeploy through
   Airflow and CI/CD with a quality gate.
2. **What is the difference between 400 and 422?** 400 = the request is malformed (not JSON, missing field); 422 =
   well-formed but impossible (unknown city, a route or class that isn't sold).
3. **Why doesn't the user send the distance?** Distance is fixed per route; letting users type it invites errors.
   The API looks it up from the catalogue saved with the model.
4. **What is the difference between liveness and readiness?** Liveness: is the process up (restart it if not).
   Readiness: can it serve (send traffic only if yes). A model that failed to load is alive but not ready.
5. **Why waitress instead of Flask's server?** Flask's server is for development (one request at a time, not
   hardened). waitress is a production WSGI server, multi-threaded, works on Windows and Linux.
6. **Why load the model at start-up?** Loading takes about 3 s, a prediction about 5 ms. Loading per request would
   make every answer 300× slower.
7. **How do you avoid training/serving skew?** The API and training both call `features.prepare()`; the model's
   signature lists the expected columns; a test checks both input types give identical tables.
8. **How fast is it, and how would you scale it?** About 10 ms per request, 97 req/s with 8 clients on one process.
   To scale: batch requests, and run more replicas behind a load balancer (Kubernetes), adding replicas
   automatically when CPU rises.
9. **How would you trace a customer complaint about a wrong price?** By the request id in the response: it matches
   a log line with the path, status and latency, and the response names the model version that answered.
