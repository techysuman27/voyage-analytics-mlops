# Phase 11: Hotel suggestions and the Streamlit app

> **One-line summary for the video:** "For hotel suggestions I measured whether anything can predict a traveller's
> next booking. Their own history beats popularity, but not a random pick: next trips are nearly random in this
> data. So the corrected quality gate failed, and instead of pretending, I deployed the model as what it honestly
> is: a 'your favourites' list ranked by the traveller's own stays, budget and departure city, promoted by a recorded
> human decision. The Streamlit app turns it into a trip planner: three hotel suggestions, round-trip flight prices
> from the price model, and the total cost, all served live by the API."

---

## 1. Where this sits in the pipeline

```
 trips + hotels ─▶ [recommender: counts per traveller / per origin city, as JSON] ─▶ MLflow "hotel-recommender"
                                                                                       v2 = champion (manual approval)
                                                                                       │ export
 Streamlit app (Docker, :8501) ──HTTP──▶ API 1.3.0 on Kubernetes (:8080) ◀── models/hotel_recommender/
   plan a trip · flight price · insights · models        (Jenkins build #11 deployed it)
```
Brief objective covered: **9 (recommendation model + Streamlit app with insights and visualisations)**. The app is
the user-facing end of the whole system: it uses all three deployed models through the API.

## 2. Files

| File | What it does |
|---|---|
| `src/voyage/recommendation.py` | `Recommender` (fit, scores, recommend, JSON save/load), evaluation helpers, exact random expectation, paired bootstrap |
| `09_recommendation_streamlit/train_recommender.py` | Validation/test evaluation, MLflow tracking, corrected gate, `--approve-manual-promotion`, registry, export |
| `09_recommendation_streamlit/mlflow_model.py` | MLflow **model from code**: the registry stores this file + the JSON, nothing pickled |
| `09_recommendation_streamlit/app.py` | The Streamlit app (4 tabs) |
| `09_recommendation_streamlit/Dockerfile.ui`, `compose.yml` | The app's image (non-root, health check) and how to run it |
| `09_recommendation_streamlit/results/` | `validation_results.csv`, `recommendation_report.json`, the model state |
| `models/hotel_recommender/` | `recommender.json` + `model_card.json` (purpose, approval, limitations) |
| `03_flask_api/voyage_api.py` | API 1.3.0: `GET /api/v1/hotels`, `POST /api/v1/hotels/recommend` |
| `tests/test_recommendation.py`, `tests/test_streamlit_app.py` | 15 + 3 tests (the app is run against a real API with Streamlit's AppTest) |
| `docs/images/p11_c01_validation.png`, `p11_c02_hit_at_k.png` | The 2 charts |

## 3. Concepts, explained simply

### What "recommending" means here
- There are 9 hotels, **one per city**, with fixed prices. Recommending a hotel is recommending a **destination**.
- Data are **implicit feedback**: bookings show what people did, not what they liked (no ratings).

### How to evaluate a recommender honestly
- **Leave-last-out:** for each traveller, hide their **last** booking and ask: was it among the hotels we'd have
  shown, using only what happened before? (Validation uses the second-to-last booking to choose the model; test uses
  the last one, once.)
- **Hit rate @3** = share of travellers whose next hotel was among the 3 suggestions. Also NDCG@3 (rewards higher
  places), MRR (1 / position of the right hotel).
- **The departure-city rule:** nobody books a hotel in the city they fly from (0% of 40,552 bookings), so every
  model, and the random baseline, choose among 8 hotels.
- **Random baseline, computed exactly:** a random order of 8 hotels puts the right one in the top 3 with probability
  3/8 = **37.5%**. (A single random draw is noisy: it scored 39.2% in validation by luck.)

### Paired bootstrap confidence interval
- The same 1,268 travellers are scored by each method. Resampling them 2,000 times shows how much the *difference*
  could move by chance. If the 95% interval includes 0, the gain isn't proven.

### Quality gate, corrected, and a human decision
- The first gate compared only with **popularity**, which here is *worse* than random (it only ever shows 4 hotels),
  so it "passed". Compared with the **stronger** baseline (random), the gain isn't significant: the gate **fails**.
- MLOps answer: an automatic gate fails → no automatic promotion. A person may still decide to promote, **on the
  record**. Here: promoted as **"your favourites"**, a ranking by the traveller's own stays (users *do* have weak real
  preferences: user × hotel association G = 15,498 vs at most 11,547 in shuffled data), explicitly **not** a
  next-trip prediction. MLflow stores who approved it, when, and why, next to the failed gate.

### "Model from code" in MLflow
- Instead of pickling a Python object, MLflow saves a small Python file (`mlflow_model.py`) plus the JSON state.
  Loading runs the file and reads the JSON: nothing hidden can execute, and the model is readable.

### Streamlit
- A Python library that turns a script into a web app: widgets (sliders, selects, buttons) and outputs (metrics,
  tables, charts). Each interaction re-runs the script top to bottom.
- **In our project the app holds no models.** Everything comes from the API, so the app always shows what is in
  production, and the models can change without touching the app.

## 4. Results

### Validation (2nd-to-last booking, 1,268 travellers)
| Candidate | hit@1 | hit@3 | NDCG@3 | Hotels ever shown |
|---|---|---|---|---|
| random (exact) | 12.5% | **37.5%** | 0.266 | 9 |
| global popularity | 11.8% | 35.2% | 0.251 | **4** |
| origin popularity | 11.7% | 38.6% | 0.271 | 9 |
| blend 0.3 / 0.5 / 0.7 | ~11.3% | 37.3–37.6% | ~0.260 | 9 |
| **personal frequency (chosen)** | 11.4% | 37.9% | 0.264 | 9 |

### Test (last booking, scored once)
- Chosen model: **hit@1 13.0%, hit@3 39.6%, NDCG@3 0.279**.
- vs popularity (35.5%): **+4.1 points, 95% CI +0.7 to +7.6**: a real but small gain.
- vs random (37.5%): **+2.1 points, 95% CI −0.5 to +4.7**: not proven. Chart 2: every line hugs the random diagonal.
- Corrected gate: **FAIL**. Registry: v1 tagged *withdrawn* (its gate only compared with popularity); **v2 = champion
  by manual promotion** (approved by Suman Sadhukhan, reason recorded). The registry model gives the same answers as
  the local one.

### The live system
- API 1.3.0 deployed by **Jenkins build #11** (97 tests in CI, 0 failed, 6 skipped); `/health/ready` reports price v3,
  gender v2, recommender v2.
- Example: traveller 0 flying from Recife, 3 nights, economy, CloudFy → **Hotel K, Salvador: 2,425.13** ("you stayed
  here 7 times"), Hotel BD, Natal: 1,491.26, Hotel AF, São Paulo: 1,770.85 (round-trip flights + hotel).
- App container: healthy, about 70 MB of memory; image 796 MB.
- **99 tests pass** locally (18 new).

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | The first gate "passed" | It compared only with popularity, which is weaker than random here | Validation table: the random draw (39.2%) beat every model | Gate compares with the stronger baseline; random computed exactly (3/8); v1 withdrawn | Choose baselines that are hard to beat, not easy ones |
| 2 | No model predicts the next trip | Destinations are nearly uniform (top hotel from any city: 14.4% vs 12.5% even) | Permutation test + bootstrap CI vs random | Served as "your favourites" by a recorded human decision; stated in the API, model card and app | When the data can't support the claim, change the claim, not the numbers |
| 3 | Validation chart: "random pick" label overlapped the title | Placement | Looked at the PNG | Redrew from saved results (no retraining, no extra registry version) | Charts can be fixed without re-running the model |
| 4 | The CI image would fail on `import streamlit` in the new app tests | The CI image installs only the API's packages | Noticed right after committing; confirmed `ModuleNotFoundError` in the CI image | `pytest.importorskip("streamlit")`; build #11 picked up the fix (the risky commit was never built alone) | Tests must declare what they need |
| 5 | Streamlit warned "`use_container_width` will be removed" | Newer Streamlit API | Container log | `width="stretch"` | Read the logs of a working app too |
| 6 | My first click on "Suggest hotels" showed nothing | The page was re-drawing (your clicks) when I clicked by screen position | Page text had no results; the API answered in 30 ms | Clicked by element reference | UI tests should target elements, not pixels (the AppTest tests do) |

## 6. How to run it

MLflow server running, then train (with or without the approval):

```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I 09_recommendation_streamlit\train_recommender.py
```
Run the app (API on Kubernetes at :8080):

```powershell
docker compose -f 09_recommendation_streamlit/compose.yml up -d --build
```
Open http://localhost:8501. Without Docker: `& "$HOME\venvs\voyage\Scripts\python.exe" -m streamlit run 09_recommendation_streamlit\app.py`.

## 7. What to show in the video (section 6, *Recommendation layer, app interface & monitoring*, ~2 min)
1. The app: pick a traveller and a departure city → three hotels with reasons, flights, total cost. "Everything here
   comes live from the API on Kubernetes."
2. Chart 2 (hit@k): "a traveller's history beats popularity by 4 points, but not a random pick: next trips are
   nearly random. So the automatic gate failed, and I promoted the model only as 'your favourites', recorded in
   MLflow." This honesty is a strong interview point.
3. Models tab: versions of all three models, the manual-promotion record, the limitations.
4. Monitoring (brief asks): request logs with ids, latency and status; health checks; MLflow history of every version;
   next step: log which suggestions users click and measure that (online evaluation).

## 8. Check yourself (likely interview questions)
1. **How does the recommender work?** It counts each traveller's past stays per hotel and ranks by them; popular hotels
   from the departure city fill the gaps; the departure city's own hotel is never suggested; an optional budget filters.
2. **How did you evaluate it?** Leave-last-out: predict each traveller's last booking from earlier ones; hit@3, NDCG@3,
   MRR; compared with popularity and an exact random baseline; paired bootstrap confidence intervals.
3. **Why did the quality gate fail, and why is it still deployed?** Its gain over random isn't significant. It's deployed
   for a different, honest purpose ("your favourites"), by a recorded human decision; the API, model card and app say
   it doesn't predict the next trip.
4. **What would make recommendations genuinely better?** More context (season, trip purpose, price sensitivity, group
   size), explicit feedback (ratings, clicks), more hotels per city, and online A/B testing of suggestions.
5. **Why Streamlit, and why does the app call the API instead of loading models?** Fast to build an interactive app in
   Python; calling the API means one source of truth: the app always shows the production models.
6. **How would you monitor the models over time?** Request logs and latency (already), data drift checks on inputs,
   outcome tracking (actual prices, clicked/booked suggestions), alerts, and retraining through the Airflow pipeline.
7. **Why no pickle for this model?** It's just counts, so JSON is enough, readable and safe; MLflow's model-from-code
   keeps it that way in the registry.
