# Phase 4: Flight-price regression model + MLflow tracking

> **One-line summary for the video:** "Because every route, class and agency combination has one fixed price, I
> judged models on combinations they had never seen, against two simple baselines. A log-linear model,
> route base price × class factor × agency factor, won with a test error of 3.9%, against 22% for a rate card.
> Every candidate is tracked in MLflow; the winner passes a quality gate, is registered as a numbered version and
> gets the 'champion' alias, and that is the exact file the API serves."

---

## 1. Where this sits in the pipeline

```
 2 setup → 3 data → [4 regression + MLflow] → 5 Flask API → 6 Docker → 7 Kubernetes → 8 Airflow → 9 Jenkins
```
This phase produces the thing everything after it serves, packages, scales, retrains and deploys:
`models/flight_price/` (the champion model + its card + the route catalogue), and the MLflow record of how it was
chosen. Brief objectives covered: **1 (regression model)** and **7 (MLflow tracking and versioning)**.

## 2. Files

| File | What it does |
|---|---|
| `src/voyage/features.py` | `prepare()`: the model's inputs, shared by training and the API; `combo_table()`: 271,888 rows → 490 combinations; `catalog()`: known routes and which classes each agency sells |
| `src/voyage/regression.py` | The 8 candidates (2 baselines + 6 models), weighted metrics, the group splits, cross-validation, the quality gate |
| `src/voyage/style.py` | Chart style, now shared by notebooks and scripts |
| `02_regression_mlflow/train_regression.py` | The training pipeline (7 steps, see its header). Since Phase 8 it calls the same step functions as the Airflow DAG (`src/voyage/pipeline.py`) and adds the charts |
| `02_regression_mlflow/results/` | `cv_results.csv` (every candidate), `regression_report.json` (everything about the run), `test_predictions.csv` |
| `models/flight_price/model.skops` | **The champion model** (safe skops format) |
| `models/flight_price/model_card.json` | Version, MLflow run id, metrics, features, data fingerprint, trusted types |
| `models/flight_price/catalog.json` | 70 known routes with distance and time; which classes each agency sells |
| `setup/start_mlflow.ps1` | Starts the MLflow server (store outside OneDrive) |
| `tests/test_regression.py` | 10 tests: features, metrics, baseline, model mechanics, gate rules, split, the exported model |
| `docs/images/p4_c01…c05_*.png` | The 5 charts |

## 3. Concepts, explained simply

### MLOps in one picture
- **In simple words:** a notebook model is a dish cooked once. MLOps makes it a restaurant: the recipe is written
  down (code), every attempt is recorded (MLflow), only dishes that pass tasting are served (quality gate), each
  served version has a number (registry), and the kitchen can cook it again identically (reproducibility).

### MLflow tracking: experiment, run, params, metrics, artifacts
- **Experiment** = a folder for one problem (`flight-price`).
- **Run** = one attempt, with its **params** (settings, e.g. `learning_rate=0.05`), **metrics** (results, e.g.
  `cv_rmse=41.1`), **tags** (labels, e.g. data fingerprint) and **artifacts** (files: charts, reports, the model).
- **Nested runs:** each training session is a parent run; each of the 8 candidates is a child run inside it.
- **Analogy:** a lab notebook where every experiment gets a page, filled in automatically and never lost.
- **In our project:** 2 training sessions so far = 2 parent runs + 16 child runs (18 runs).

### Tracking server, backend store, artifact store
- The **server** (`mlflow server`, port 5000) is a small website + API that scripts log to and you browse.
- **Backend store** = a database for the small things (params, metrics, registry): SQLite `mlflow.db`.
- **Artifact store** = a folder for the big things (models, charts): `mlflow-voyage/artifacts`.
- **Why outside OneDrive:** OneDrive syncing a database file while MLflow writes to it can lock or corrupt it.
- **Why a server and not just files:** in Phase 8, Airflow runs in a Docker container and must log to the same
  place over the network (`host.docker.internal:5000`).

### Model registry, versions and aliases
- **Registry** = the official list of models allowed into service. Each registration creates a new **version**
  (1, 2, 3…), linked to the run that produced it.
- **Alias** = a movable name tag on one version. `champion` marks the version in service. Promoting a new model
  = moving the tag; rolling back = moving it back. Nothing is overwritten.
- **Analogy:** numbered recipe cards in a binder, with a sticky note "today's menu" on one of them.
- **In our project:** `flight-price-regressor` v1 and v2; `champion` → v2.

### Signature and input example
- The **signature** records exactly which columns (and types) the model expects and what it returns. MLflow and
  any loader can check requests against it. Ours: `from, to, route, flightType, agency, distance → price`.

### Train / validation / test, and cross-validation
- **Test set:** 20% of combinations put away at the start and used **once**, at the end. Never for choosing.
- **Cross-validation (5-fold):** the other 80% is cut into 5 parts; each model is trained 5 times, each time
  tested on the part it didn't see. Choosing a model this way can't "peek" at the test set.
- **Group split (the key decision):** we split by **combination**, not by row. A combination appears thousands
  of times; a random row split would put it in train and test, and memorising would look like skill.

### Baselines
- **In simple words:** the simplest sensible answers, to prove the model adds something.
- **In our project:** "always the average price" and a **rate card** (class price per km × distance), the rule a
  travel agent could use by hand. A model that can't clearly beat the rate card isn't worth deploying.

### Metrics, and what they mean for the business
| Metric | Meaning | Our test result |
|---|---|---|
| **MAE** | average size of the error, in price units | 35.6 |
| **RMSE** | like MAE but punishes big misses more (used for choosing and for the gate) | 44.0 |
| **R²** | share of price differences explained (1 = all) | 0.984 |
| **MAPE** | average error as % of the price: easiest for a manager | 3.9% |
All are **weighted by flight legs sold**, so a combination sold 2,000 times counts 2,000 times, exactly as if we
had trained on all 271,888 rows (but about 500× faster on the 490 combinations).

### Why a log-linear model
- Prices behave like **multiplications**: a route has a base price, first class multiplies it, an agency multiplies
  it. Taking the **log** turns multiplications into additions, which a linear model learns directly.
- **Explainable:** the learned factors are the explanation: first class **×1.78**, premium **×1.39**, agencies
  **×1.00** (they don't change prices). These match the ratios measured straight from the data (1.78 and 1.40).
- **Its limit:** it needs the route's base price, so it can't price a route it has never seen (stress test).

### Quality gate
- A new model goes into service only if it **beats the best baseline's test RMSE by at least 50%** and is **no more
  than 5% worse than the current champion**. Airflow (Phase 8) will apply the same gate automatically.

### Refit on all data
- The test score comes from a model trained on 80%. The model put into service is then retrained on **all 490**
  combinations (more information, same recipe). Standard practice; both numbers are reported.

### skops instead of pickle (security)
- Our exported file is `model.skops`. Loading it only rebuilds object types on an approved list. Our chosen model
  needs nothing extra; the tree models need exactly one reviewed scikit-learn type each.

### Training/serving skew
- If the API built the `route` feature differently from training, the model would get inputs it never learned.
  Both call `features.prepare()`, so they can't differ.

## 4. Results

### Cross-validation (80% of combinations; held-out combinations vs held-out routes)

| Candidate | CV MAE (unseen combination) | CV RMSE | R² | MAE (unseen route, stress test) |
|---|---|---|---|---|
| mean_price (baseline) | 306.7 | 367.0 | 0.00 | 310.0 |
| rate_card (baseline) | 220.4 | 260.9 | 0.49 | 227.6 |
| linear | 87.6 | 111.5 | 0.908 | 106.7 |
| **log_linear_route (chosen)** | **33.6** | **41.1** | **0.987** | 255.9 |
| random_forest | 57.4 | 75.6 | 0.958 | 125.0 |
| gradient_boosting (best of 3) | 42.8 | 52.4 | 0.980 | 106.8–112.1 |

### The chosen model on the untouched test set (98 combinations, 18.6% of legs)

| | MAE | RMSE | R² | MAPE |
|---|---|---|---|---|
| **log_linear_route** | **35.6** | **44.0** | **0.984** | **3.9%** |
| rate_card baseline | 183.5 | 224.3 | 0.570 | 22.0% |
| mean_price baseline | 292.0 | 342.3 | 0.00 | 36.7% |

- Error by class (test MAE): economic 25, premium 30, first class 50 (rate card: 158 / 188 / 200).
- Fit to all known prices after the final refit: MAE 28.5, MAPE 3.3%.
- **Quality gate:** v1 passed (no champion yet); v2 passed against v1 (RMSE 43.98 vs 43.98).
- **Reproducible:** retraining gave exactly the same test RMSE (43.98); v1 and v2 are identical models.
- **Registry = exported file:** loading `models:/flight-price-regressor@champion` and `model.skops` gives identical
  predictions on all 490 combinations (max difference 0.0).
- Training run time: about 2 minutes (most of it the tree models' cross-validation).
- Tests: **24 passed** (14 data + 10 regression).

### The honest framing (say this in the video)
- For combinations already sold, a lookup table would quote the exact price. The model's value is **structure**:
  it learned *how* prices are built (route × class × agency), so it can price a class or agency on a known route
  where no price exists yet, explain its answer, and be retrained when prices change.
- **No model wins both tests** (chart 2): the route-based model is best when the route is known (the only case
  the API accepts, since it needs the route's distance), gradient boosting is better on brand-new routes.
- The data is synthetic and the currency unstated, so these numbers describe this dataset, not real airfares.

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | A candidate failed: "operation 'mul' not supported for dtype 'bool[pyarrow]' with dtype 'float64'" | pandas 3 text columns are pyarrow-backed; comparing them gives a pyarrow boolean that can't be multiplied by numbers | The error message named both types | Dropped that hand-made interaction feature; the log-linear model expresses class × route directly | Library defaults change between versions: test small pieces first |
| 2 | `KeyError: 'regressor'` when passing sample weights | Wrong parameter path for a model wrapped in `TransformedTargetRegressor` | Traceback into scikit-learn's pipeline code | Every candidate now ends in a step called `model`, trained with one call: `fit(X, y, model__sample_weight=n)` | One uniform interface removes a whole class of bugs |
| 3 | First idea for a fair test (random row split) would have made every model look perfect | Each combination repeats thousands of times with one fixed price | Phase 3 finding + 490 combinations, 0 with two prices | Split and cross-validate by **combination**; stress test by **route** | Design the test around how the data was generated |
| 4 | MLflow server would start 4 worker processes | Its default | Read `mlflow server --help` | `--workers 1` (one user, 7.7 GB RAM) | Check defaults against your machine |
| 5 | PowerShell printed a red "NativeCommandError" although training succeeded | MLflow writes progress bars to the error stream; PowerShell treats any error-stream text as an error | Exit code was 0 and all outputs existed | Ignore it, or redirect `2>$null` when the exit code is what matters | Trust the exit code, not the colour |
| 6 | The test run reported "24 passed in 36808 s (10 h)" | The PC slept / the network dropped while it ran; the timer counted wall-clock time | Normal runs take a few seconds; the date changed during the run | None needed | Read timings critically |
| 7 | Chart 1's legend covered a bar | Default legend position | Looked at the PNG | Legend outside the plot; retrained (which also proved reproducibility) | Look at every chart |

## 6. How to run it

Start the MLflow server (leave this window open):

```powershell
powershell -ExecutionPolicy Bypass -File setup\start_mlflow.ps1
```
In a second window, from the repo folder:

```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I 02_regression_mlflow/train_regression.py
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -m pytest -q
```
Open http://127.0.0.1:5000 → **Model training** → experiment `flight-price` (runs) and **Model registry**.

## 7. What to show in the video
- **Section 4 (Model development):** chart 1 (baselines vs models), chart 5 (the learned factors: "first class
  ×1.78, agencies ×1.00"), the test table (MAPE 3.9% vs 22% for the rate card). Say why the split is by combination.
- **Section 5 (MLflow):** the runs page (one parent run, 8 child runs), one child run's params and metrics, the
  registry with v1/v2 and the `champion` alias. One line: "the API serves exactly this registered version".
- **Section 7 (Challenges):** the fixed-price trap and the stress test (chart 2: no model wins both).

## 8. Check yourself (likely interview questions)
1. **How does MLflow help manage model versions?** Every registration creates a numbered version linked to the run
   (code, data fingerprint, params, metrics) that made it. The `champion` alias marks the one in service;
   promoting or rolling back is moving the alias, so nothing is lost or overwritten.
2. **Why not a random train/test split?** Each combination has one price repeated thousands of times. A random
   split puts it in both sets, so memorising scores perfectly. Splitting by combination tests real skill.
3. **Why did a simple log-linear model beat gradient boosting?** Prices are built by multiplying a route price by
   class and agency factors; in log space that is exactly a linear model, so it needs very little data per factor.
4. **When would you choose gradient boosting instead?** If the API had to price routes it has never seen: in the
   stress test boosting's error was about 107 against 256 for the log-linear model.
5. **What is your quality gate?** At least 50% better RMSE than the best baseline, and no more than 5% worse than
   the current champion. Otherwise the version is registered but tagged "failed" and not promoted.
6. **What are MAE, RMSE, R² and MAPE, and which would you show a manager?** Average error, error that punishes big
   misses, share of variation explained, and average % error. MAPE: "quotes are off by 3.9% on average".
7. **Why weight by flight legs?** So each sold ticket counts once: the metrics equal those on all 271,888 rows,
   while training on 490 combinations is about 500× faster.
8. **How do you know the training is reproducible?** Retraining gave the same test RMSE to the last digit, and the
   registered model and exported file predict identically on all 490 combinations.
9. **Why skops and not pickle?** Loading a pickle can run hidden code. skops only rebuilds approved types; we trust
   exactly the ones our models need.
10. **How do you prevent training/serving skew?** Training and the API both build inputs with the same
    `features.prepare()` function, and the model's signature records the expected columns.
