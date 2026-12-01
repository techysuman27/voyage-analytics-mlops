# ✈️ Voyage Analytics: Integrating MLOps in Travel

**Three models, one production system.** A flight price model, a gender-label classifier and a hotel recommender,
built and evaluated honestly, then tracked in MLflow, served by a Flask REST API in Docker, run on Kubernetes,
retrained by Airflow, deployed by Jenkins on every commit, and used by a Streamlit trip planner.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-29.8-2496ED?logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-1.36-326CE5?logo=kubernetes&logoColor=white)
![Airflow](https://img.shields.io/badge/Airflow-3.3-017CEE?logo=apacheairflow&logoColor=white)
![Jenkins](https://img.shields.io/badge/Jenkins-LTS-D24939?logo=jenkins&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)

> Capstone project, Module 1 (MLOps), Masters in Data Science, AlmaBetter.
>
> **The three submission notebooks** (AlmaBetter's ML template, all outputs saved, run top to bottom in one go):
>
> | Notebook | Open in Colab |
> |---|---|
> | [`01_Flight_Price_Regression.ipynb`](10_submission/01_Flight_Price_Regression.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/techysuman27/voyage-analytics-mlops/blob/main/10_submission/01_Flight_Price_Regression.ipynb) |
> | [`02_Gender_Classification.ipynb`](10_submission/02_Gender_Classification.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/techysuman27/voyage-analytics-mlops/blob/main/10_submission/02_Gender_Classification.ipynb) |
> | [`03_Hotel_Recommendation.ipynb`](10_submission/03_Hotel_Recommendation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/techysuman27/voyage-analytics-mlops/blob/main/10_submission/03_Hotel_Recommendation.ipynb) |

---

## 📌 The problem

A travel company has three kinds of data: **users** (1,340), **flights** (271,888 legs = 135,944 round trips between
9 Brazilian cities, 2019–2023) and **hotel bookings** (40,552). It wants machine learning in its products, and it wants
those models to keep working after the notebook is closed:

1. **Predict the price of a flight** (regression), served in real time → objectives 1, 2
2. **Package and run it reliably**: containers, orchestration, scaling → objectives 3, 4
3. **Automate it**: retraining pipelines, CI/CD, experiment tracking → objectives 5, 6, 7
4. **Classify a user's gender** and deploy that model too → objective 8
5. **Recommend hotels** inside a web app with insights → objective 9

## 🏗️ Architecture

![System architecture](docs/images/architecture.svg)

**How the parts connect:**
- One shared package, **`src/voyage`**, holds the data loading, the data contract, the features and the model code.
  Training scripts, the API, Airflow, the tests and the notebooks all import it, so a feature is built the same way in
  training and in serving (no "training/serving skew").
- **MLflow** records every training run and keeps a registry of model versions. A **quality gate** decides whether a
  new version becomes the `champion`. The champion is exported to `models/` with a model card.
- **Airflow** retrains the price model weekly (only if the data changed) and promotes it only if it beats the champion.
- **Jenkins** runs on every commit: tests → build the Docker image → smoke-test it → roll it out on **Kubernetes** →
  verify through the Service, with automatic rollback.
- The **Streamlit** app holds no models: it calls the API, so it always shows what is in production.

## 🔄 Brief objectives → where they are

| # | Objective (brief) | Where | Key evidence |
|---|---|---|---|
| 1 | Regression model for flight prices | [`02_regression_mlflow/`](02_regression_mlflow), notebook 01 | Test MAPE **3.9%** on unseen combinations (rate card 22.0%) |
| 2 | REST API with Flask | [`03_flask_api/`](03_flask_api) | ~**10 ms** per prediction; 400/422 for bad requests; live/ready checks |
| 3 | Containerise with Docker | [`04_docker/`](04_docker) | 661 MB image, non-root, health check; all 490 prices identical to the PC |
| 4 | Deploy with Kubernetes | [`05_kubernetes/`](05_kubernetes) | **0 failed requests in 8,128** during pod kill, rollout, rollback; autoscaling 2 → 5 pods |
| 5 | Airflow workflows | [`06_airflow/`](06_airflow) | 3 paths proven: skip (11 s), retrain → champion v3, weak model rejected |
| 6 | CI/CD with Jenkins | [`07_jenkins/`](07_jenkins), [`Jenkinsfile`](Jenkinsfile) | Commit → verified deployment in **73 s**; a bad commit stopped by tests |
| 7 | MLflow tracking and registry | [`02_regression_mlflow/`](02_regression_mlflow), [`src/voyage/pipeline.py`](src/voyage/pipeline.py) | 3 registered models with a `champion` alias and quality gates |
| 8 | Gender classification, deployed | [`08_classification/`](08_classification), notebook 02 | 53% on 3 labels (guessing 34%), 89% female vs male; served with a confidence flag |
| 9 | Hotel recommender + Streamlit app | [`09_recommendation_streamlit/`](09_recommendation_streamlit), notebook 03 | Served honestly as "your favourites"; app plans a full trip from the live API |

## 🧰 Tech stack

| Layer | Technology | Role in this project |
|---|---|---|
| Data and ML | **pandas**, NumPy, SciPy, **scikit-learn** | Data contract, features, regression, classification, statistics |
| Experiment tracking | **MLflow** 3.18 (tracking server + registry) | Runs, metrics, charts, model versions, `champion` alias, safe model formats (skops, model-from-code) |
| Serving | **Flask** + waitress | REST API 1.3.0 with three model endpoints, input validation, JSON logs |
| Containers | **Docker** Desktop, Compose | API, Airflow, Jenkins and Streamlit images; pinned packages; health checks |
| Orchestration | **Kubernetes** (Docker Desktop, kubeadm v1.36) + metrics-server | Deployment, Service, probes, rolling updates, autoscaling (HPA) |
| Workflows | **Apache Airflow** 3.3 | Weekly retraining DAG with branching, quality gate and promotion |
| CI/CD | **Jenkins** LTS (Configuration as Code, Job DSL) | Pipeline from the repo's `Jenkinsfile`: test, build, smoke test, deploy, verify, roll back |
| App | **Streamlit** 1.67 | Trip planner: hotel suggestions + flight prices + total cost |
| Quality | pytest (99 tests), Streamlit AppTest | Data, models, API, manifests, DAG, pipeline, app |
| Notebooks | Jupyter, nbformat, nbconvert | Generated by builder scripts, executed with outputs saved, Colab-ready |

**Environment:** everything runs natively on **Windows 11** (Python 3.13 virtual environment) plus **Docker Desktop**
(for the containers and its built-in Kubernetes). No WSL was needed: every tool here either runs on Windows or runs in
a container. Machine: 4 cores, 7.7 GB RAM, so services were started one group at a time.

## 📁 Repository structure

```
voyage-analytics-mlops/
├── README.md
├── Jenkinsfile                       # the CI/CD pipeline (run by Jenkins on every commit)
├── requirements.txt / pyproject.toml # Windows environment; package `voyage` lives in src/
├── src/voyage/                       # ⭐ shared code: data, features, regression, classification, recommendation, pipeline, style
├── setup/                            # create the venv, download + fingerprint the data, smoke-test every tool, start MLflow
├── 01_data_understanding/            # how the 3 datasets connect, data contract, 14 charts
├── 02_regression_mlflow/             # flight price model: candidates, group CV, MLflow tracking, registry, gate
├── 03_flask_api/                     # the REST API (voyage_api.py), demo requests, benchmark
├── 04_docker/                        # API image, compose file, image smoke test
├── 05_kubernetes/                    # namespace, deployment, service, HPA, metrics-server, resilience + load tests
├── 06_airflow/                       # Airflow image, compose file, the retraining DAG
├── 07_jenkins/                       # Jenkins image, Configuration as Code, CI image, build evidence
├── 08_classification/                # gender-label classifier
├── 09_recommendation_streamlit/      # hotel recommender + the Streamlit app (and its image)
├── 10_submission/                    # ⭐ the 3 submission notebooks (AlmaBetter template) + their builders
├── models/                           # exported champions (model files + model cards), baked into the API image
├── tests/                            # 99 tests
├── build/nbtools.py                  # notebook builder: setup cell (local + Colab), chart style
├── data/raw/                         # CSVs downloaded by setup/01_get_data.py (not committed; MANIFEST.json is)
└── docs/
    ├── images/                       # architecture diagram + every chart
    ├── screenshots/                  # the running services (MLflow, Airflow, Jenkins, Kubernetes, app)
    ├── submission/                   # the screenshots document and the tool that captures them
    └── reflective_summary.md
```
Every part folder has its code, `results/` (real outputs) and a **`NOTES.md`**: what it does, the concepts in plain
words, results with numbers, problems hit (symptom → cause → fix → lesson), how to run it, and interview questions.

## 🔍 The parts and their key results

### The data → [`setup/`](setup), [`01_data_understanding/`](01_data_understanding)
- Clean data (0 missing, 0 duplicates, every key joins) with a written **data contract** that Airflow checks before
  every retraining.
- **The finding that shaped everything:** the flight price is a fixed lookup. The 271,888 rows are only **490
  (from, to, class, agency) combinations**, each with exactly one price; price does not depend on the date. A random
  split would give R² ≈ 1 and prove nothing, so models are tested on **combinations they have never seen**.
- The data is synthetic (every outbound flight is on a Thursday); this is stated wherever it matters.

### Flight price model (objectives 1, 7) → [`02_regression_mlflow/`](02_regression_mlflow)

![What the price model learned](docs/images/p4_c05_price_factors.png)

| Model (test: 98 unseen combinations, weighted by legs sold) | MAE | RMSE | R² | MAPE |
|---|---|---|---|---|
| mean price (baseline) | 292.0 | 342.3 | 0.00 | 36.7% |
| rate card: class price per km × distance (baseline) | 183.5 | 224.3 | 0.57 | 22.0% |
| **log-linear route model (champion)** | **35.6** | **44.0** | **0.984** | **3.9%** |

- **Price = route base price × class factor × agency factor**: first class ×1.77, premium ×1.39, agency ×1.00
  (agencies don't change prices; ANOVA p ≥ 0.88).
- Six candidates compared with group cross-validation and tracked in MLflow; the quality gate requires an RMSE at
  least 50% lower than the best baseline's and no more than 5% worse than the champion's.

### REST API and Docker (objectives 2, 3) → [`03_flask_api/`](03_flask_api), [`04_docker/`](04_docker)
- `POST /api/v1/flights/predict` → price, route facts, model version, request id; **9.7 ms median**, 100 flights in
  12.5 ms, 97 requests/s with 8 clients.
- Refuses what it can't price: Rio ↔ Salvador (no such route) or FlyingDrops + economy (not sold) → 422 with the reason.
- Image: pinned packages, non-root, health check, ready in 6 s, ~130 MB RAM; the smoke test proves the container gives
  **exactly** the same 490 prices as the PC.

### Kubernetes (objective 4) → [`05_kubernetes/`](05_kubernetes)

![Autoscaling under load](docs/images/p7_c01_autoscaling.png)

- 2 replicas behind a LoadBalancer Service, liveness + readiness probes, CPU-based autoscaler (2–5 pods).
- **Zero failed requests out of 8,128** while deleting a pod, rolling out a new version, rolling back and forward.
- Under load the autoscaler went 2 → 5 pods: **+57% throughput, −37% median latency**, back to 2 pods ~50 s after.

### Airflow retraining (objective 5) → [`06_airflow/`](06_airflow)
- DAG `flight_price_retraining`, weekly: check new data → validate → train → quality gate → register → export.
- Proven on three paths: **no new data** (8 tasks skipped, 11 s), **forced retrain** (promoted to champion **v3**),
  **weak model** (rate card registered as v4 "failed", champion stays v3).

### Jenkins CI/CD (objective 6) → [`07_jenkins/`](07_jenkins), [`Jenkinsfile`](Jenkinsfile)
- Stages: checkout → unit tests (in a clean container) → build image (tagged with the commit) → smoke test → deploy →
  verify; automatic `kubectl rollout undo` on failure. Jenkins itself is configured as code.
- **Commit → verified deployment in 73 s** with a warm cache. A commit that loosened the quality gate was **stopped by
  a unit test**; production kept serving the previous version.

### Gender classification (objective 8) → [`08_classification/`](08_classification)

![Why 'none' caps accuracy](docs/images/p10_c05_why_none_caps_accuracy.png)

- Company (p = 0.37) and age (p = 0.62) carry no signal; only the **first name** does. The model reads its letters
  (character n-grams + logistic regression), so it works on names it has never seen.
- Test: **accuracy 53.0%, macro F1 0.519** on three labels (guessing 33.6%); **female vs male alone 89%**. The
  undocumented "none" label shares its names with the others and caps the score.
- Responsible use: first name only, names never logged, a confidence flag, limits stated in every answer, aggregate
  use only.

### Hotel recommender and Streamlit app (objective 9) → [`09_recommendation_streamlit/`](09_recommendation_streamlit)

![Every recommender stays close to a random pick](docs/images/p11_c02_hit_at_k.png)

- 9 hotels, one per city; nobody books a hotel in their own city. Evaluated leave-last-out in time order.
- The traveller's own history reaches **hit@3 39.6%** on the last booking: better than popularity (+4.1 points, 95% CI
  +0.7 to +7.6) but **not proven better than a random pick** (37.5%; +2.1 points, CI −0.5 to +4.7).
- So the automatic gate failed, and the model is served, by a recorded human decision, as what it honestly is: a
  **"your favourites"** list (own stays, budget, never the home city, with a reason), not a next-trip prediction.
- The **Streamlit app** turns three suggestions into a trip plan: hotel stay + round-trip flights priced by the price
  model + total, all from the live API on Kubernetes.

## 🧗 Challenges and how they were solved

| Problem | Cause | Fix | Lesson |
|---|---|---|---|
| A near-perfect R² looked like success | Price is a fixed lookup of 490 combinations | Test on unseen combinations, compare with a rate-card baseline | Understand the data before trusting a metric |
| Windows blocked Python libraries at first load | Smart App Control checks unsigned files | A warm-up script, retries in the smoke test, a pure-Python SQLAlchemy | Diagnose the platform, don't switch it off |
| MLflow refused to load the saved model | skops loads only explicitly trusted types | A reviewed list of trusted types | Safe formats need an explicit trust decision |
| Docker image predictions could drift from the PC | Unpinned sub-dependencies (python-dateutil) | A full lock file + a parity test on all 490 prices | Pin everything; prove it with a test |
| Autoscaler showed "unknown" CPU | metrics-server rejected the kubelet certificate | `--kubelet-insecure-tls` (local cluster only, documented) | Read the component's own log |
| Airflow task crashed on manual runs | `logical_date` is missing in manual runs in Airflow 3 | `context.get(...)`, rerun only that task via the REST API | Test every trigger path |
| Jenkins deleted its own build cache | The legacy builder doesn't label cache; cleanup by label removed it | BuildKit (`buildx`) | Measure stage times to find waste |
| A bad commit could reach production | Gate rules can be edited like any code | A unit test on the gate rules; Jenkins stops before deploying | Test the safety rules themselves |
| The recommender's gate first "passed" | It compared only with popularity, which is weaker than random here | Compare with the stronger baseline (exact random 3/8); promotion by recorded human decision | Pick baselines that are hard to beat |
| Low memory (7.7 GB for Kubernetes, Airflow, Jenkins, MLflow) | Too many services at once | Memory limits per container; start only what each step needs | Plan resources like any other requirement |

The full list (63 problems, each with how it was found) is in the parts' `NOTES.md` files.

## ▶️ How to run it

Windows 11, Python 3.13, Docker Desktop (with Kubernetes for objective 4). From the repository folder:

```powershell
py -3.13 setup\00_create_env.py                                       # venv in %USERPROFILE%\venvs\voyage + Jupyter kernel
& "$HOME\venvs\voyage\Scripts\python.exe" -I setup\01_get_data.py          # download + fingerprint the data
& "$HOME\venvs\voyage\Scripts\python.exe" -I setup\01b_warm_up_binaries.py # first load of compiled libraries (Smart App Control)
& "$HOME\venvs\voyage\Scripts\python.exe" -I setup\02_verify_env.py        # smoke test of every tool
powershell -File setup\start_mlflow.ps1                              # MLflow tracking server on :5000
& "$HOME\venvs\voyage\Scripts\python.exe" -I 02_regression_mlflow\train_regression.py
& "$HOME\venvs\voyage\Scripts\python.exe" -m pytest -q              # 99 tests
```
Then each part's `NOTES.md` has its own "How to run it", e.g. the API image (`docker compose -f 04_docker/compose.yaml
up -d --build`), Kubernetes (`kubectl apply -k 05_kubernetes/metrics-server`, then the four manifests), Airflow (`06_airflow/compose.yml`), Jenkins
(`07_jenkins/compose.yml`) and the app (`09_recommendation_streamlit/compose.yml` → http://localhost:8501).

The notebooks also run in **Google Colab**: their first cell clones this repository and downloads the data.

## 💡 What I learned

- **The data decides the method.** One fact (fixed prices per combination) changed the split, the metrics and the
  baselines. Finding it first was worth more than any model tuning.
- **Honest baselines matter more than clever models.** The rate card made the price model's value visible; the exact
  random baseline revealed that next-trip prediction isn't possible here.
- **MLOps is mostly about trust:** pinned environments, parity tests, quality gates, smoke tests, rollbacks and
  recorded decisions are what let a model change without fear.
- **Automation needs its own tests.** The gate rules, the DAG, the manifests and the Jenkinsfile are all tested.
- **Say what a model can't do.** The gender model and the recommender state their limits in every answer.

## 📦 Data

`travel_capstone.zip` (users, flights, hotels), provided by **AlmaBetter** for this capstone. The data is synthetic;
prices have no stated currency and are reported as "price units". It is downloaded by `setup/01_get_data.py` and not
redistributed in this repository.

---

*Suman Sadhukhan · Masters in Data Science, AlmaBetter · Built with the help of Claude (Anthropic) as a coding assistant;
every result was run and checked on my machine.*
