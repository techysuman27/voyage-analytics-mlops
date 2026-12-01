# Reflective Summary: Voyage Analytics, Integrating MLOps in Travel

**Submitted by:** Suman Sadhukhan · **Repository:** https://github.com/techysuman27/voyage-analytics-mlops
**Project:** a flight price model, a gender-label classifier and a hotel recommender, taken from raw data to a
monitored, automatically deployed production system
**Stack:** Python 3.13 · scikit-learn · MLflow · Flask · Docker · Kubernetes · Apache Airflow · Jenkins · Streamlit
**Environment:** Windows 11 laptop (4 cores, 7.7 GB RAM) with Docker Desktop and its built-in Kubernetes; the three
submission notebooks also run in Google Colab

---

## 1. What I built

Eleven parts, in the order a developer would build them:

1. **Setup and data:** a reproducible environment, a data download with checksums, a smoke test of every tool, and a
   data report. The report found that the flight price is a fixed lookup: 271,888 rows are 490 combinations of route,
   class and agency, each with one price.
2. **Data understanding:** how users, flights and hotels connect, and a written data contract in a shared package that
   training, the API, Airflow and the tests all use.
3. **Flight price model:** six candidate models and two baselines compared on combinations never seen in training,
   every run tracked in MLflow, the winner registered behind a quality gate. A log-linear route model reached a 3.9%
   error, against 22% for a rate card.
4. **REST API:** a Flask service that validates requests against the route catalogue, refuses impossible ones with a
   reason, answers in about 10 ms, and reports liveness and readiness separately.
5. **Docker:** a pinned, non-root image with a health check, proven to give exactly the same 490 prices as my PC.
6. **Kubernetes:** two replicas, probes, rolling updates and a CPU autoscaler. Zero failed requests out of 8,128
   during a pod kill, a rollout and a rollback; 2 → 5 pods under load.
7. **Airflow:** a weekly retraining DAG that skips work when the data hasn't changed, validates the data, retrains,
   and promotes a new model only if it passes the gate. All three paths were demonstrated.
8. **Jenkins:** a pipeline defined in the repository that tests, builds, smoke-tests, deploys and verifies every
   commit, and rolls back on failure. Commit to verified deployment takes 73 seconds with a warm cache.
9. **Gender classification:** a model that reads the letters of the first name, the only signal in the data (53% on
   three labels, 89% female vs male), deployed with a confidence flag and stated limits.
10. **Hotel recommender and Streamlit app:** a recommender evaluated against an exact random baseline, deployed
    honestly as "your favourites", and an app that plans a trip (hotels, flights, total) from the live API.
11. **Submission notebooks:** three notebooks in AlmaBetter's template, generated from the same code and executed top
    to bottom.

## 2. Challenges faced and how I solved them

- **A metric that looked perfect but meant nothing.** On a random split any flexible model scores R² ≈ 1, because the
  same 490 prices appear in training and test. I found this in the first data check, before modelling, and changed
  the whole evaluation: group splits by combination, weighted by legs sold, and a rate-card baseline a travel agent
  could apply by hand. The model's value is then visible: 3.9% error instead of 22%.
- **Windows security blocking libraries.** Smart App Control blocked compiled Python files the first time they loaded,
  so imports failed at random. Instead of switching protection off, I wrote a warm-up script that loads every file
  once, added retries to the smoke test, and installed SQLAlchemy without its compiled extension.
- **Making "the same model" really the same everywhere.** MLflow's safe model format refused unknown types until I
  listed the trusted ones explicitly. The Docker image's packages drifted from my PC until I pinned the full dependency
  tree. In both cases a parity test (all 490 predictions identical) proved the fix.
- **Kubernetes on one small machine.** The autoscaler couldn't read CPU until metrics-server was told to accept the
  local kubelet's certificate. Memory was the constant limit (Kubernetes alone uses about 2 GB), so every container
  got a memory limit and services were started only when a step needed them.
- **Automation that fails differently from manual runs.** An Airflow task crashed only on manual runs (no
  `logical_date`), and Jenkins deleted its own build cache through a cleanup rule. Both were found by reading the
  task logs and stage timings, not by guessing.
- **Safety rules that could be weakened by a commit.** I wrote a unit test for the quality gate, then proved it works:
  a commit that loosened the gate was stopped by Jenkins at the test stage and production kept the previous model.
- **Results that did not support the original goal.** No model could predict a traveller's next hotel better than a
  random pick, and the undocumented "none" gender label capped the classifier at about 53%. My first recommender gate
  even "passed", because it compared only with popularity, which is weaker than random in this data. I corrected the
  gate, withdrew the version it had promoted, and deployed the recommender only as a favourites list, by a recorded
  human decision, with the limitation stated in the API, the model card and the app.

## 3. Learning outcomes

- **Understand the data before trusting a number.** One fact about how prices are built decided the split, the
  baselines, the metrics and the API's input checks.
- **MLOps turns a model into a system you can change safely.** Tracking, a registry with aliases, quality gates,
  pinned images, health checks, smoke tests, rolling updates and automatic rollback each remove one way a change can
  silently break production.
- **Every component has a "why".** Docker gives the same environment everywhere; Kubernetes keeps copies running and
  replaces failed ones; Airflow runs work on a schedule with dependencies and branches; Jenkins makes every commit go
  through the same checks; MLflow remembers what was trained, how, and which version is in service.
- **Test the automation itself:** the DAG structure, the Kubernetes manifests, the Jenkinsfile stages and the gate
  rules all have tests (99 in total).
- **Responsible ML is part of the engineering.** Data minimisation, no logging of personal data, confidence flags and
  stated limits were designed in, not added afterwards.
- **Report what the evidence supports.** Where the data couldn't support a claim, I changed the claim, not the numbers.

## 4. How the system could be extended for production

- **Cloud cluster and registry:** push images to a container registry and run on a managed Kubernetes cluster with
  several nodes, so extra pods add real capacity; manage secrets with a secrets manager instead of local files.
- **Monitoring and drift:** collect the API's JSON logs and metrics in a monitoring stack (e.g. Prometheus and
  Grafana), alert on latency and error rates, and compare incoming request distributions with the training data.
- **Feedback loops:** record actual prices and which hotel suggestions travellers click or book, so the models can be
  evaluated online and the recommender can be A/B tested.
- **Richer data:** real fares with dates and seasons, trip purpose, group size and explicit ratings would make price
  forecasting and personal recommendations genuinely possible.
- **Retrain the other models in Airflow** with the same gate pattern, and add a staging environment so Jenkins deploys
  to staging first and promotes to production after checks.
