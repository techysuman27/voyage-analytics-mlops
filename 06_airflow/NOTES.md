# Phase 8: Automated workflows with Apache Airflow

> **One-line summary for the video:** "Airflow runs the regression pipeline every Sunday at 2 am: it checks
> whether the flight data changed, validates it against the data contract, retrains and evaluates the
> candidates, and a quality gate decides whether the new model replaces the champion in the MLflow registry.
> I proved all three paths: no new data, everything skipped in 11 seconds; a forced retrain, promoted to
> champion v3; and a deliberately weak model, rejected, while v3 kept serving."

---

## 1. Where this sits in the pipeline

```
           every Sunday 02:00 UTC
                   │
 data/raw ──▶ [8 Airflow DAG: new data? → validate → train → gate → promote | keep]
                   │                 │                              │
                   │        MLflow server (runs, registry)          ▼
                   │                                      models/flight_price/ (champion)
                   │                                                │
                   └──────────────────────────────────▶ 9 Jenkins builds the image from it → 7 Kubernetes
```
Phase 4 trained the model by hand. In production nobody runs a script by hand every week. Airflow does it on a
schedule, step by step, with retries, logs and a decision rule. Brief objective covered: **5 (automated
workflows with Airflow DAGs)**, and it uses objective 7 (MLflow) at every step.

## 2. Files

| File | What it does |
|---|---|
| `06_airflow/dags/flight_price_retraining.py` | **The DAG**: 10 tasks, weekly schedule, params `force` / `only` |
| `src/voyage/pipeline.py` | The steps as plain functions: `check_new_data`, `validate_data`, `train_and_log`, `quality_gate`, `register`, `export_champion`. Used by the DAG **and** by `02_regression_mlflow/train_regression.py` |
| `06_airflow/Dockerfile` | Official Airflow 3.3.2 image + our own venv (training versions) with the `voyage` package |
| `06_airflow/compose.yml` | One `airflow standalone` container, UI on `localhost:8081`, mounts for DAGs, data, models, results |
| `06_airflow/run_dag.ps1` | Trigger a run (`-Force`, `-Only rate_card`), wait, print every task's state |
| `06_airflow/results/` | `scenario1_no_new_data.txt`, `scenario2_forced_retrain.txt`, `scenario3_gate_rejects.txt`, and one JSON report per pipeline run |
| `tests/test_pipeline.py` | End-to-end: good model → champion + export; same data → "unchanged"; weak model → rejected; broken data → stops |
| `tests/test_airflow_dag.py` | DAG file rules: light top-level imports, schedule, catch-up off, one run at a time, all tasks present |

## 3. Concepts, explained simply

### Airflow and DAGs
- **Airflow** is a scheduler for workflows: it runs steps in the right order, at the right time, retries failures,
  keeps logs, and shows everything in a web UI.
- A **DAG** (directed acyclic graph) is the workflow: boxes (**tasks**) and arrows (order). "Acyclic" = no loops:
  a task can't depend on itself.
- **Analogy:** a factory's production line with a foreman. Each station does one job, the next station only starts
  when the previous one finished, and the foreman's logbook records every shift.

### Our DAG, task by task
| Task | Kind | What it does |
|---|---|---|
| `check_new_data` | runs our code | fingerprints `flights.csv`, compares with the data the champion was trained on |
| `should_train` | **short-circuit** | data changed or `force`? If not, every later task is **skipped** |
| `validate_data` | runs our code | the data contract (Phase 3); a broken file **fails** the run here |
| `read_options` | Airflow task | reads the run's params (`only`) |
| `train_and_evaluate` | runs our code | cross-validate candidates, choose, test, refit, **log to MLflow** |
| `quality_gate` | runs our code | ≥ 50% better than the best baseline, ≤ 5% worse than the champion |
| `choose_path` | **branch** | picks `promote` or `keep_champion`; the other is skipped |
| `promote` | runs our code | register a new version, move the `champion` alias, export to `models/flight_price/` |
| `keep_champion` | runs our code | register the version tagged "failed"; the champion is untouched |
| `write_report` | Airflow task | one JSON report per run in `06_airflow/results/` |

### Schedule, catch-up, one run at a time, retries
- `schedule="0 2 * * 0"` is a **cron** expression: minute 0, hour 2, any day of the month, any month, **Sunday**.
- `catchup=False`: Airflow doesn't replay every Sunday since the start date, only the most recent one (that's why
  a scheduled run for 29 Nov started by itself when the DAG first loaded).
- `max_active_runs=1`: never two retrainings at once. `retries=1` after 2 min; each task times out after 20 min.

### "Airflow orchestrates, our code computes" (`@task.external_python`)
- Airflow has its own Python packages; our training needs exactly pandas 3.1.1, scikit-learn 1.9.1 etc. Installing
  ours into Airflow's environment risks breaking Airflow. So the image has a **second Python environment**
  (`/home/airflow/voyage-venv`, 480 MB) and the heavy tasks run there.
- Tasks pass only **small facts** (a run id, metrics). The **model travels through MLflow**: logged by
  `train_and_evaluate`, registered from its run by `promote`, loaded back from the registry by the export.

### Why `airflow standalone` (one container)
- The production layout (Postgres database, Redis, Celery workers, 6+ containers) needs about 4 GB; Docker has
  3.7 GB on this PC. `standalone` runs the scheduler, DAG processor, triggerer and web server together with a
  SQLite database. Trade-off: one task at a time, no high availability. Fine for a weekly job on a laptop.

### Quality gate = protecting production
- Retraining is automatic, **promotion is not unconditional**: a new model must earn the `champion` alias. A bad
  week of data or a bug can't silently replace a good model.

## 4. Results

### Airflow itself
| Measure | Value |
|---|---|
| Image | `voyage-airflow:3.3.2`, 801 MB; build checked "No broken requirements" and printed the exact training versions (scikit-learn 1.9.1, pandas 3.1.1, mlflow 3.18.0) |
| Start-up | all 4 components healthy after **56 s** |
| Memory | 1.15 GB idle, 1.6 GB after runs (limit 2 GB) |
| DAG | loaded with **no import errors**; 10 tasks; next scheduled run Sun 6 Dec 2026 02:00 UTC |
| MLflow from inside a container | reachable at `host.docker.internal:5000`, registry visible |

### The three scenarios
| Scenario | How triggered | What happened | Time |
|---|---|---|---|
| **1. No new data** | the schedule (29 Nov), and by hand | `check_new_data`: unchanged → `should_train`: no → **8 tasks skipped**; nothing retrained | **11 s** |
| **2. Forced retrain** | `-Force` | contract OK (1,340 / 271,888 / 40,552; 490 combinations) → log_linear_route, **test RMSE 43.98, MAPE 3.87%** (identical to Windows) → gate passed → **champion v3**, exported | train 1 min 48 s, whole run ~2.5 min |
| **3. Weak model** | `-Force -Only rate_card` | rate card RMSE 224.32 → gate **FAIL** on both rules (needs ≤ 112.16 vs baseline, ≤ 46.18 vs champion) → `promote` skipped, `keep_champion` ran → **v4 registered as "failed", champion stays v3** | ~70 s |

Registry afterwards: v1, v2 (Phase 4 script, passed), **v3 (Airflow, passed, champion)**, v4 (Airflow, rate card,
failed). `models/flight_price/model_card.json` now names **version 3** and the Airflow run that trained it. The
Docker image from Phase 6/7 still contains v2: rebuilding and redeploying it is Jenkins' job (Phase 9).

### Tests
**60 passed** (5 new: the pipeline end to end, the broken-data stop, 3 DAG-file rules).

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | Not enough memory for Airflow | Kubernetes held 2.07 of Docker's 3.7 GB | `kubectl top node`, `docker info` | Kubernetes switched off for this phase (with your OK); Airflow as one `standalone` container capped at 2 GB | Size the setup to the machine and say so |
| 2 | Pipeline test failed: "DLL load failed … `_util_cy` … blocked" | Smart App Control kept blocking one SQLAlchemy speed-up file, 5 times in a row (unlike Phase 2's one-offs) | CodeIntegrity log: same file at 01:40:53, 01:41:43, 01:42:03, 01:42:24, 01:42:42 | Reinstalled the **same** SQLAlchemy 2.1.9 without its optional compiled parts (`DISABLE_SQLALCHEMY_CEXT=1`); added to `setup/00_create_env.py` | When a retry doesn't help, remove the need for the blocked file |
| 3 | Pipeline test failed: "untrusted types: `voyage.regression.RateCardRegressor`" | The weak-model scenario logs our own baseline class, which skops doesn't know | The new end-to-end test | Added that one reviewed class to the trusted list | Test the failure path, not only the happy path |
| 4 | `write_report` failed: `KeyError: 'logical_date'` | Airflow 3: manually triggered runs have no logical date | Task log (structured JSON error) | `context.get("logical_date")`; re-ran **only that task** via the REST API (no extra retraining) | Rerun the failed step, not the whole pipeline |
| 5 | My trigger script never saw its run finish | Windows PowerShell 5.1: (a) strips quotes inside the `--conf` JSON; (b) `ConvertFrom-Json` returns a list as one object, so the filter matched all runs | The first run was never created; then "success success success success" printed | Escape quotes; unroll the list with `ForEach-Object { $_ }` | When a tool is the problem, prove it with a minimal case |
| 6 | A run started by itself when the DAG loaded | `catchup=False` still runs the latest missed interval | `list-runs` showed `scheduled__2026-11-29…` | Expected behaviour; it became scenario 1's scheduled evidence | Know your scheduler's defaults |
| 7 | REST API: "Not authenticated" | Airflow 3 needs a token even in "everyone is admin" mode | Inspected `/auth/token`: POST wants a username, GET returns an anonymous-admin token | GET the token, send it as `Bearer` | Read the endpoint's own error |

## 6. How to run it

Start MLflow first (separate window), then Airflow:

```powershell
powershell -ExecutionPolicy Bypass -File setup\start_mlflow.ps1
```
```powershell
docker compose -f 06_airflow/compose.yml up -d --build
```
Open http://localhost:8081 → Dags → `flight_price_retraining` (graph view). Trigger runs:

```powershell
powershell -ExecutionPolicy Bypass -File 06_airflow\run_dag.ps1
```
```powershell
powershell -ExecutionPolicy Bypass -File 06_airflow\run_dag.ps1 -Force
```
```powershell
powershell -ExecutionPolicy Bypass -File 06_airflow\run_dag.ps1 -Force -Only rate_card
```
Stop: `docker compose -f 06_airflow/compose.yml down` (run history is kept in a Docker volume).

## 7. What to show in the video (section 5, *MLOps Pipeline & Deployment*)
1. The graph view of the DAG (10 boxes): walk left to right in one breath each.
2. The runs list: one green run with 8 pink "skipped" tasks ("no new data, nothing to do") and the forced run with
   `promote` green.
3. The weak-model run: `keep_champion` green, `promote` skipped; then the MLflow registry: v4 "failed", champion v3.
4. One sentence: "retraining is automatic, but promotion has to be earned through the quality gate."

## 8. Check yourself (likely interview questions)
1. **How would you handle model retraining in production?** A scheduled pipeline (here weekly Airflow) that checks
   for new data, validates it, retrains, evaluates against baselines and the current champion, and promotes only
   through a quality gate; every step logged in MLflow; deployment of the new champion handled by CI/CD.
2. **What is a DAG?** The workflow as tasks and arrows, with no loops. Airflow runs each task when its upstream
   tasks finished, retries failures and records everything.
3. **Why skip training when the data hasn't changed?** Same data and same code give the same model (proved: identical
   RMSE). Skipping saves compute and avoids filling the registry with copies; `force` exists for code changes.
4. **What do the short-circuit and the branch do?** Short-circuit: stop the run early (skip everything after) when
   there's nothing to do. Branch: choose one of two paths (promote or keep) based on the gate.
5. **Why does heavy work run in a separate venv?** Airflow pins its own package versions; our model needs others.
   Separate environments mean neither can break the other.
6. **How do tasks share the model?** They don't pass it directly. Training logs it to MLflow; later tasks refer to it
   by run id and load it from the registry. Tasks exchange only small facts.
7. **What happens if the data is broken?** `validate_data` raises, the task fails, nothing downstream runs, the
   champion keeps serving. Tested with an invalid flight class.
8. **What does `catchup=False` mean?** Don't replay every missed schedule since the start date, only the latest.
9. **What would change on a real server?** Postgres instead of SQLite, separate scheduler/worker/web containers (or
   Kubernetes), proper login, alerts on failure (email/Slack), and the DAG triggering the CI/CD deployment.
