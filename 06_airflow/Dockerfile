# syntax=docker/dockerfile:1
# ─────────────────────────────────────────────────────────────────────────────
# Airflow image for the Voyage retraining pipeline (Phase 8)
#
# Built and started by 06_airflow/compose.yml. Build context = the repo root.
#
# Idea: AIRFLOW ORCHESTRATES, OUR CODE COMPUTES.
#   * Airflow itself (scheduler, web UI) uses the official image's own Python packages.
#   * Our training code runs in a SEPARATE virtual environment inside the image
#     (/home/airflow/voyage-venv), with the exact package versions of the training environment.
#   Airflow's packages and ours never clash (Airflow pins its own versions of pandas & co.),
#   and each DAG task runs in our venv via @task.external_python.
# ─────────────────────────────────────────────────────────────────────────────
FROM apache/airflow:3.3.2-python3.13

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /home/airflow

# 1. Our venv. The constraints file is the training environment's lock: every package pip installs
#    gets exactly the version used for training (Windows-only entries are simply ignored).
#    mlflow-skinny = the MLflow client without the server parts.
COPY --chown=airflow:root setup/requirements-lock.txt /tmp/training-lock.txt
RUN python -m venv /home/airflow/voyage-venv \
 && /home/airflow/voyage-venv/bin/python -m pip install -c /tmp/training-lock.txt \
        numpy pandas scipy scikit-learn joblib skops mlflow-skinny \
 && /home/airflow/voyage-venv/bin/python -m pip check

# 2. Our shared package (data, features, regression, pipeline) into that venv
COPY --chown=airflow:root pyproject.toml /home/airflow/voyage/
COPY --chown=airflow:root src /home/airflow/voyage/src
RUN /home/airflow/voyage-venv/bin/python -m pip install --no-deps /home/airflow/voyage

# 3. Prove the venv works at build time (fails the build otherwise)
RUN /home/airflow/voyage-venv/bin/python -c "import sklearn, pandas, mlflow, skops, voyage.pipeline; \
print('voyage venv OK: scikit-learn', sklearn.__version__, '| pandas', pandas.__version__, '| mlflow', mlflow.__version__)"
