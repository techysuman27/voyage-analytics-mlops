"""
### Flight-price retraining pipeline (Voyage Analytics, Phase 8)

Every **Sunday at 02:00 UTC** this DAG checks whether the flight data changed. If it did (or a run is
triggered with `force = true`), it validates the data, retrains and evaluates the candidate models,
applies the quality gate, and either promotes the new model to **champion** (and exports it for the
API image) or registers it as rejected, leaving the model in service untouched.

```
check_new_data → should_train ─(no new data: everything below is skipped)
                      ↓
                 validate_data → train_and_evaluate → quality_gate → choose_path ─┬→ promote ──────┐
                                                                                  └→ keep_champion ─┴→ write_report
```

* Heavy work runs in the project's own Python environment (`@task.external_python`), the same
  code as the manual script: `src/voyage/pipeline.py`.
* Tasks pass only small facts (an MLflow run id, metrics). The model itself travels through
  MLflow: logged by `train_and_evaluate`, registered by `promote` / `keep_champion`.
* Params: `force` (train even if the data is unchanged); `only` (restrict the candidates, e.g.
  `["rate_card"]` to watch the quality gate reject a weak model).
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import Param, dag, task

VOYAGE_PY = "/home/airflow/voyage-venv/bin/python"   # our venv inside the image (see 06_airflow/Dockerfile)


@dag(
    dag_id="flight_price_retraining",
    description="Weekly: new data? → validate → train → quality gate → promote or keep champion",
    schedule="0 2 * * 0",                      # cron: minute 0, hour 2, every day-of-month, every month, Sunday
    start_date=datetime(2026, 11, 1),
    catchup=False,                             # don't "catch up" on Sundays that passed before the DAG existed
    max_active_runs=1,                         # never two retrainings at once
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2),
                  "execution_timeout": timedelta(minutes=20)},
    params={
        "force": Param(False, type="boolean", description="Train even if the data has not changed"),
        "only": Param(None, type=["null", "array"],
                      description='Only these candidates, e.g. ["rate_card"] (null = all 8)'),
    },
    tags=["voyage", "mlops", "regression"],
    doc_md=__doc__,
)
def flight_price_retraining():

    @task.external_python(python=VOYAGE_PY)
    def check_new_data() -> dict:
        """Fingerprint flights.csv and compare it with the data the champion was trained on."""
        import os
        from voyage import pipeline
        info = pipeline.check_new_data(os.environ["VOYAGE_RAW_DIR"], os.environ["MLFLOW_TRACKING_URI"])
        print(f"data {info['data_sha256'][:12]}… | champion v{info['champion_version']} trained on "
              f"{(info['champion_data_sha256'] or 'nothing')[:12]}… | changed: {info['changed']}")
        return info

    @task.short_circuit
    def should_train(info: dict, **context) -> bool:
        """Continue only if the data changed or the run was triggered with force = true.
        Returning False marks every later task as skipped (nothing to do this week)."""
        force = bool(context["params"]["force"])
        print(f"data changed: {info['changed']} | force: {force}")
        return info["changed"] or force

    @task.external_python(python=VOYAGE_PY)
    def validate_data() -> dict:
        """The data contract: columns, types, allowed values, keys. Raises (task fails) if broken."""
        import os
        from voyage import pipeline
        facts = pipeline.validate_data(os.environ["VOYAGE_RAW_DIR"])
        print(f"data contract OK: {facts}")
        return facts

    @task
    def read_options(**context) -> dict:
        return {"only": context["params"]["only"], "run_id": context["run_id"]}

    @task.external_python(python=VOYAGE_PY)
    def train_and_evaluate(facts: dict, options: dict) -> dict:
        """Cross-validate the candidates, choose, test, refit, log everything to MLflow."""
        import os
        from voyage import pipeline
        summary, _ = pipeline.train_and_log(
            os.environ["VOYAGE_RAW_DIR"], os.environ["MLFLOW_TRACKING_URI"],
            run_name=f"airflow-{options['run_id'][:40]}", only=options["only"],
            tags={"trigger": "airflow", "airflow_run_id": options["run_id"]})
        return {k: summary[k] for k in ["run_id", "chosen_model", "test_metrics", "best_baseline",
                                        "best_baseline_test_rmse", "data_sha256"]}

    @task.external_python(python=VOYAGE_PY)
    def quality_gate(result: dict) -> dict:
        """≥ 50% better than the best baseline, ≤ 5% worse than the current champion."""
        import os
        from voyage import pipeline
        gate = pipeline.quality_gate(os.environ["MLFLOW_TRACKING_URI"], result["test_metrics"]["rmse"],
                                     result["best_baseline_test_rmse"])
        for r in gate["reasons"]:
            print("gate:", r)
        return gate

    @task.branch
    def choose_path(gate: dict) -> str:
        return "promote" if gate["passed"] else "keep_champion"

    @task.external_python(python=VOYAGE_PY)
    def promote(result: dict, gate: dict) -> dict:
        """Register the new version, give it the 'champion' alias, export it for the API image."""
        import os
        from voyage import pipeline
        uri = os.environ["MLFLOW_TRACKING_URI"]
        version = pipeline.register(uri, result["run_id"], True, result["chosen_model"], gate["reasons"])
        export = pipeline.export_champion(uri, os.environ["VOYAGE_RAW_DIR"], os.environ["VOYAGE_MODEL_DIR"])
        print(f"champion is now v{version}; exported to models/flight_price (identical: {export['identical_to_registry']})")
        return {"decision": "promoted", "version": version, "export": export}

    @task.external_python(python=VOYAGE_PY)
    def keep_champion(result: dict, gate: dict) -> dict:
        """Register the new version for the record, tagged as failed. The champion is unchanged."""
        import os
        from voyage import pipeline
        uri = os.environ["MLFLOW_TRACKING_URI"]
        version = pipeline.register(uri, result["run_id"], False, result["chosen_model"], gate["reasons"])
        print(f"v{version} rejected by the quality gate; champion stays v{gate['champion_version']}")
        return {"decision": "rejected", "version": version, "champion_version": gate["champion_version"]}

    @task(trigger_rule="none_failed_min_one_success")
    def write_report(info: dict, facts: dict, result: dict, gate: dict, **context):
        """One JSON file per run in 06_airflow/results/, readable without opening Airflow.
        Exactly one of promote / keep_champion ran (the other was skipped), so fetch whichever exists."""
        import json
        import os
        from pathlib import Path
        ti = context["ti"]
        outcome = ti.xcom_pull(task_ids="promote") or ti.xcom_pull(task_ids="keep_champion")
        # Airflow 3: manually triggered runs have no logical date, so the key may be absent
        report = {"airflow_run_id": context["run_id"], "logical_date": str(context.get("logical_date")),
                  "params": dict(context["params"]), "data": info, "data_contract": facts, "training": result,
                  "quality_gate": gate, "outcome": outcome}
        out = Path(os.environ["VOYAGE_RESULTS_DIR"])
        out.mkdir(parents=True, exist_ok=True)
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in context["run_id"]) + ".json"
        (out / name).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps(report["outcome"], default=str))

    info = check_new_data()
    go = should_train(info)
    facts = validate_data()
    options = read_options()
    go >> [facts, options]
    result = train_and_evaluate(facts, options)
    gate = quality_gate(result)
    path = choose_path(gate)
    promoted = promote(result, gate)
    kept = keep_champion(result, gate)
    path >> [promoted, kept]
    [promoted, kept] >> write_report(info, facts, result, gate)


flight_price_retraining()
