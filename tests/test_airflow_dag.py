"""
Guards for the Airflow DAG file (Phase 8), without needing Airflow installed: the file is read as
Python source (ast). The real import check runs inside the Airflow container
(`airflow dags list-import-errors`).

    <venv python> -m pytest -q
"""
import ast
from pathlib import Path

DAG_FILE = Path(__file__).resolve().parent.parent / "06_airflow" / "dags" / "flight_price_retraining.py"
TREE = ast.parse(DAG_FILE.read_text(encoding="utf-8"))
HEAVY = {"pandas", "numpy", "sklearn", "mlflow", "skops", "voyage"}


def test_dag_file_top_level_imports_are_light():
    """Airflow re-reads DAG files every few seconds: heavy imports belong INSIDE the tasks."""
    top = [n for n in TREE.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {(n.module or "").split(".")[0] for n in top if isinstance(n, ast.ImportFrom)} | \
            {a.name.split(".")[0] for n in top if isinstance(n, ast.Import) for a in n.names}
    assert not names & HEAVY, f"heavy top-level imports: {names & HEAVY}"


def test_schedule_catchup_and_single_active_run():
    call = next(d for f in TREE.body if isinstance(f, ast.FunctionDef) for d in f.decorator_list
                if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "dag")
    kw = {k.arg: k.value for k in call.keywords}
    assert ast.literal_eval(kw["schedule"]) == "0 2 * * 0"         # Sundays 02:00 UTC
    assert ast.literal_eval(kw["catchup"]) is False
    assert ast.literal_eval(kw["max_active_runs"]) == 1


def test_all_pipeline_steps_are_tasks():
    tasks = {f.name for f in ast.walk(TREE) if isinstance(f, ast.FunctionDef) and f.decorator_list
             and any("task" in ast.unparse(d) for d in f.decorator_list)}
    assert {"check_new_data", "should_train", "validate_data", "train_and_evaluate", "quality_gate",
            "choose_path", "promote", "keep_champion", "write_report"} <= tasks
