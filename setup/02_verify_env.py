"""
Phase 2, step 3: smoke test. Proves every tool the project needs is installed AND works.

    <venv python> -I setup/02_verify_env.py

Part 1 imports each package in its OWN fresh Python process, pyarrow first.
(Mod 3 lesson: when Windows Smart App Control blocked a pyarrow file, pandas failed too,
and every package that uses pandas then reported a misleading error. Separate processes
keep one failure from hiding the others. MLflow and Streamlit both need pyarrow, so this
check decides whether they can run on Windows or must run in Docker.)

Part 2: importing only proves a package is installed, so each tool also runs a tiny real
job: train a model, log it to MLflow and load it back, answer an API request, render a
Streamlit page, run a notebook, run a Docker container.
If every line shows ✅, later phases can't fail because of the environment.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "raw"
KERNEL = "voyage-mod1"
results = []  # (ok, label, detail)


def check(label):
    """Decorator: run a test function, record ✅ with its detail or ⚠️ with the error.

    If the failure is a Smart App Control block, wait and try once more, and say so.
    (Phase 2 finding: Windows checks a file's reputation online; while the network was
    reconnecting, files that had loaded fine minutes earlier were blocked again.)
    """
    def wrap(fn):
        t0 = time.perf_counter()
        note = ""
        for attempt in (1, 2):
            try:
                detail = fn()
                results.append((True, label, f"{detail}  ({time.perf_counter() - t0:.1f}s){note}"))
                break
            except Exception as e:  # noqa: BLE001 - we want to report any failure
                if attempt == 1 and "Application Control" in str(e):
                    note = "  ← blocked by Smart App Control once, passed on retry"
                    time.sleep(10)
                    continue
                results.append((False, label, f"{type(e).__name__}: {str(e)[:160]}"))
                break
        return fn
    return wrap


# ---------------------------------------------------------------- 1. imports, one process each
print(f"Python {sys.version.split()[0]}  ({sys.executable})\n")
PACKAGES = ["pyarrow", "numpy", "pandas", "scipy", "sklearn", "joblib", "mlflow", "flask",
            "requests", "pytest", "streamlit", "matplotlib", "seaborn", "gdown",
            "nbformat", "nbconvert", "nbclient", "ipykernel", "zmq"]
blocked_by_windows = False
for name in PACKAGES:
    code = f"import {name}; print(getattr({name}, '__version__', '?'))"
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    note = ""
    if r.returncode != 0 and "Application Control" in r.stderr:
        # Phase 2 finding: Smart App Control checks a NEW file's reputation online the first
        # time it loads. That first check sometimes blocks; the same file loads seconds later.
        # Retry once and say so, instead of hiding it or failing on a one-off.
        time.sleep(10)
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        note = "  ← blocked by Smart App Control on first load, allowed on retry"
    secs = time.perf_counter() - t0
    if r.returncode == 0:
        print(f"  {name:<11} {r.stdout.strip():<12} ({secs:.1f}s){note}")
    else:
        last = [ln for ln in r.stderr.splitlines() if ln.strip()][-1]
        print(f"  {name:<11} FAILED: {last[:120]}")
        results.append((False, f"import {name}", last[:120]))
        blocked_by_windows |= "Application Control" in r.stderr
if blocked_by_windows:
    print("\n  ⚠️  Windows Smart App Control blocked a file. See which one in Event Viewer →\n"
          "     Applications and Services Logs → Microsoft → Windows → CodeIntegrity → Operational.\n"
          "     Stopping before the functional tests.")
    sys.exit(1)
print()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

rng = np.random.default_rng(42)
# A fake flights table with the same column types as the real one
N = 3000
fake = pd.DataFrame({
    "from": rng.choice(["A", "B", "C"], N),
    "to": rng.choice(["D", "E"], N),
    "flightType": rng.choice(["economic", "premium", "firstClass"], N),
    "distance": rng.uniform(200, 900, N),
})
fake["price"] = (0.5 * fake["distance"] * fake["flightType"].map({"economic": 1, "premium": 1.6,
                                                                  "firstClass": 2.2})
                 + rng.normal(0, 10, N))
FEATURES = ["from", "to", "flightType", "distance"]


def make_model():
    """A small scikit-learn pipeline: one-hot encode the text columns, then a random forest."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"),
                              ["from", "to", "flightType"])], remainder="passthrough")
    return Pipeline([("pre", pre), ("rf", RandomForestRegressor(n_estimators=50, random_state=0))])


# ---------------------------------------------------------------- 2. functional tests
@check("scikit-learn: train a price model (pipeline)")
def _():
    m = make_model().fit(fake[FEATURES][:2500], fake["price"][:2500])
    pred = m.predict(fake[FEATURES][2500:])
    rmse = float(np.sqrt(np.mean((pred - fake["price"][2500:]) ** 2)))
    globals()["_model"] = m
    return f"test RMSE = {rmse:.1f} on fake prices (noise std was 10)"


@check("joblib: save + reload the model")
def _():
    import joblib
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.joblib"
        joblib.dump(_model, p)
        same = np.allclose(joblib.load(p).predict(fake[FEATURES][:5]), _model.predict(fake[FEATURES][:5]))
    assert same, "reloaded model predicts differently"
    return "reloaded model gives identical predictions"


@check("mlflow: log a run + model, load it back")
def _():
    import logging
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    import mlflow
    d = tempfile.mkdtemp()
    try:
        mlflow.set_tracking_uri(f"sqlite:///{Path(d, 'mlflow.db').as_posix()}")
        exp = mlflow.create_experiment("smoke", artifact_location=Path(d, "artifacts").as_uri())
        with mlflow.start_run(experiment_id=exp) as run:
            mlflow.log_param("n_estimators", 50)
            mlflow.log_metric("rmse", 12.3)
            # MLflow 3 saves scikit-learn models with "skops" (safer than pickle) and refuses
            # types it can't check. Tree models need one: we built this model ourselves, so we
            # trust exactly that type and nothing else (Phase 2 finding, see setup/NOTES.md).
            mlflow.sklearn.log_model(_model, name="model",
                                     skops_trusted_types=["sklearn.tree._tree.Tree"])
        loaded = mlflow.pyfunc.load_model(f"runs:/{run.info.run_id}/model")
        same = np.allclose(loaded.predict(fake[FEATURES][:5]), _model.predict(fake[FEATURES][:5]))
        got = mlflow.get_run(run.info.run_id).data
        assert same and got.metrics["rmse"] == 12.3
    finally:
        mlflow.set_tracking_uri("")
        shutil.rmtree(d, ignore_errors=True)
    return f"run {run.info.run_id[:8]}… logged, model reloaded with identical predictions"


@check("flask: answer a JSON prediction request")
def _():
    from flask import Flask, jsonify, request
    app = Flask("smoke")

    @app.post("/predict")
    def predict():
        row = pd.DataFrame([request.get_json()])
        return jsonify(price=round(float(_model.predict(row[FEATURES])[0]), 2))

    resp = app.test_client().post("/predict", json={"from": "A", "to": "D",
                                                    "flightType": "premium", "distance": 500})
    assert resp.status_code == 200, resp.status_code
    return f"POST /predict → 200 {resp.get_json()}"


@check("streamlit: render a page (AppTest)")
def _():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string("import streamlit as st\nst.title('Voyage')\nst.metric('Price', 123)")
    at.run(timeout=60)
    assert not at.exception, at.exception
    return f"title {at.title[0].value!r}, metric {at.metric[0].value!r}"


@check("matplotlib + seaborn: save a chart")
def _():
    import matplotlib
    matplotlib.use("Agg")  # draw to files, no window
    import matplotlib.pyplot as plt
    import seaborn as sns
    with tempfile.TemporaryDirectory() as d:
        fig, ax = plt.subplots(figsize=(4, 2))
        sns.histplot(fake["price"], ax=ax)
        fig.savefig(Path(d) / "c.png", dpi=80)
        plt.close(fig)
        size = (Path(d) / "c.png").stat().st_size
    return f"PNG written ({size:,} bytes)"


@check(f"Jupyter kernel '{KERNEL}' inside the venv")
def _():
    from jupyter_client.kernelspec import KernelSpecManager
    spec = KernelSpecManager().get_kernel_spec(KERNEL)
    venv = Path(sys.prefix).resolve()
    assert Path(spec.resource_dir).resolve().is_relative_to(venv), \
        f"kernel stored outside the venv: {spec.resource_dir}"
    assert Path(spec.argv[0]).resolve().is_relative_to(venv), \
        f"kernel runs another python: {spec.argv[0]}"
    return f"{Path(spec.resource_dir).relative_to(venv)} → runs this venv's python"


@check("notebook: run a tiny notebook on the kernel")
def _():
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell("import sys, pandas as pd\nprint(sys.prefix, pd.__version__)")]
    NotebookClient(nb, kernel_name=KERNEL, timeout=120).execute()
    printed = nb.cells[0].outputs[0]["text"].strip()
    assert Path(printed.split()[0]).resolve() == Path(sys.prefix).resolve(), printed
    return f"cell ran in the venv, pandas {printed.split()[-1]}"


@check("data: 3 CSVs present and match MANIFEST.json")
def _():
    import hashlib
    manifest = json.loads((RAW / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    out = []
    for name, meta in manifest.items():
        digest = hashlib.sha256((RAW / name).read_bytes()).hexdigest()
        assert digest == meta["sha256"], f"{name} fingerprint mismatch"
        out.append(f"{name} {meta['bytes'] / 1e6:.1f} MB")
    return ", ".join(out)


@check("docker: engine running + hello-world container")
def _():
    v = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"],
                       capture_output=True, text=True, timeout=60)
    if v.returncode != 0:
        raise RuntimeError("Docker engine not running: start Docker Desktop and re-run")
    r = subprocess.run(["docker", "run", "--rm", "hello-world"],
                       capture_output=True, text=True, timeout=300)
    assert "Hello from Docker!" in r.stdout, (r.stderr or r.stdout)[-200:]
    return f"engine {v.stdout.strip()}, container ran and printed its greeting"


# ---------------------------------------------------------------- report
print("Smoke test")
for ok, label, detail in results:
    print(f"  {'✅' if ok else '⚠️ '} {label:<47} {detail}")
failed = sum(not ok for ok, *_ in results)
print("\nALL CHECKS PASSED" if not failed else f"\n{failed} CHECK(S) FAILED")
sys.exit(1 if failed else 0)
