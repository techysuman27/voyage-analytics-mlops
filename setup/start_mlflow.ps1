# Start the MLflow tracking server (Phase 4).
#
#   powershell -ExecutionPolicy Bypass -File setup\start_mlflow.ps1
#
# Then open http://127.0.0.1:5000 . Stop it with Ctrl+C.
#
# Where MLflow keeps things (deliberately OUTSIDE OneDrive: OneDrive syncing a database file
# while MLflow writes to it can lock or corrupt it, and model files would be uploaded constantly):
#   C:\Users\<you>\mlflow-voyage\mlflow.db     runs, parameters, metrics, model registry (SQLite)
#   C:\Users\<you>\mlflow-voyage\artifacts\    saved models, charts, reports
#
# --host 0.0.0.0 lets Docker containers (Airflow, Phase 8) reach it as host.docker.internal:5000.
# --allowed-hosts lists the host names MLflow accepts requests for (its protection against
# DNS-rebinding attacks); host.docker.internal is how the containers will call it.
$store = Join-Path $HOME "mlflow-voyage"
New-Item -ItemType Directory -Force (Join-Path $store "artifacts") | Out-Null
$db = ("sqlite:///" + (Join-Path $store "mlflow.db")) -replace "\\", "/"
$art = ([System.Uri](Join-Path $store "artifacts")).AbsoluteUri
$py = Join-Path $HOME "venvs\voyage\Scripts\python.exe"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
# --workers 1: the default is 4 processes; one is plenty for one user and saves RAM (7.7 GB PC).
& $py -m mlflow server --backend-store-uri $db --artifacts-destination $art --workers 1 `
    --host 0.0.0.0 --port 5000 --allowed-hosts "localhost,localhost:5000,127.0.0.1,127.0.0.1:5000,host.docker.internal,host.docker.internal:5000"
