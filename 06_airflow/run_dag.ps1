# Trigger the retraining DAG, wait until it finishes, print every task's final state.
#
#   powershell -ExecutionPolicy Bypass -File 06_airflow\run_dag.ps1                         # normal run
#   powershell -ExecutionPolicy Bypass -File 06_airflow\run_dag.ps1 -Force                  # retrain anyway
#   powershell -ExecutionPolicy Bypass -File 06_airflow\run_dag.ps1 -Force -Only rate_card  # weak model on purpose
#
# (Airflow must be running: docker compose -f 06_airflow/compose.yml up -d; MLflow too.)
param([switch]$Force, [string[]]$Only, [int]$TimeoutMinutes = 20)
$dag = "flight_price_retraining"
$runId = "manual__" + (Get-Date -Format "yyyyMMddTHHmmss")
$conf = @{ force = [bool]$Force }
if ($Only) { $conf.only = @($Only) }
$json = $conf | ConvertTo-Json -Compress
# Windows PowerShell 5.1 strips double quotes from arguments passed to programs: escape them.
$arg = $json -replace '"', '\"'
"Triggering $dag  run_id=$runId  conf=$json"
docker exec voyage-airflow airflow dags trigger $dag --run-id $runId --conf $arg 2>&1 | Out-Null
$t0 = Get-Date
do {
    Start-Sleep 5
    # Windows PowerShell 5.1 returns a JSON list as ONE object: ForEach-Object unrolls it first
    $run = docker exec voyage-airflow airflow dags list-runs $dag -o json 2>$null | ConvertFrom-Json |
           ForEach-Object { $_ } | Where-Object { $_.run_id -eq $runId }
    $state = $run.state
} while ($state -notin @("success", "failed") -and ((Get-Date) - $t0).TotalMinutes -lt $TimeoutMinutes)
"Run finished: $state after $([math]::Round(((Get-Date) - $t0).TotalSeconds)) s"
docker exec voyage-airflow airflow tasks states-for-dag-run $dag $runId -o json 2>$null | ConvertFrom-Json |
    ForEach-Object { $_ } | ForEach-Object { "{0,-20} {1}" -f $_.task_id, $_.state }
