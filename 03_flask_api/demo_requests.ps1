# Phase 5: call the running API over real HTTP and save what it answers.
#   powershell -ExecutionPolicy Bypass -File 03_flask_api\demo_requests.ps1
# (Start the API first: <venv python> 03_flask_api\serve.py)
param([string]$Base = "http://127.0.0.1:8000")
$ErrorActionPreference = "Stop"

function Show($title, $method, $path, $body) {
    "`n=== $title`n> $method $path" + $(if ($body) { "`n> body: $body" } else { "" })
    try {
        $r = Invoke-WebRequest -Uri "$Base$path" -Method $method -Body $body -ContentType "application/json" -UseBasicParsing
        "< $($r.StatusCode)  X-Request-ID: $($r.Headers['X-Request-ID'])"
        $r.Content
    } catch {
        # Windows PowerShell 5.1 treats 4xx/5xx as exceptions; the body is in ErrorDetails
        "< $([int]$_.Exception.Response.StatusCode)  X-Request-ID: $($_.Exception.Response.Headers['X-Request-ID'])"
        $_.ErrorDetails.Message
    }
}

Show "Readiness" GET "/health/ready"
Show "Model in service" GET "/api/v1/model-info"
Show "One flight (real price in the data: 1434.38)" POST "/api/v1/flights/predict" '{"from": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "firstClass", "agency": "FlyingDrops"}'
Show "Batch of two" POST "/api/v1/flights/predict" '[{"from": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "firstClass", "agency": "FlyingDrops"}, {"from": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "economic", "agency": "Rainbow"}]'
Show "Missing field" POST "/api/v1/flights/predict" '{"from": "Recife (PE)", "to": "Natal (RN)", "flightType": "economic"}'
Show "Route that doesn't exist" POST "/api/v1/flights/predict" '{"from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)", "flightType": "economic", "agency": "Rainbow"}'
Show "Class the agency doesn't sell" POST "/api/v1/flights/predict" '{"from": "Recife (PE)", "to": "Natal (RN)", "flightType": "economic", "agency": "FlyingDrops"}'
