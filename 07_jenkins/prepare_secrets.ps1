# Creates the two local secrets Jenkins needs (run once, before `docker compose up`).
#   powershell -ExecutionPolicy Bypass -File 07_jenkins\prepare_secrets.ps1
#
# 1. 07_jenkins/.env               JENKINS_ADMIN_PASSWORD=<random 24 characters>
# 2. 07_jenkins/secrets/kubeconfig a copy of this PC's Docker Desktop kubeconfig, rewritten so a
#                                  container can use it: the API server is reached at
#                                  host.docker.internal:6443, while TLS still checks the certificate's
#                                  real name (kubernetes.docker.internal), so no certificate check is skipped.
# Both files are listed in .gitignore: they must never be committed (the kubeconfig holds admin keys).
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
New-Item -ItemType Directory -Force (Join-Path $here "secrets") | Out-Null

$envFile = Join-Path $here ".env"
if (-not (Test-Path $envFile)) {
    $chars = [char[]]"ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789"
    $bytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $pw = -join ($bytes | ForEach-Object { $chars[$_ % $chars.Length] })
    Set-Content -Path $envFile -Value "JENKINS_ADMIN_PASSWORD=$pw" -Encoding ascii -NoNewline
    "created 07_jenkins/.env (Jenkins admin password; read it there when you log in)"
} else { "07_jenkins/.env already exists: kept" }

$cfg = kubectl config view --raw --minify --context docker-desktop -o json | ConvertFrom-Json
$server = $cfg.clusters[0].cluster.server                       # https://kubernetes.docker.internal:6443
$uri = [System.Uri]$server
$cfg.clusters[0].cluster.server = "https://host.docker.internal:$($uri.Port)"
$cfg.clusters[0].cluster | Add-Member -NotePropertyName "tls-server-name" -NotePropertyValue $uri.Host -Force
$cfg | ConvertTo-Json -Depth 10 | Set-Content -Path (Join-Path $here "secrets\kubeconfig") -Encoding ascii
"created 07_jenkins/secrets/kubeconfig (server https://host.docker.internal:$($uri.Port), TLS name $($uri.Host))"
