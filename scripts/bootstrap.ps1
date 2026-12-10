# One-time setup: the sypen virtual environment with every package installed editable.
#   powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if (-not (Test-Path .venv)) { py -3.14 -m venv .venv }
    $py = Join-Path $root ".venv\Scripts\python.exe"
    & $py -m pip install -q --upgrade pip
    & $py -m pip install -q -r detector\bundle\requirements.txt
    & $py -m pip install -q -e "contracts[dev]" -e "physics[dev]" -e "knowledge[dev]" -e "services[dev,ml]" -e "agent[dev,postgres]"
    & $py -m pip install -q "neo4j==6.4.1" "qdrant-client==1.20.0" "fastembed==0.9.1"
    if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "created .env from .env.example: fill it in" }
    Write-Host "bootstrap done: $py"
} finally { Pop-Location }
