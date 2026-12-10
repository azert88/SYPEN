# Release check (batch 2, D5): ONE command, every gate. A green run means releasable.
#
#   powershell -ExecutionPolicy Bypass -File agent\scripts\release_check.ps1      (from the workspace root)
#
# Needs: Docker Desktop running, the three .venv folders, agent\.stack.env, ports 8000-8105 and 5432 free
# (stop scripts\run_stack.py first). The Docker stack runs with the LLM switched off: no provider quota is spent.
# Gates: contracts, agent (SQLite), services, Docker build + up, agent suite on PostgreSQL checkpoints, end to end,
# integration smoke, load storm. The benchmark is separate (services: benchmark.run / score).

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))   # scripts -> agent -> layer -> root
$agent = Join-Path $root "agent"; $services = Join-Path $root "services"
$contracts = Join-Path $root "contracts"
$apy = Join-Path $agent ".venv\Scripts\python.exe"; $spy = Join-Path $services ".venv\Scripts\python.exe"
$results = @()

function Gate($name, [scriptblock]$body) {
    $t0 = Get-Date
    Write-Host "`n=== $name" -ForegroundColor Cyan
    & $body
    $ok = ($LASTEXITCODE -eq 0)
    $script:results += [pscustomobject]@{Gate = $name; Result = $(if ($ok) { "PASS" } else { "FAIL" });
                                         Minutes = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)}
}

# keys and secrets from .stack.env, never printed
Get-Content (Join-Path $agent ".stack.env") | Where-Object { $_ -match "^\s*([A-Z_]+)=(.*)$" } | ForEach-Object {
    $null = $_ -match "^\s*([A-Z_]+)=(.*)$"; Set-Item -Path "env:$($Matches[1])" -Value $Matches[2].Trim()
}
$pgPassword = $(if ($env:POSTGRES_PASSWORD) { $env:POSTGRES_PASSWORD } else { "energymind-local" })

Gate "contracts suite" { Push-Location $contracts; & $apy -m pytest tests -q -p no:warnings; Pop-Location }
Gate "agent suite (SQLite)" { Push-Location $agent; & $apy -m pytest tests -q -p no:warnings -m "not live"; Pop-Location }
Gate "services suite" { Push-Location $services; & $spy -m pytest tests -q -p no:warnings; Pop-Location }
# the ML owner's injected table as a declared source; -rs prints "skipped: the injected table is not at ..." when it is absent
Gate "injected source (skipped, with the reason, without the ML table)" {
    Push-Location $services; & $spy -m pytest tests/test_injected_source.py -q -p no:warnings -rs; Pop-Location
}

Push-Location $root
Gate "docker build + up (PostgreSQL checkpoints)" {
    $env:EM_LLM_ENABLED = "false"      # the Docker agent only: removed again below so the test suites keep their defaults
    docker compose --env-file agent/.stack.env up -d --build
    Remove-Item env:EM_LLM_ENABLED
    if ($LASTEXITCODE -ne 0) { return }
    $deadline = (Get-Date).AddMinutes(4)
    do { Start-Sleep 3; $h = try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/readyz -TimeoutSec 3).StatusCode } catch { 0 } }
    until ($h -eq 200 -or (Get-Date) -gt $deadline)
    $global:LASTEXITCODE = $(if ($h -eq 200) { 0 } else { 1 })
}
Pop-Location

Gate "agent suite on PostgreSQL checkpoints" {
    Push-Location $agent
    $env:EM_TEST_PG_DSN = "postgresql://energymind:$pgPassword@127.0.0.1:5432/energymind"
    & $apy -m pytest tests -q -p no:warnings -m "not live"
    Remove-Item env:EM_TEST_PG_DSN
    Pop-Location
}
Gate "end to end (Docker stack)" { Push-Location $agent; & $apy -m pytest tests_e2e -q -p no:warnings; Pop-Location }

# the Docker feeder replays the published year: mount a timeline that ends NOW, so recent windows have data
$liveNow = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:00:00+00:00")
$mount = @{set_dir = $null; mount_id = "release-check"; data_t0 = "2018-07-14T18:00:00+01:00"; live_t0 = $liveNow} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8101/v1/admin/mount -Headers @{"X-API-Key" = $env:ADMIN_KEY} `
    -ContentType "application/json" -Body $mount | Out-Null
$endT = (Get-Date).ToUniversalTime().AddHours(-2); $endT = $endT.AddMinutes(-$endT.Minute).AddSeconds(-$endT.Second)
$end = $endT.ToString("yyyy-MM-ddTHH:mm:00+00:00"); $start = $endT.AddMinutes(-45).ToString("yyyy-MM-ddTHH:mm:00+00:00")
Gate "integration smoke (Docker stack)" {
    Push-Location $agent
    $env:EM_HMAC_SECRET = $env:SCOPE_SECRET; $env:EM_FEEDER_URL = "http://127.0.0.1:8101"
    $env:EM_CASES_URL = "http://127.0.0.1:8102"; $env:EMS_MEASUREMENTS_URL = "http://127.0.0.1:8101"
    $env:EM_AGENT_URL = "http://127.0.0.1:8000"; $env:EM_DETECTOR_API_KEY = $env:DETECTOR_KEY; $env:EM_OPS_API_KEY = $env:OPS_KEY
    & $apy scripts\integration_smoke.py --asset house_07 --start $start --end $end
    Pop-Location
}
Gate "load storm (40 verdicts at once)" {
    Push-Location $agent; & $apy scripts\load_storm.py --n 40 --agent-url http://127.0.0.1:8000; Pop-Location
}

# leave the stack as an operator would find it: the agent recreated with the LLM ON (the gates ran it off to spare quota)
Push-Location $root
docker compose --env-file agent/.stack.env up -d --no-deps --force-recreate agent | Out-Null
Pop-Location
Write-Host "Docker agent recreated with the LLM back on (compose default)" -ForegroundColor Cyan

Write-Host "`n=== RELEASE CHECK" -ForegroundColor Cyan
$results | Format-Table -AutoSize
$red = @($results | Where-Object Result -eq "FAIL").Count
if ($red -eq 0) { Write-Host "RELEASE CHECK: GREEN" -ForegroundColor Green; exit 0 }
Write-Host "RELEASE CHECK: RED ($red gate(s) failed)" -ForegroundColor Red; exit 1
