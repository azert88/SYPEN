# EnergyMind: start the whole platform in one step.
#   powershell -ExecutionPolicy Bypass -File scripts\up.ps1 [-DatasetDir C:\path\to\dtstfinal\data] [-CleanDir C:\path\to\Cleandt\_baseline_measured_with_battery] [-Dataset v4|testbed]
#
# -Dataset testbed (or EM_DATASET=testbed): the jury testbed, easy / medium / hard houses cut from v4's test blocks and
# stored in the Docker PostgreSQL (schemas testbed, testbed_truth). It builds the testbed from v4 (16_build_testbed.py),
# loads it (scripts\db\load_testbed.py, idempotent: a changed build replaces it), learns the calibration on v4's CLEAN
# view as for v4 (the testbed has 168 days and carries the scenarios' faults: never a place to learn tolerances) and starts
# the stack on configs/dataset_testbed.yaml. The two database roles' passwords (EM_APP_DB_PASSWORD for every service,
# EM_INSPECTOR_DB_PASSWORD for the inspection service, the only reader of the truth) are generated into .env once.
#
# Needs Python 3.14 and Docker Desktop running. Asks for your Groq API key once (stored in .env, never printed).
# First run: installs the packages and unpacks services\data-v4.tar.xz (the v4 dataset and this site's learned calibration)
# into services\data; later runs start in about a minute. -DatasetDir / -CleanDir rebuild both from the original folders. Opens http://127.0.0.1:8000/platform when it is ready.
#
# -Dataset upload:<slug>: your own readings (docs\report\bring-your-own-data.md), loaded first and by you, as the database
# owner: python scripts\db\load_upload.py --id <slug> --csv-dir <folder>. This script then serves that schema on the SAME
# site and the SAME calibration as the testbed (calibration-testbed); it never loads or rebuilds anything for an upload.
param([string]$DatasetDir = $env:EM_V4_DATASET, [string]$CleanDir = $env:EM_V4_CLEAN,
      [ValidatePattern('^(v4|testbed|upload:[a-z0-9_]{1,24})$')][string]$Dataset = $(if ($env:EM_DATASET) { $env:EM_DATASET } else { "v4" }))
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $py = Join-Path $root ".venv\Scripts\python.exe"
    if (-not (Test-Path $py)) {
        Write-Host "1/6 installing the packages (first run only)"
        & powershell -ExecutionPolicy Bypass -File (Join-Path $root "scripts\bootstrap.ps1")
        if ($LASTEXITCODE -ne 0) { throw "installing the packages failed (see above)" }
    } else { Write-Host "1/6 packages: installed" }

    # .env: the Groq key is asked once; local database passwords are generated once
    if (-not (Test-Path .env)) { Copy-Item .env.example .env }
    $envText = Get-Content .env -Raw
    function Set-EnvValue([string]$name, [string]$value) {
        $script:envText = [regex]::Replace($script:envText, "(?m)^$name=.*$", "$name=$value")
        Set-Content -Path .env -Value $script:envText -Encoding utf8 -NoNewline
    }
    if ($envText -match "(?m)^GROQ_API_KEY=\s*$") {
        $secure = Read-Host "2/6 your Groq API key (https://console.groq.com/keys; Enter to run without the model)" -AsSecureString
        $key = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
        if ($key) { Set-EnvValue "GROQ_API_KEY" $key } else { Write-Host "   no key: finished cases and results show, new investigations fall back safely" }
    } else { Write-Host "2/6 Groq key: set in .env" }
    foreach ($name in "NEO4J_PASSWORD", "POSTGRES_PASSWORD") {
        if ($envText -match "(?m)^$name=\s*$") {
            Set-EnvValue $name ([guid]::NewGuid().ToString("N").Substring(0, 20))
            Write-Host "   generated a local $name in .env"
        }
    }
    if ($envText -match "(?m)^POSTGRES_DSN=\s*$" -and $envText -match "(?m)^POSTGRES_PASSWORD=(\S+)") {
        Set-EnvValue "POSTGRES_DSN" "postgresql://energymind:$($Matches[1])@127.0.0.1:5432/energymind"
    }

    $onDb = $Dataset -ne "v4"      # the testbed and an upload are both read from PostgreSQL as em_app
    if ($Dataset -like "upload:*") {      # fail before the long steps when the owner has not loaded it yet
        Push-Location services
        try { $null = & $py -m energymind_services.data.datasets $Dataset; $found = $LASTEXITCODE } finally { Pop-Location }
        if ($found -ne 0) { throw "no config for ${Dataset}: load it first (python scripts\db\load_upload.py --id <slug> --csv-dir <folder>)" }
    }
    if ($onDb) {
        & $py (Join-Path $root "scripts\db\load_testbed.py") --ensure-passwords
        if ($LASTEXITCODE -ne 0) { throw "generating the testbed database passwords failed (see above)" }
    }

    # the dataset ships with the repository (services\data-v4.tar.xz, with the calibration learned on it)
    if (-not (Test-Path "services\data\v4\house_inventory.csv") -and -not $DatasetDir -and (Test-Path "services\data-v4.tar.xz")) {
        Write-Host "3/6 unpacking the dataset (first run only)"
        & $py -m tarfile -e services\data-v4.tar.xz services\data
        if ($LASTEXITCODE -ne 0) { throw "unpacking services\data-v4.tar.xz failed (see above)" }
    }
    # the dataset (git-ignored): laid out once from the teammate's v4 folders (dtstfinal\data and Cleandt)
    if (-not (Test-Path "services\data\v4\house_inventory.csv")) {
        if (-not $DatasetDir) { $DatasetDir = Read-Host "3/6 path to the v4 data folder (dtstfinal\data)" }
        if (-not $CleanDir) { $CleanDir = Read-Host "3/6 path to the clean houses (Cleandt\_baseline_measured_with_battery)" }
        Write-Host "3/6 setting up the v4 dataset"
        Push-Location services
        try {
            & $py -m energymind_services.data.v4_setup --from $DatasetDir --clean $CleanDir
            if ($LASTEXITCODE -ne 0) { throw "setting up the v4 dataset failed (see above)" }
        } finally { Pop-Location }
    } else { Write-Host "3/6 dataset: in services\data\v4" }

    # this site's calibration (git-ignored): learned once on the clean history. The testbed learns on the SAME clean view
    # (v4's 3_clean_data_without_anomalies, never the testbed's own 168 days with the scenarios' faults) into its own
    # folder; when v4's is already learned that same input is copied instead of learned a second time.
    if ($onDb) { $cal = "calibration-testbed"; $cleanCfg = "configs/dataset_testbed_clean.yaml" }
    else { $cal = "calibration-v4"; $cleanCfg = "configs/dataset_v4_clean.yaml" }
    if (-not (Test-Path "services\data\work\$cal\laws.json")) {
        if ($onDb -and (Test-Path "services\data\work\calibration-v4\laws.json")) {
            Write-Host "4/6 calibration: copying v4's (same clean view, same learning input)"
            Copy-Item -Recurse -Force "services\data\work\calibration-v4" "services\data\work\$cal"
        } else {
            Write-Host "4/6 learning this site's law tolerances and check thresholds on clean data (about 10 minutes, once)"
            Push-Location services
            try {
                $env:EMS_DATASET_CONFIG = $cleanCfg
                & $py -m energymind_services.lawdata.calibrate --from 2018-01-01T00:00+01:00 --to 2018-08-07T00:00+01:00 `
                    --out "data/work/$cal/laws.json"
                if ($LASTEXITCODE -ne 0) { throw "learning the law tolerances failed (see above)" }
                & $py -m energymind_services.feeder.calibrate
                if ($LASTEXITCODE -ne 0) { throw "learning the check thresholds failed (see above)" }
                Remove-Item Env:EMS_DATASET_CONFIG
            } finally { Pop-Location }
        }
    } else { Write-Host "4/6 calibration: learned" }

    Write-Host "5/6 starting Neo4j, Qdrant and PostgreSQL"
    docker compose --env-file .env up -d
    if ($LASTEXITCODE -ne 0) { throw "docker compose failed: is Docker Desktop running?" }
    # the Noosphere vault's own database role (em_vault: no ownership, append-only ledger, no access to the truth): its
    # password is generated into .env once and never printed; the schema is installed here, as the owner, not by the agent
    for ($i = 0; $i -lt 60; $i++) {
        docker compose --env-file .env exec -T postgres pg_isready -U energymind *> $null
        if ($LASTEXITCODE -eq 0) { break }
        Start-Sleep -Seconds 2
    }
    & $py (Join-Path $root "scripts\db\vault_setup.py")
    if ($LASTEXITCODE -ne 0) { throw "installing the Noosphere vault role failed (see above)" }

    if ($Dataset -eq "testbed") {
        Write-Host "   building and loading the jury testbed into PostgreSQL"
        for ($i = 0; $i -lt 60; $i++) {
            docker compose --env-file .env exec -T postgres pg_isready -U energymind *> $null
            if ($LASTEXITCODE -eq 0) { break }
            Start-Sleep -Seconds 2
        }
        if ($DatasetDir) { $env:EM_V4_DATASET = $DatasetDir }      # the ML owner's events.csv (difficulty), when we have it
        & $py (Join-Path $root "detector\training\scripts\16_build_testbed.py")
        if ($LASTEXITCODE -ne 0) { throw "building the testbed failed (see above)" }
        & $py (Join-Path $root "scripts\db\load_testbed.py")
        if ($LASTEXITCODE -ne 0) { throw "loading the testbed failed (see above)" }
    }
    # the dataset config the stack serves: data\datasets.py is the one mapping from -Dataset / EM_DATASET to it
    Push-Location services
    try { $env:EM_STACK_DATASET_CONFIG = (& $py -m energymind_services.data.datasets $Dataset | Out-String).Trim() } finally { Pop-Location }
    if (-not $env:EM_STACK_DATASET_CONFIG) { throw "no dataset config for $Dataset (see above)" }
    Write-Host "   dataset: $Dataset ($env:EM_STACK_DATASET_CONFIG)"

    Write-Host "6/6 starting the platform (Ctrl+C stops it); the browser opens when it is ready"
    Start-Job -ScriptBlock {
        for ($i = 0; $i -lt 300; $i++) {
            try { if ((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/healthz -TimeoutSec 2).StatusCode -eq 200) { break } } catch {}
            Start-Sleep -Seconds 1
        }
        Start-Process "http://127.0.0.1:8000/platform"
    } | Out-Null
    Write-Host "   sign in with the OPERATOR_KEY line of agent\.stack.env"
    & $py (Join-Path $root "agent\scripts\run_stack.py") --platform
} finally { Pop-Location }
