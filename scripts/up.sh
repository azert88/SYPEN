#!/usr/bin/env bash
# EnergyMind: start the whole platform in one step (Linux / macOS).
#   scripts/up.sh [--dataset v4|testbed|upload:<slug>]
# The v4 dataset and its calibration ship with the repository (services/data-v4.tar.xz), unpacked on the first run.
#
# --dataset testbed (or EM_DATASET=testbed): the jury testbed (easy / medium / hard houses from v4's test blocks) in the
# Docker PostgreSQL. It needs the v4 dataset laid out in services/data/v4 (python -m energymind_services.data.v4_setup),
# builds and loads the testbed (idempotent), learns the calibration on v4's CLEAN view (copied from calibration-v4 when
# that is learned) and starts the stack on configs/dataset_testbed.yaml. The two database roles' passwords are generated
# into .env once (EM_APP_DB_PASSWORD for every service, EM_INSPECTOR_DB_PASSWORD for the inspection service only).
# --dataset upload:<slug>: your own readings (docs/report/bring-your-own-data.md), loaded first and by you as the database
# owner (python scripts/db/load_upload.py --id <slug> --csv-dir <folder>); served on the testbed's site and calibration.
# Needs Python 3.14 and Docker running. Asks for your Groq API key once (stored in .env, never printed).
set -euo pipefail
dataset_name="${EM_DATASET:-v4}"
if [ "${1:-}" = "--dataset" ]; then dataset_name="${2:?--dataset needs v4, testbed or upload:<slug>}"; shift 2; fi
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
py="$root/.venv/bin/python"
if [ ! -x "$py" ]; then
  echo "1/6 installing the packages (first run only)"
  python3.14 -m venv .venv
  "$py" -m pip install -q --upgrade pip
  "$py" -m pip install -q -r detector/bundle/requirements.txt
  "$py" -m pip install -q -e "contracts[dev]" -e "physics[dev]" -e "knowledge[dev]" -e "services[dev,ml]" -e "agent[dev,postgres]"
  "$py" -m pip install -q "neo4j==6.4.1" "qdrant-client==1.20.0" "fastembed==0.9.1"
else echo "1/6 packages: installed"; fi

[ -f .env ] || cp .env.example .env
set_env() { "$py" - "$1" "$2" <<'PY'
import re, sys, pathlib
p = pathlib.Path(".env"); s = p.read_text(encoding="utf-8")
p.write_text(re.sub(rf"(?m)^{sys.argv[1]}=.*$", f"{sys.argv[1]}={sys.argv[2]}", s), encoding="utf-8")
PY
}
if grep -qE '^GROQ_API_KEY=\s*$' .env; then
  read -r -s -p "2/6 your Groq API key (https://console.groq.com/keys; Enter to run without the model): " key; echo
  [ -n "$key" ] && set_env GROQ_API_KEY "$key"
else echo "2/6 Groq key: set in .env"; fi
for name in NEO4J_PASSWORD POSTGRES_PASSWORD; do
  grep -qE "^$name=\s*$" .env && set_env "$name" "$("$py" -c 'import secrets;print(secrets.token_hex(10))')" && echo "   generated a local $name"
done
grep -qE "^POSTGRES_DSN=\s*$" .env && set_env POSTGRES_DSN "postgresql://energymind:$(sed -n "s/^POSTGRES_PASSWORD=//p" .env)@127.0.0.1:5432/energymind" || true

if [ ! -f services/data/v4/house_inventory.csv ]; then
  echo "3/6 unpacking the dataset (first run only)"
  mkdir -p services/data && "$py" -m tarfile -e services/data-v4.tar.xz services/data
fi
if [ "$dataset_name" = "testbed" ] || [ "${dataset_name#upload:}" != "$dataset_name" ]; then
  (cd services && "$py" -m energymind_services.data.datasets "$dataset_name" >/dev/null) || exit 1   # an upload must be loaded first
  "$py" scripts/db/load_testbed.py --ensure-passwords
  [ -f services/data/v4/house_inventory.csv ] || { echo "the testbed is cut from v4: lay it out first (python -m energymind_services.data.v4_setup --from <dtstfinal/data> --clean <Cleandt/_baseline_measured_with_battery>)"; exit 1; }
  if [ ! -f services/data/work/calibration-testbed/laws.json ]; then
    if [ -f services/data/work/calibration-v4/laws.json ]; then
      echo "4/6 calibration: copying v4's (same clean view, same learning input)"
      cp -r services/data/work/calibration-v4 services/data/work/calibration-testbed
    else
      echo "4/6 learning this site's calibration on v4's clean view (about 10 minutes, once)"
      (cd services && EMS_DATASET_CONFIG=configs/dataset_testbed_clean.yaml "$py" -m energymind_services.lawdata.calibrate          --from 2018-01-01T00:00+01:00 --to 2018-08-07T00:00+01:00 --out data/work/calibration-testbed/laws.json        && EMS_DATASET_CONFIG=configs/dataset_testbed_clean.yaml "$py" -m energymind_services.feeder.calibrate)
    fi
  else echo "4/6 calibration: learned"; fi
  echo "5/6 starting Neo4j, Qdrant and PostgreSQL"
  docker compose --env-file .env up -d
  for _ in $(seq 1 60); do docker compose --env-file .env exec -T postgres pg_isready -U energymind >/dev/null 2>&1 && break; sleep 2; done
  "$py" scripts/db/vault_setup.py   # the vault's own database role (em_vault): password generated into .env, schema installed as the owner
  if [ "$dataset_name" = "testbed" ]; then   # an upload is loaded by the owner, not here
    "$py" detector/training/scripts/16_build_testbed.py
    "$py" scripts/db/load_testbed.py
  fi
  export EM_STACK_DATASET_CONFIG="$(cd services && "$py" -m energymind_services.data.datasets "$dataset_name")"
  echo "6/6 starting the platform: http://127.0.0.1:8000/platform (sign in with OPERATOR_KEY from agent/.stack.env)"
  exec "$py" agent/scripts/run_stack.py --platform
fi

echo "3/6 dataset: in services/data/v4"; echo "4/6 calibration: learned"
echo "5/6 starting Neo4j, Qdrant and PostgreSQL"
docker compose --env-file .env up -d
for _ in $(seq 1 60); do docker compose --env-file .env exec -T postgres pg_isready -U energymind >/dev/null 2>&1 && break; sleep 2; done
"$py" scripts/db/vault_setup.py   # the vault's own database role (em_vault): password generated into .env, schema installed as the owner
export EM_STACK_DATASET_CONFIG="$(cd services && "$py" -m energymind_services.data.datasets "$dataset_name")"
echo "6/6 starting the platform: http://127.0.0.1:8000/platform (sign in with OPERATOR_KEY from agent/.stack.env)"
"$py" agent/scripts/run_stack.py --platform
