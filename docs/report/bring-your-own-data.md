# Bring your own data

You can point the platform at your own meter readings. The data is checked first and loaded second, by you, as the
database owner (the same way the testbed is loaded): no service can create a schema, so there is no upload endpoint.

## What to prepare

A folder with **one CSV per house**, named `<house_id>.csv`, for every house of the feeder the stack serves (the
SimBench 13-house feeder: `house_01` to `house_13`, from the dataset inventory). Each file:

- the first column is `timestamp`, local time without an offset (`2018-03-05 14:15:00`), one row per **15 minutes**,
  strictly increasing, no gaps;
- the columns of the testbed's `readings` table (`scripts/db/testbed.sql`), the same as the shipped houses: per phase
  `U_1..3`, `I_1..3`, `P_1..3`, `Q_1..3`, `S_1..3`, `PF_1..3`, the totals `P_TOT`, `Q_TOT`, `S_TOT`, `PF_TOT` (these 22 are
  required), `P_PV_W` for a house that has PV (required there), and optionally the rest of that table (appliances,
  `grid_available`, `check_meter_energy_kwh`, battery and inverter columns, `irradiance_w_m2`, `module_temp_c`);
- numbers only (an empty cell is a missing reading and is allowed);
- **at least 28 days of history plus 1 day to replay** in every house, and every house covering the same period.

There is **no answer key** in an upload. A column that carries a label, an event, a fault flag or a truth (`label`,
`anomaly`, `fault`, `event`, `inject`, `scenario`, `truth`, ...) is refused with that sentence (truth firewall, rule R10).

## What is validated

`services/energymind_services/data/upload.py` checks the whole folder and reports **every** problem at once, as plain
sentences with the file and the row, then loads nothing if there is any:

missing or unknown columns; an answer-key column; unparsable timestamps (or one with an offset); timestamps that are not
strictly increasing or not on the quarter hour; gaps against the 15-minute step; fewer than 28 days of history; readings
that are not numbers; a house of the topology with no file, or a file for a house that is not in it; houses that do not
cover the same period.

## The three commands

```powershell
# 1. validate and load (as the database owner; POSTGRES_DSN from .env; the compose stack must be up)
python scripts\db\load_upload.py --id acme --csv-dir C:\data\acme_houses
#    --id is [a-z0-9_]{1,24} (it names the schema upload_acme); --replace loads over an existing upload of that id

# 2. switch the stack to it
powershell -ExecutionPolicy Bypass -File scripts\up.ps1 -Dataset upload:acme       # Linux/macOS: scripts/up.sh --dataset upload:acme

# 3. (optional) check which config the services will serve
cd services; python -m energymind_services.data.datasets upload:acme               # -> configs/dataset_upload_acme.yaml
```

The loader creates schema `upload_acme` with the testbed's wide `readings` table, grants `SELECT` to `em_app` only (never to
`em_inspector` or `em_vault`), records the load in `datasets.upload_registry` (id, loaded_at, houses, row_count, first and
last timestamp; owner-only, `scripts/db/upload.sql`) and writes `services/configs/dataset_upload_acme.yaml` (git-ignored).
`up.ps1` / `up.sh` never load or rebuild anything for an upload; they only serve it.

## What you will and will not see

- The same site and the same **calibration** as the testbed: the law tolerances and check thresholds are learned on v4's clean
  view (`calibration-testbed`), not on your readings. Your upload is "the same site, new readings".
- The detector streams your readings (from day 29 on, after the 28 days of history), the agent investigates, proposes and
  explains exactly as it does on the testbed.
- **No scenarios**: the scenario picker is hidden (`GET /v1/replay/scenarios` and `/v1/replay/houses` answer 404).
- **No answer key and no scoring**: nothing says what is "really" wrong, so no precision, recall or verdict score is computed,
  and the simulated inspector does not report (it would only be guessing "nothing found"): an inspection ticket and
  its work order stay open until a person closes them or records what they found on the case. A fault you break
  yourself with Try it is the exception: its answer is known, so the inspector reports it. The agent's findings are findings, not graded answers.
- **No transformer meter**: an upload carries houses only, so the checks that need the transformer's readings say they are
  unavailable.

## Not covered

Other topologies than the 13-house feeder, other time steps than 15 minutes, a transformer file, and a daylight-saving
time zone (the grid's zone is fixed-offset).
