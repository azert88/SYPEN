# Pilot plan: one STEG feeder, 12 weeks

**Goal.** Run EnergyMind beside STEG's operators on one real low-voltage feeder, in shadow first, then with the agent's
reversible actions switched on, and measure whether it finds real faults earlier, sends fewer useless trucks and gives
customers clear answers. Nothing here changes a meter, a bill or a network asset without a person.

## 1. Plugging in STEG's meter data (exists today)

The platform already loads a utility's own readings: one CSV per house, 15-minute steps, at least 28 days of history,
checked as a whole before anything is loaded (`docs/report/bring-your-own-data.md`, `scripts/db/load_upload.py`). An
answer-key column is refused. For the pilot:

| Week | Step |
|---|---|
| 0 | STEG exports 28+ days of AMI readings for one feeder (20-150 houses) and its topology (transformer, lines, PV). |
| 1 | Validate and load (`load_upload.py --id pilot`); the detector runs on the history; operators check 20 cases by hand. |
| 2 onward | A daily (later 15-minute) feed from the head-end system into the same table: the only new code is the extractor. |

## 2. From SQLite to PostgreSQL for many feeders

| Part | Today | Pilot (1 feeder) | Rollout (many feeders) |
|---|---|---|---|
| Readings, Noosphere vault | PostgreSQL | PostgreSQL | PostgreSQL, one schema per region |
| Agent checkpoints (LangGraph) | SQLite or PostgreSQL (`checkpoint_target`, tested in the whole suite) | PostgreSQL | PostgreSQL, pooled |
| Cases, requests, work orders (`infra/store.py`) | SQLite (WAL) | SQLite is enough for one feeder | Port `Store` to PostgreSQL: same tables, `feeder_id` column, one service per feeder behind one database |
| Audit chain | append-only file, hash-chained | same | same, one chain per feeder, copied nightly |

The `Store` port is the one piece of real work: it has no ORM, so the SQL moves almost as-is (about 2 weeks with its
tests). SQLite stays for laptops and tests.

## 3. What a pilot feeder costs (orders of magnitude, to be confirmed by STEG)

| Item | Estimate | Basis |
|---|---|---|
| Server (API, detector, database) | 1 small VM, about 4 vCPU / 16 GB | the whole stack runs today on one laptop |
| Language model | 33k tokens and 8 calls per investigation (measured, `results/agent/running_cost.json`) | free tier: about 5 investigations a day; a paid tier is needed above that, priced per million tokens |
| People | 1 operator part-time (decisions), 1 engineer part-time (feed, follow-up) | |
| Field visits | the ones the agent asks for: `truck_roll_cost_tnd` 150 TND each (assumption in `configs/value.yaml`) | counted, and compared with visits that found nothing |

## 4. What is measured (agreed before the start)

| Measure | How | Target to discuss |
|---|---|---|
| Real faults found, and how early | cases confirmed by a visit or an operator, time from first reading to case | earlier than today's complaint or billing route |
| Useless visits | work orders closed "nothing found" / all visits | down against STEG's current rate |
| Wrong automatic actions | reversible actions an operator cancelled or reversed | 0 harmful; every cancellation reviewed |
| Operator time per case | time from case to decision (in the audit) | under 5 minutes for a settled case |
| Customer answers | requests answered, time to first answer; consent rate | every request answered within 2 working days |
| Energy and money at stake | the value ledger: kWh, customer-hours, avoided truck rolls, TND with its assumptions stated | reported, never claimed beyond its basis |

**Phases.** Weeks 1-4 shadow (`execution_mode: shadow`: the agent proposes, nothing runs). Weeks 5-12 live with
`auto_dispatch` (visits and office checks only); every other action approved by a person. Stop rule: any harmful
automatic action switches back to shadow until reviewed.
