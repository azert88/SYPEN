# Business model

SYPEN is sold to the utility, not to households. It sits between the smart-meter head-end and STEG's operators:
the detector raises alarms, SYPEN turns them into investigated cases, and STEG's people decide.

## The problem we are paid to solve

| Today, without a trust layer | With SYPEN |
|---|---|
| Every meter alarm lands on an engineer's desk | One case file per incident, with its cause, evidence and proposed action |
| A crew drives out to check a meter that only lost its link | The agent checks the evidence first; a repair crew always needs a person's approval |
| A wrong automatic correction can hide a real fault | Nothing irreversible runs alone (policy-1.6, deny-by-default) |
| Customers wait for an answer | Customers see their own home and get answers in Arabic, French or English |

## Who pays, and for what

| Customer | What they buy | Why |
|---|---|---|
| **STEG** (distribution) | SYPEN per feeder: detection, investigation, case files, audit | Fewer useless field visits, faster answers on real faults, traceable decisions |
| Microgrid and industrial-site operators | The same platform on their own meters | Same problem at a smaller scale |
| Other utilities (later) | The platform plus sealed, anonymous lessons from the Noosphere | They learn from our confirmed cases without receiving any readings |

## Revenue model (proposal, to be agreed with STEG)

1. **Pilot, 12 weeks, one feeder** ([pilot plan](pilot-plan.md)): a fixed fee covering setup, loading STEG's data,
   shadow mode then live mode, and the final measurement report.
2. **Subscription per monitored meter, per year**, billed per feeder brought online. The price falls with volume.
3. **Optional**: Noosphere sharing between regions or utilities, and on-site deployment support.

Prices are set after the pilot, from what the pilot measures (avoided visits, operator time saved), not before.

## Where the value comes from (measured in the pilot, never claimed beforehand)

The value ledger (`agent/configs/value.yaml`, `coordination/value.py`) counts, for every case:

- **avoided truck rolls**, at `truck_roll_cost_tnd` (150 TND, an assumption to be confirmed by STEG);
- **energy at stake**, in kWh, at `tariff_tnd_per_kwh` (an assumption, not the official tariff);
- **customer-minutes without supply** avoided or shortened;
- **operator time per case**, from the audit log.

Every money figure lists the assumptions it rests on, so STEG can replace them with its own numbers.

## What running it costs

| Item | Today (measured or stated in the repo) |
|---|---|
| Server | One small VM (about 4 vCPU / 16 GB); the whole stack runs on one laptop |
| Language model | About 33k tokens and 8 calls per investigation (`results/agent/running_cost.json`) |
| Software | Open-source components (XGBoost, LangGraph, PostgreSQL, Neo4j, Qdrant) |
| People | One operator and one engineer, part-time, per pilot feeder |

## Growth path

| Stage | Scope | What unlocks the next stage |
|---|---|---|
| 1. Pilot | 1 STEG feeder, 20 to 150 houses, 12 weeks | Measured results: useless visits down, 0 harmful automatic actions |
| 2. District | Many feeders, one PostgreSQL schema per region | The case store ported to PostgreSQL (about 2 weeks, [pilot plan](pilot-plan.md)) |
| 3. Utility | Every STEG region, sharing lessons through the Noosphere | Regional rollout agreed with STEG |
| 4. Export | Other utilities and microgrids | The same platform, loaded with their own meter files ([bring your own data](bring-your-own-data.md)) |

## Why STEG would choose SYPEN

- **It works on what STEG already has**: its meters, its readings, its own data format.
- **Nothing irreversible runs without a person**: the AI only takes steps that can be undone.
- **Every decision is traceable**: a hash-chained audit log of what was detected, concluded and done.
- **The data stays home**: readings never leave the site; only sealed, anonymous lessons travel.
- **A low-risk start**: shadow mode first, and a stop rule that switches back to shadow after any harmful action.

## Sustainable Development Goals

SDG 7 (reliable energy) · SDG 9 (trustworthy infrastructure) · SDG 11 (resilient cities) · SDG 13 (more renewables)
