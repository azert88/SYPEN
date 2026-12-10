# Anomaly injection

How the test anomalies in the EnergyMind datasets were made. The anomalies are injected into a physical baseline of
13 houses on one transformer (Tunis conditions, 2018, 15 minutes). The truth is known, so every detector can be scored.

Source: the ML team's repository `azert88/energymind-tunisia`, branch `energymind-v3`, commit `ec8de8b`. The injection
scripts in `../training/scripts/` match that branch (only comments differ; the report script now reads its check counts from
the validation file); the event catalogue is copied unchanged. Method report: [`docs/ml/EnergyMind_anomaly_injection_method.pdf`](../../docs/ml/EnergyMind_anomaly_injection_method.pdf).
Checks: [`docs/ml/02_injection_validation.md`](../../docs/ml/02_injection_validation.md) (989 of 993 automatic physics checks pass; the 4 borderline failures are listed there).

## What is injected (14 modes, reported as 11 types)

| Group | Modes | Houses |
|---|---|---|
| Grid events | localized grid outage, sustained undervoltage, transformer overload | all houses |
| Equipment events | battery charge failure, battery discharge failure, PV partial shading | the 4 PV houses |
| Meter problems | meter frozen, meter dropout, and the four meter-fault modes: drift, noise, current bias, voltage-sensor fault | all houses |
| Data manipulation | falsified under-report, falsified replay | all houses |

Reports and the platform show **meter fault** as one type for drift, noise, current bias and voltage-sensor fault, so the
benchmarks list 11 types. The injection itself keeps the 14 modes, so each one can still be traced in `events.csv`.

## How it works (`02_inject.py`, `inject_lib.py`)

- **Seeded:** seed 7. The same code and baseline give the same events.
- **Blocks first:** the year is cut into 26 blocks of 14 days. Each block is train, validation or test before any event is
  placed (test 3, 9, 16, 22; validation 6, 12, 19, 24). Every event lies fully inside one block, so none crosses two splits.
- **Labels only where observable:** a current fault is labelled only while the house imports more than 150 W; a battery
  charge failure only while PV surplus exists; shading only where the measured PV really changes. A step can carry up to two labels.
- **Physical, not painted on:** an anomaly changes the quantities the meter reports and what follows from them (for
  example an overload load is unmetered, so only the transformer sees it).
- **Truth kept apart:** `truth/` holds the true physical values for validation and plots only; models never read it.

## Files

| Path | What |
|---|---|
| `data/events.csv`, `data/events.json` | the v3 event catalogue: 492 events with type, houses, start and end, duration, split, block, parameters, cause |
| `data/injection_config_used.json` | seed, test and validation blocks, number of events per mode, import threshold |
| `config/tunisia_config.json` | Tunisian conditions used by the injection |
| `../training/scripts/01_build_physical_baseline.py` | the clean physical baseline |
| `../training/scripts/02_inject.py`, `inject_lib.py`, `physics.py` | the injection |
| `../training/scripts/03_validate_injection.py` | physics checks on the injected data |
| `../training/scripts/11_injection_report.py` | the method report |
| `../training/scripts/17_make_references.py`, `refs_lib.py` | the two reference inputs added in v4: a second meter and a roof sensor, computed from the true values and degraded to realistic accuracy |
| `../../services/data/v4/2_labels/anomaly_events.csv` | v4 catalogue: 544 events |
| `../../services/data/v4/2_labels/hard_negatives.csv` | v4 hard negatives: 454 normal episodes built to look like faults (holiday absence, cloud passage, comms maintenance, meter exchange, voltage transient and others) |

## Numbers

| | v3 | v4 |
|---|---|---|
| Anomaly events | 492 | 544 |
| Hard negatives | none | 454 |
| Reference inputs | none | second meter, roof sensor |
| Detector macro F1 (11 types, test blocks) | not scored on v4 | 0.70 |

Test events: 85 anomalies and 68 hard negatives in v4. Types with only 4 to 8 test events give wide uncertainty.

## Limits

- The data are simulated. The faults are realistic in form but they are our model of faults, not field recordings.
- The code that builds the v4 hard negatives is not in the shared scripts; the v4 files above are the data as delivered by
  the ML team. The v3 scripts do not regenerate the 544-event catalogue.
- Re-running the injection needs the exported baseline (`data/01_physical_baseline`), which is not stored in this repository.
