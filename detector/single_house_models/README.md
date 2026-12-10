# Single-house models (six algorithms): training code, saved models, results

Six detectors (LightGBM, XGBoost, Random Forest, HistGradientBoosting, MLP, Extra Trees) that read **one house and its transformer** (no neighbours) and name one of 11 anomaly types per 15-minute step.
They are the benchmark models of the ML team; the platform's streaming detector (`detector/bundle_v4/`) is a separate, later model
that also uses a second meter and a roof sensor. Report: [`docs/ml/EnergyMind_model_benchmark_lightgbm_xgboost.pdf`](../../docs/ml/EnergyMind_model_benchmark_lightgbm_xgboost.pdf)
(all six models: [`EnergyMind_model_benchmark.pdf`](../../docs/ml/EnergyMind_model_benchmark.pdf)). LightGBM and XGBoost are the two saved
models; the other four are described by their saved results and re-fitted by `scripts/23b_refit_sklearn_models.py`.

Source: the ML team's repository `ml-team/PES-energymindv3_teammate`, commit `e1a59cd` (scripts and saved models copied unchanged,
plus our scoring and report scripts 23a, 23b, 23, 24).

The platform runs XGBoost. The reasons, and what the comparison does not show, are in
[docs/report/why-xgboost.md](../../docs/report/why-xgboost.md).

## What they do

- **Input:** the house's smart meter (U, I, P, Q, S, PF per phase; PV, battery and inverter values on the four PV houses) and the
  transformer (loading %, P, Q, LV voltage, other feeders' P). 111 features per step, computed only from the past (28 days of history).
- **Output:** per step, a probability for each anomaly class; a class is flagged when its probability passes a threshold tuned on validation.
  Two flags can be on at once.
- **Anomaly types reported (11):** localized grid outage, sustained undervoltage, transformer overload, battery charge failure, battery
  discharge failure, pv partial shading, meter frozen, meter dropout, meter fault, falsified under report, falsified replay.
  Meter fault is the type for a meter whose reading is off (drift, noise, current bias, voltage-sensor fault).

## How they were trained (`scripts/05_benchmark_single_models.py`, `05b_single_house_model.py`)

- Data: 13 simulated houses (4 with PV and battery), one 160 kVA transformer, 2018, 15 minutes, 492 injected events.
- Split: 26 blocks of 14 days fixed before injection: 18 train, 6 validation, 4 test (3, 9, 16, 22). No event crosses two splits.
- Normal steps reduced to 1:1; rare types up-weighted (cap 25x); a step with two labels is used twice (weight split).
- LightGBM: 1500 trees at most, learning rate 0.05, 63 leaves, early stopping on validation. XGBoost: 1500 trees at most, learning rate
  0.08, depth 8, early stopping on validation.
- One decision threshold per class, tuned on validation. A class the model cannot separate on validation (PR-AUC below 0.5) is switched off.
- Features that only the simulator could know were removed after a leakage audit (`14_leakage_audit.py`; 0 suspect features remain).
  The test blocks are used once, at the end.

## Results on the test blocks (11 types)

| | Macro F1 | Detect. precision / recall | Event recall / precision | False alarms per house-day | Meter fault P / R / F1 |
|---|---|---|---|---|---|
| LightGBM | 0.813 | 0.975 / 0.520 | 0.842 / 0.905 | 0.150 | 0.97 / 0.39 / 0.56 |
| XGBoost | 0.813 | 0.980 / 0.522 | 0.865 / 0.864 | 0.158 | 0.98 / 0.39 / 0.56 |
| Random Forest | 0.820 | 0.958 / 0.541 | 0.860 / 0.884 | 0.231 | 0.56 (F1) |
| HistGradientBoosting* | 0.815 | 0.969 / 0.527 | 0.842 / 0.873 | 0.177 | 0.56 (F1) |
| MLP* | 0.800 | 0.947 / 0.539 | 0.856 / 0.813 | 0.299 | 0.56 (F1) |
| Extra Trees | 0.792 | 0.924 / 0.511 | 0.831 / 0.889 | 0.467 | 0.54 (F1) |

\* re-fitted here, with thresholds re-tuned on validation (see below).

Full per-type tables are in the PDF and in `models/single_house/results_11_types.json`.

Read these with care:
- The macro F1 is higher than in the earlier report (0.729 and 0.730) mostly because of how it is averaged: two types that used to be
  switched off and counted as 0 are now part of meter fault. Meter fault itself scores about 0.56, the weakest enabled type, with a
  recall of 0.39. This is not a better model.
- Event recall and precision follow the shared metric code as it stands (`ml_common.event_metrics`), so they differ from the earlier PDF.
- Simulated feeder, injected anomalies: not field performance. Some types have only 4 to 8 test events.

## Files

| Path | What |
|---|---|
| `scripts/` | training (`05`, `05b`), features (`features_lib.py`), metrics (`ml_common.py`), leakage audit (`14`), explanations (`13`), event metrics (`18`), report (`10`, `24`), scoring on 11 types (`23`), input rebuild (`23a`, `23b`) |
| `models/single_house/lightgbm.joblib`, `xgboost.joblib` | the saved models, with thresholds, features and disabled types (joblib files are Python pickles: load only from a source you trust) |
| `models/single_house/*_results.json` | the six models' saved metrics (original scoring); `results_11_types.json` holds the 11-type scores of all six models |
| `data/02_injected/events.csv`, `data/04_model_ready/feature_columns.json` | small files the scripts read (the full dataset is described in `docs/ml/dataset_v3_README.md` and is not stored here) |

## Reproduce

The scripts expect the exported dataset (`1_data_with_anomalies`, `2_labels`); it is not in this repository.

    cd detector/single_house_models/scripts
    python 23a_rebuild_inputs_from_csv.py --dataset <dataset folder>     # features; checks the saved models' macro F1 is reproduced
    python 23_score_11_types.py                                           # needs the other four models' probabilities, see ml-github-update/README.md
    python 24_benchmark_report_11_types.py --models lightgbm,xgboost --out EnergyMind_model_benchmark_lightgbm_xgboost.pdf

On our run, step 23a reproduced the saved macro F1 exactly for LightGBM and XGBoost (0.7286 and 0.7296), and 23b for Random
Forest and Extra Trees (0.7333 and 0.7051). HistGradientBoosting and MLP did not reproduce exactly (0.7304 against 0.7276, 0.6591
against 0.6571), so their thresholds were re-tuned on validation; their rows carry that caveat. The four other models have no
saved weights in the shared repository, only results; the anomaly injection is in `../anomaly_injection/`.

The macro F1 of every model rises by the same arithmetic as above, so the ranking between models is about as informative as
before: the models are within about 0.03 of each other, and Random Forest and Extra Trees pay for it with more false alarms.
