# Single-house benchmark on the 11 anomaly types: files for the ML repository

Everything here is ready to copy into `PES-energymindv3_teammate`, keeping the same relative paths. No model file is
changed: the six models are scored again, nothing is trained on new data.

## What goes where

| File here | Copy to | What it is |
|---|---|---|
| `reports/EnergyMind_model_benchmark.pdf` | `reports/` (replaces the old one) | the benchmark, 5 pages, over 11 anomaly types |
| `reports/EnergyMind_model_benchmark_lightgbm_xgboost.pdf` | `reports/` | the same report for LightGBM and XGBoost only (`24_... --models lightgbm,xgboost --out ...`) |
| `reports/benchmark_single_house_11_types.csv` | `reports/` | one row per model: scores and F1 of each of the 11 types |
| `reports/figures/bench_macro_f1.png`, `bench_false_alarms.png`, `xai_shap_top_11_types.png` (and the two `*_lightgbm_xgboost.png`) | `reports/figures/` | the figures of the PDF |
| `training_code/models/single_house/results_11_types.json` | same path | per model: overall, per type, per event, disabled types |
| `training_code/scripts/23_score_11_types.py` | same path | scores the saved probabilities on the 11 types |
| `training_code/scripts/24_benchmark_report_11_types.py` | same path | builds the PDF from `results_11_types.json` |
| `training_code/scripts/23a_rebuild_inputs_from_csv.py`, `23b_refit_sklearn_models.py` | same path | only for a machine without `data/02_injected` and the saved probabilities (see below) |

The old `reports/benchmark_single_house.csv` is left as it is.

## The 11 types

localized grid outage, sustained undervoltage, transformer overload, battery charge failure, battery discharge failure,
pv partial shading, meter frozen, meter dropout, **meter fault**, falsified under report, falsified replay.

Meter fault is the type for a meter whose reading is off. A step is a meter fault in the truth when any of
`meter_drift`, `meter_noise`, `meter_bias_current` or `voltage_sensor_fault` is set, and the model flags a meter fault
when any of its four per-type flags is on, each with the threshold the model already had (tuned on validation).
Detection (anomaly or not) and false alarms cannot change, and the script asserts it.

## Result (test blocks 3, 9, 16, 22; 11 types)

| Model | Macro F1 (val) | Macro F1 (test) | Detect. F1 | Event recall | Event precision | False alarms / house-day | Meter fault F1 |
|---|---|---|---|---|---|---|---|
| LightGBM (recommended) | 0.831 | 0.813 | 0.678 | 0.842 | 0.905 | 0.150 | 0.562 |
| Random Forest | 0.829 | 0.820 | 0.692 | 0.860 | 0.884 | 0.231 | 0.560 |
| Extra Trees | 0.824 | 0.792 | 0.658 | 0.831 | 0.889 | 0.467 | 0.541 |
| HistGradientBoosting | 0.822 | 0.815 | 0.683 | 0.842 | 0.873 | 0.177 | 0.556 |
| XGBoost | 0.820 | 0.813 | 0.681 | 0.865 | 0.864 | 0.158 | 0.563 |
| MLP | 0.800 | 0.800 | 0.687 | 0.856 | 0.813 | 0.300 | 0.562 |

## Read this before quoting the numbers

- **The macro F1 moved from about 0.73 to about 0.81 mostly because of how it is averaged.** In the earlier report
  `meter_drift` and `meter_bias_current` were switched off and counted as 0 in the average, and `meter_noise` and
  `voltage_sensor_fault` were counted separately. Meter fault has an F1 of about 0.56. It is the weakest enabled type, and
  its precision and recall are in the PDF. Do not present 0.81 as a better model than 0.73.
- **Event counts differ from the earlier PDF.** Events are now counted by the shared metric code `ml_common.event_metrics` as it
  stands in the repository: an overlapping event of another type does not count as an event of the type (its own comment says so).
  The saved `lightgbm_results.json` already gives event recall 0.748 where the earlier PDF printed 0.681, and the earlier PDF
  counted more events per type (for example 13 battery discharge failures against 8 now). Event recall and precision are
  therefore not comparable with the earlier PDF.
- **Two models were re-fitted, not loaded.** Only `lightgbm.joblib` and `xgboost.joblib` are in the repository. Random Forest and
  Extra Trees, re-fitted with the same settings and seeds, reproduce their saved macro F1 exactly (0.7333, 0.7051).
  HistGradientBoosting (0.7304 against 0.7276) and MLP (0.6591 against 0.6571) differ slightly, probably because of library
  versions, so their thresholds were tuned again on validation (`--retune hist_gb,mlp`). That moved the MLP false-alarm rate from
  0.247 to 0.300. If you still hold the original model files, run step 23 on their probabilities instead, without `--retune`.
- **The 13-house comparison (old section 7) is not in the new PDF.** It needs the 13-house models and their data, which are not in
  the repository, and the two sets of numbers would be on different scales.
- LightGBM and XGBoost were checked against the saved results before use: the macro F1 is reproduced to 4 decimals (0.7286, 0.7296).

## Reproduce

On the machine that has the pipeline (`data/02_injected`, `models/single_house/*_P_val.npy`, `*_P_test.npy`):

    python 23_score_11_types.py
    python 24_benchmark_report_11_types.py

On a machine that only has the exported dataset (`1_data_with_anomalies`, `2_labels`) and the repository:

    python 23a_rebuild_inputs_from_csv.py --dataset <dataset folder>
    python 23b_refit_sklearn_models.py random_forest extra_trees hist_gb mlp
    python 23_score_11_types.py --retune hist_gb,mlp
    python 24_benchmark_report_11_types.py

Step 23a loads the two saved `.joblib` files (pickles): run it only on a repository you trust. Needs `lightgbm`, `xgboost`,
`scikit-learn`, `pandas`, `pyarrow`, `matplotlib`, `reportlab`. The probabilities (`*_P_*.npy`, about 47 MB for the six models) are
not included.
