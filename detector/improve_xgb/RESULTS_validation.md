# Validation results - improved single XGBoost (improve_xgb)

Every number below is read from `reports/steps.csv`, `reports/protocol.json` or the model bundle by `scripts/09_make_push_package.py`. **Validation blocks 6, 12, 19, 24 only. The test blocks 3, 9, 16, 22 have not been read.**

## Step-by-step table (validation)

| Step | Variant | Macro F1 | False alarms / house-day | Event recall | Kept |
|---|---|---|---|---|---|
| 0 | v4 XGBoost (as saved) | 0.6306 | 0.929 | 0.884 | yes |
| 0 | hand rules (reference) | 0.3529 | 0.451 | 0.534 | - |
| 1 | + duration/dynamics features (23 cols) | 0.6423 | 0.804 | 0.902 | yes |
| 2 | plain CE (no class weight) | 0.6476 | 0.724 | 0.874 | yes |
| 2 | sqrt of v4 weights | 0.6426 | 0.784 | 0.902 | tested, not kept |
| 2 | focal loss gamma=2 (+ v4 weights) | 0.5961 | 1.073 | 0.878 | tested, not kept |
| 2 | control: custom CE gamma=0 (+ v4 weights) | 0.6353 | 0.783 | 0.892 | - |
| 2 | 2b: without the 2 NaN-run-length columns | 0.6579 | 0.930 | 0.888 | yes |
| 3 | Optuna best feasible (trial 23 of 40) | 0.6424 | 0.860 | 0.871 | tested, not kept |
| 4 | temperature scaling (T=1.02) | 0.6593 | 0.945 | 0.888 | tested, not kept |
| 5 | control: without ref_meter_* + 3 named columns | 0.5856 | 0.688 | 0.774 | - |

## Rules fixed before the experiments

- Noise margin on macro F1: 0.0029 (seed spread of v4's configuration).
- False-alarm limit: 1.058 per house-day (worst of v4 and its seed retrainings).
- Retention rule: retained iff val FA/house-day <= limit AND (val macro F1 > best + eps, or |delta| <= eps and val FA/house-day lower than the current best)

## The model that is shipped

- One XGBoost, multi:softprob over normal + 14 types, 148 input columns (v4's 127 + duration features, minus 2 missing-data run-length columns), plain cross-entropy.
- Per-type thresholds tuned on validation. Validation macro F1 0.6579, false alarms 0.930 per house-day.
- Retained configuration: plain CE (no class weight) - NaN-run columns.

## Caveat: seed noise

The same configuration retrained with seeds 0, 1, 2 gives validation macro F1 0.6579, 0.6355, 0.6474 (spread 0.0223), which is larger than the noise margin above. The shipped model is seed 0, the highest of the three, so its validation score is optimistic. Gains of about 0.01 per step in the table are of the same size as this noise; the false-alarm reductions are more reliable than the macro-F1 gains.

## Tested and not kept

- Focal loss (above the false-alarm limit), Optuna 40 trials (best below the current model), temperature scaling (calibration error did not improve).
- Control ablation (no reference-meter columns): large drops on the meter/fraud types, as expected from the physics; a drop on voltage_sensor_fault is flagged as a possible shortcut, not proven.
