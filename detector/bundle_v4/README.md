# EnergyMind v4 detector bundle (the ML teammate's improve_xgb final model)

Why XGBoost, out of six models compared: [docs/report/why-xgboost.md](../../docs/report/why-xgboost.md).

One XGBoost (multi:softprob: normal + 14 anomaly types) over 148 causal features of ONE house: its meter, the
transformer meter and its two reference readings (a second, check meter; on PV houses a roof irradiance and
module-temperature sensor). Per-type thresholds were tuned on the validation blocks only; the test blocks 3, 9, 16 and
22 were never used. A step whose strongest type is within 25 % of its threshold is flagged `review`.

| File | Origin |
|---|---|
| `features_lib.py`, `dur_features.py` | the teammate's `improve_xgb/scripts`, unchanged except the import of `v4_common` |
| `v4_common.py` | the constants of their `common.py` that the features need |
| `v4_features.py` | their `Detector.featurize`: features_lib, then the duration features |
| `v4_predict.py` | their `Detector.predict_X` behind the interface the runtime calls (plus the v3 `combine` columns) |
| `v4_explain.py`, `labels.json` | the v3 bundle's SHAP/LIME and label texts (same 14 types) |
| `model/model.json`, `model/model_config.json` | exported from their `models/final.joblib` by `energymind_services.detector.v4_export` (no pickle at run time) |
| `model/lime_background.csv.gz` | 2000 feature rows of TRAIN blocks, for LIME |
| `leakage_audit.json` | `energymind_services.benchmark.leakage_gate` on the validation blocks |

Validation (theirs): macro F1 0.658, 0.93 false alarms per house-day, event recall 0.888.
`services/tests/test_v4_bundle.py` pins that the exported weights give their probabilities and that a window with 28
days of history gives the same scores as the whole year.
