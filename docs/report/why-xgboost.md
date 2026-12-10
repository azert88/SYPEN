# Why the platform runs XGBoost

We benchmarked six supervised models on the same data, features, splits and thresholds rule: LightGBM, XGBoost, Random Forest,
HistGradientBoosting, an MLP and Extra Trees. The platform runs **XGBoost**. This page gives the reasons and says how strong each one is.

## The evidence (test blocks 3, 9, 16, 22; 11 anomaly types)

| Model | Macro F1 | Alarm precision | Alarm recall | False alarms per house-day |
|---|---|---|---|---|
| LightGBM | 0.813 | 0.975 | 0.520 | **0.150** |
| **XGBoost** | 0.813 | **0.980** | 0.522 | 0.158 |
| Random Forest | **0.820** | 0.958 | 0.541 | 0.231 |
| HistGradientBoosting* | 0.815 | 0.969 | 0.527 | 0.177 |
| MLP* | 0.800 | 0.947 | 0.539 | 0.299 |
| Extra Trees | 0.792 | 0.924 | 0.511 | 0.467 |

\* re-fitted, thresholds re-tuned on validation. Source: [`results_11_types.json`](../../detector/single_house_models/models/single_house/results_11_types.json),
[EnergyMind_model_benchmark.pdf](../ml/EnergyMind_model_benchmark.pdf).

## Why XGBoost

1. **Accurate enough, and with few false alarms.** The six models are within 0.03 macro F1 of each other (0.792 to 0.820).
   Every alarm starts an investigation and may reach a person, so false alarms cost more than a point of macro F1. XGBoost raises
   0.158 per house-day, against 0.231 for Random Forest, 0.299 for the MLP and 0.467 for Extra Trees.
2. **The most precise alarms.** Alarm precision is 0.980, the highest of the six, by a small margin over LightGBM (0.975).
3. **Exact explanations.** Tree ensembles give exact SHAP values, so every alarm carries the features behind it. The agent and the
   operator read them. The MLP could only be explained approximately.
4. **No pickle at run time.** XGBoost saves its trees as a JSON file. The platform loads `detector/bundle_v4/model/model.json`
   and never unpickles a file, which matters for a service that other sites will also run. The scikit-learn models would need a pickle.
5. **Gaps handled natively.** Meter dropouts leave missing readings. XGBoost sends a missing value down a learned branch, with no
   imputation that could hide the dropout itself.
6. **Improved and tested in depth.** The ML team's improvement work was done on XGBoost, with the rules fixed before the
   experiments (duration features, plain cross-entropy, validation macro F1 0.631 to 0.658). See
   [`detector/improve_xgb/JURY_NOTES.md`](../../detector/improve_xgb/JURY_NOTES.md). The platform's features, bundle and
   leakage audit are built and tested on this model.

## What this does not show

- **XGBoost is not better than LightGBM.** Their test macro F1 is the same (0.813), and on validation LightGBM is slightly ahead
  (0.831 against 0.820). The gap is smaller than the seed-to-seed spread we measured for XGBoost (about 0.02). LightGBM would have
  been a defensible choice too. We took XGBoost for the precision, the export format and the improvement work above.
- **Random Forest has the highest macro F1** (0.820), but 0.007 higher is within noise and it costs 46 % more false alarms.
- Some types have only 4 to 8 test events, so small gaps between models cannot be called real.
- The numbers are from a simulated feeder with injected anomalies, not field data.
- The improved XGBoost that runs in the platform was scored on dataset v4, which adds hard negatives: macro F1 0.70. That number is
  not comparable with the 0.81 above, which is on dataset v3.
