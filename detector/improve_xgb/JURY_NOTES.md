# Improved XGBoost (final model): notes for the jury

This folder is the ML team's `improve_xgb` package (repository `ml-team/PES_PES`, commit `e14d3ea`), copied unchanged.
Its model is the detector the platform runs: [`detector/bundle_v4/`](../bundle_v4/README.md) holds the same weights exported to
`model.json`, so no pickle is loaded at run time. The ML team's own readme files are `README.md`, `RESULTS_validation.md`
and `deliverable/README_TEAMMATE.md`.

## Why XGBoost

Out of six models compared, XGBoost was kept for its precise alarms with few false alarms, exact SHAP explanations, a JSON export loaded with
no pickle, native handling of missing readings, and because this improvement work was done on it. It is not more accurate than LightGBM.
See [docs/report/why-xgboost.md](../../docs/report/why-xgboost.md).

## What was improved, and how it was decided

One XGBoost over the normal class and 14 anomaly modes, 148 causal features of one house (its meter, the transformer meter and the
two reference inputs). Each change was kept or dropped by rules written before the experiments, on **validation blocks only**
(6, 12, 19, 24):

| Step | Change | Validation macro F1 | False alarms / house-day | Kept |
|---|---|---|---|---|
| 0 | starting point: the v4 XGBoost | 0.631 | 0.929 | yes |
| 1 | duration and dynamics features (23 columns) | 0.642 | 0.804 | yes |
| 2 | plain cross-entropy, no class weights | 0.648 | 0.724 | yes |
| 2b | drop the two missing-data run-length columns | 0.658 | 0.930 | yes |
| 2 | focal loss, square-root weights | 0.596 / 0.643 | 1.073 / 0.784 | no |
| 3 | Optuna, 40 trials | 0.642 | 0.860 | no |
| 4 | temperature scaling | 0.659 | 0.945 | no |

Full table and logs: `RESULTS_validation.md`, `reports/steps.csv`.

## Final test (test blocks 3, 9, 16, 22, read once)

Computed by our scripts through the platform's own streaming runtime, in
[`results/detector/v4_test_merged.json`](../../results/detector/v4_test_merged.json); report:
[`EnergyMind_model_benchmark_final.pdf`](../../docs/ml/EnergyMind_model_benchmark_final.pdf). Eleven types, meter fault being
the type for drift, noise, current bias and voltage-sensor fault.

| | Value |
|---|---|
| Macro F1 (11 types) | 0.701 |
| Detection precision / recall / F1 | 0.789 / 0.845 / 0.816 |
| Event recall | 0.891 |
| False alarms per house-day | 0.894 |
| Meter fault P / R / F1 | 0.63 / 0.58 / 0.60 (24 of 24 events found) |
| Hard negatives that raise an alarm | 181 of 404 windows (45 %) |

## Read with care

- **Seed noise.** The same configuration retrained with three seeds gives validation macro F1 from 0.636 to 0.658 (spread 0.022), larger than
  the 0.003 noise margin used for the keep rule. The shipped model is the best seed, so its validation score is optimistic, and a
  gain of about 0.01 per step is of the same size as this noise. The false-alarm reductions are more reliable than the macro-F1 gains.
- **Hard negatives are the weak point.** 45 % of the 404 normal-but-confusable windows (cloud passage, voltage dips, heavy load
  days, comms maintenance, meter exchange) raise an alarm. This is why the platform does not act on a detection alone: the agent
  checks the evidence and a person approves any action.
- **Lower than the single-house benchmark above it.** 0.70 here against 0.81 for the six models on dataset v3, because v4
  adds hard negatives and the benchmark averages differently. The two numbers are not comparable.
- Simulated feeder with injected anomalies, not field performance; some types have only 4 to 8 test events.

## Reproduce

The injected data and reference inputs of v4 are not in this repository (`README.md` explains where the code expects them).
With them: `cd deliverable`, then `python energymind_xgb.py events --split test --n 5`. In this repository the numbers above
come from `python -m energymind_services.benchmark.detector_eval --merge` and are pinned by `services/tests/test_v4_bundle.py`.
