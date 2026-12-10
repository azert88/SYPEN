# The reports for the final submission

Everything below is in this repository. Open the file; PDFs are rebuilt from the sources named in brackets.

## The three deliverables

| Report | File | Source |
|---|---|---|
| Architecture report (36 pages) | [EnergyMind_Architecture.pdf](architecture/EnergyMind_Architecture.pdf) | [EnergyMind_Architecture.html](architecture/EnergyMind_Architecture.html) |
| Model benchmark, 11 anomaly types | [EnergyMind_model_benchmark_final.pdf](ml/EnergyMind_model_benchmark_final.pdf) | `detector/training/scripts/15_final_benchmark.py`, `results/detector/` |
| **All models in one file** (8 pages: six models, then the improved XGBoost the platform runs) | [EnergyMind_model_benchmark_all_models.pdf](ml/EnergyMind_model_benchmark_all_models.pdf) | the two reports below, joined |
| Model comparison, six models, 11 anomaly types (6 pages) | [EnergyMind_model_benchmark.pdf](ml/EnergyMind_model_benchmark.pdf) | `ml-github-update/` (scripts 23, 24), `results_11_types.json` |
| LightGBM and XGBoost only, 11 anomaly types (6 pages) | [EnergyMind_model_benchmark_lightgbm_xgboost.pdf](ml/EnergyMind_model_benchmark_lightgbm_xgboost.pdf) | same scripts, `--models lightgbm,xgboost` |
| Research paper (7 pages) | [main.pdf](../paper/main.pdf) | [main.tex](../paper/main.tex), numbers in [NUMBERS.md](../paper/NUMBERS.md) |

## Code and data behind the ML results

- [detector/single_house_models/](../detector/single_house_models/README.md): the six single-house models (LightGBM and XGBoost saved, four others re-fitted), scripts, results, how to reproduce
- [detector/improve_xgb/](../detector/improve_xgb/JURY_NOTES.md): the improved XGBoost that the platform runs, how each change was kept or dropped, final test and caveats
- [detector/anomaly_injection/](../detector/anomaly_injection/README.md): how the anomalies were injected, the event catalogues, the v4 hard negatives and reference inputs

## Written reports (Markdown)

- [Workflow and escalation](report/workflow-and-escalation.md): one alarm from start to finish, who decides what, one live walk
- [Why XGBoost](report/why-xgboost.md): the six-model evidence, the five reasons, and what it does not show
- [Privacy and cryptography](report/privacy-and-cryptography.md): what is shared, what never leaves, k-anonymity, signing, sealing, the ledger, alerts, limits
- [Actions and value](report/actions-and-value.md): what a person can do, what it is worth, work orders
- [The client space](report/client-space.md): one house per key, alerts with the agent's diagnosis, requests, equipment, the weekly report, the authorisation
- [Vault roles and demo reset](report/vault-roles-and-demo-reset.md): database roles, key mismatch, restoring the demo
- [Bring your own data](report/bring-your-own-data.md): load your own readings and run the workflow

## Data and model background

- [Anomaly injection method (PDF)](ml/EnergyMind_anomaly_injection_method.pdf) and [injection validation](ml/02_injection_validation.md)
- [Meters and data sources (PDF)](ml/EnergyMind_meters_and_data_sources.pdf)
- [Explainability](ml/explainability.md) and [leakage audit](ml/leakage_audit.md)
- [Dataset v3](ml/dataset_v3_README.md) and the [ML folder index](ml/README.md)
