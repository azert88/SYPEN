# Test scores (Nov-Dec 2018, natural distribution, n=76,119, 2.29% anomalies)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| normal | 0.999 | 1.000 | 1.000 | 74,375 |
| measurement_problem | 0.994 | 0.950 | 0.971 | 1,165 |
| physical_event | 1.000 | 1.000 | 1.000 | 579 |
| **accuracy** | | | **0.999** | 76,119 |
| macro avg | 0.998 | 0.983 | 0.990 | |

Confusion matrix (rows = truth, cols = predicted normal / measurement / physical)

| truth \ pred | normal | measurement | physical |
|---|---|---|---|
| normal | 74,368 | 7 | 0 |
| measurement | 58 | 1,107 | 0 |
| physical | 0 | 0 | 579 |

Other: PR-AUC measurement 0.970, physical 1.000, any-anomaly 0.981; log-loss 0.0060; calibration error (ECE) 0.0014.

Detection rate per anomaly type (predicted != normal)

| Anomaly type | Detected |
|---|---|
| battery_charge_failure | 100.0% |
| battery_discharge_failure | 100.0% |
| localized_grid_outage | 100.0% |
| meter_bias | 99.8% |
| meter_dropout | 100.0% |
| meter_frozen | 98.9% |
| meter_drift | **87.4%** |
| pv_partial_shading | 100.0% |
| sustained_undervoltage | 100.0% |
| transformer_overload | 100.0% |
| normal (false alarm rate) | 0.0% |
