# EnergyMind v3 dataset - 13 houses, one transformer, one year, 14 anomaly types

Simulated Tunisian low-voltage network (SimBench LV1.101 rural grid, one 160 kVA 20/0.4 kV transformer), year 2018,
one row every 15 minutes (35,040 rows per house). Houses house_02, house_04, house_09, house_11 have rooftop PV + a LiFePO4 battery;
the other 9 houses are grid-only. 492 anomaly events of 14 types were injected; the method is described in
`EnergyMind_anomaly_injection_method.pdf`.

## Folders

| Folder / file | Content |
|---|---|
| `1_data_with_anomalies/houses/house_XX.csv` | what each smart meter (and inverter) reports, **with the injected anomalies**: this is the model input |
| `1_data_with_anomalies/transformer.csv` | transformer measurements (loading %, P, Q, LV voltage, power of the other feeders) |
| `2_labels/labels_train.csv`, `labels_validation.csv`, `labels_test.csv` | the true anomalies, one row per house and 15-min step |
| `2_labels/anomaly_events.csv` | the 492 injected events: type, houses, start, end, parameters, Tunisian cause, split |
| `2_labels/anomaly_types.csv` | the 14 types with their category and counts |
| `2_labels/split_calendar.csv` | which 14-day block belongs to train, validation or test |
| `3_clean_data_without_anomalies/` | the same houses and transformer **before** injection (reference, no anomaly) |

## Train / validation / test

The year is cut into 26 blocks of 14 days, assigned **before** the injection; every event lies fully inside one
block, so no event is shared between two splits.

| Split | Blocks | House-steps | Anomalous steps | Events |
|---|---|---|---|---|
| train | 0, 1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 15, 17, 18, 20, 21, 23, 25 | 315,744 | 72,647 | 334 |
| validation | 6, 12, 19, 24 | 69,888 | 16,024 | 79 |
| test | 3, 9, 16, 22 | 69,888 | 14,816 | 79 |

The house and transformer files are **not** cut by split: they cover the whole year, because the features need the
previous 28 days of each house (its own usual level). Use the label files to know which rows are train,
validation or test (column `split`), and compute features on the full year before selecting the rows.

| Block | Split | From | To |
|---|---|---|---|
| 0 | train | 2018-01-01 | 2018-01-14 |
| 1 | train | 2018-01-15 | 2018-01-28 |
| 2 | train | 2018-01-29 | 2018-02-11 |
| 3 | test | 2018-02-12 | 2018-02-25 |
| 4 | train | 2018-02-26 | 2018-03-11 |
| 5 | train | 2018-03-12 | 2018-03-25 |
| 6 | val | 2018-03-26 | 2018-04-08 |
| 7 | train | 2018-04-09 | 2018-04-22 |
| 8 | train | 2018-04-23 | 2018-05-06 |
| 9 | test | 2018-05-07 | 2018-05-20 |
| 10 | train | 2018-05-21 | 2018-06-03 |
| 11 | train | 2018-06-04 | 2018-06-17 |
| 12 | val | 2018-06-18 | 2018-07-01 |
| 13 | train | 2018-07-02 | 2018-07-15 |
| 14 | train | 2018-07-16 | 2018-07-29 |
| 15 | train | 2018-07-30 | 2018-08-12 |
| 16 | test | 2018-08-13 | 2018-08-26 |
| 17 | train | 2018-08-27 | 2018-09-09 |
| 18 | train | 2018-09-10 | 2018-09-23 |
| 19 | val | 2018-09-24 | 2018-10-07 |
| 20 | train | 2018-10-08 | 2018-10-21 |
| 21 | train | 2018-10-22 | 2018-11-04 |
| 22 | test | 2018-11-05 | 2018-11-18 |
| 23 | train | 2018-11-19 | 2018-12-02 |
| 24 | val | 2018-12-03 | 2018-12-16 |
| 25 | train | 2018-12-17 | 2018-12-31 |

## Label files

| Column | Meaning |
|---|---|
| `timestamp`, `house_id` | the 15-min step and the house |
| `split`, `block` | train / val / test and the 14-day block |
| `anomalies` | `normal`, or the anomaly types active at that step (`a|b` when two at once) |
| `n_labels` | number of anomalies at that step (0, 1 or 2) |
| one column per type (0/1) | the 14 anomaly types |
| `event_id_1`, `event_id_2` | the event(s) of `anomaly_events.csv` behind the label (-1 = none) |

A step is labelled only where the anomaly is **visible** in the data (for example a current bias on a PV house only
while it imports from the grid). The full fault window of each event is in `anomaly_events.csv` (`start`, `end`).

## The 14 anomaly types

| Anomaly | Category | Houses | Events | Labelled steps |
|---|---|---|---|---|
| localized_grid_outage | real_grid_event | all houses | 58 | 915 |
| sustained_undervoltage | real_grid_event | all houses | 26 | 4,797 |
| transformer_overload | real_grid_event | all houses | 26 | 3,822 |
| battery_charge_failure | real_equipment_event | PV + battery houses | 32 | 1,683 |
| battery_discharge_failure | real_equipment_event | PV + battery houses | 30 | 449 |
| pv_partial_shading | real_equipment_event | PV + battery houses | 32 | 4,122 |
| meter_frozen | sensor_problem | all houses | 44 | 1,028 |
| meter_dropout | sensor_problem | all houses | 44 | 977 |
| meter_drift | sensor_problem | all houses | 30 | 14,357 |
| meter_noise | sensor_problem | all houses | 34 | 10,749 |
| meter_bias_current | sensor_problem | all houses | 34 | 19,975 |
| voltage_sensor_fault | sensor_problem | all houses | 34 | 17,354 |
| falsified_under_report | data_manipulation | all houses | 34 | 18,542 |
| falsified_replay | data_manipulation | all houses | 34 | 8,352 |

## House file columns

| Columns | Meaning | Unit |
|---|---|---|
| `U_1..3`, `I_1..3` | voltage and current per phase | V, A |
| `P_1..3`, `Q_1..3`, `S_1..3`, `PF_1..3` | active, reactive, apparent power and power factor per phase | W, var, VA, 0-1 |
| `P_TOT`, `Q_TOT`, `S_TOT`, `PF_TOT` | totals of the house (grid side) | W, var, VA, 0-1 |
| `app_<name>_W` | power of each appliance (simulation only: a real meter does not measure it) | W |
| `grid_available` | STEG grid present (1) or outage (0) | - |
| PV houses: `P_PV_W`, `E_PV_kWh`, `battery_*`, `inverter_status`, `inverter_ac_output_w`, `backup_*`, `transfer_switch_status`, `unmet_backup_demand_w` | solar production, battery, hybrid inverter | W, kWh, %, V, A |

Transformer: `transformer_loading_percent` (%), `transformer_P_kw`, `transformer_Q_kvar`, `transformer_U_pu`
(1.0 = 230.9 V), `other_feeders_P_kw` (customers outside the 13 houses).
Missing values (empty cells) are part of the anomalies (meter dropout).

## Use with the detector

The single-house XGBoost detector reads one house file and the transformer file directly:
```
python predict.py --house-file 1_data_with_anomalies/houses/house_04.csv --transformer-file 1_data_with_anomalies/transformer.csv --out result.csv
```
and its output can be compared with `2_labels/labels_test.csv` (rows of that house, `split = test`).
