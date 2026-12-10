# EnergyMind - improved single XGBoost detector

One XGBoost model (not one per family): for each 15-minute step of one house, it outputs the probability of each of
the 14 anomaly types and an alarm per type. The 4 competition families are only a grouping of these 14 outputs.

Input: one house's meter + the transformer meter + the two reference inputs (second meter, roof sensor) - the same
single-house input as v4. Output labels: the same 14 names and order as v3 / v4.

## What is here
- `improve_xgb/models/final.joblib` - the model, its 148 column names, 14 thresholds, optional review band.
- `improve_xgb/deliverable/energymind_xgb.py` - `Detector` class + command line for manual tests.
- `improve_xgb/deliverable/README_TEAMMATE.md` - how to use it and the step-by-step manual tests.
- `improve_xgb/scripts/` - feature code and the experiment steps 00-09 that produced the model.
- `improve_xgb/reports/` - protocol, step table, logs. `RESULTS_validation.md` - the numbers (validation only).

## What is NOT here (too large / not mine to publish)
The injected data and reference inputs of v4: `energymind_v4/data/02_injected` and `energymind_v4/data/05_references`.
Place `improve_xgb/` NEXT TO the `energymind_v4/` folder that holds them (the code reads them read-only through
`improve_xgb/scripts/common.py`), or edit the paths there.

## Quick start
```bash
pip install xgboost==3.2.0 scikit-learn pandas numpy joblib pyarrow
cd improve_xgb/deliverable
python energymind_xgb.py events --split test --n 5
python energymind_xgb.py check --event <event_id>
```

## Status
Validation only: see `RESULTS_validation.md`. The test blocks (3, 9, 16, 22) have not been read yet; the final test,
with confidence intervals, is `improve_xgb/scripts/06_final_test.py` (it refuses to run until `reports/READY_FOR_TEST` exists).
