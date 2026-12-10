# EnergyMind detector (Goal 1) - hand-over for the agent layer

Trained 3-class LightGBM detector + probability calibrator. It scores one (house, 15-min timestamp) row and says:
`normal`, `measurement_problem`, `physical_event`, or `unresolved` (abstention), with a calibrated confidence.

## Setup
    pip install -r requirements.txt        # versions are pinned: the calibrator.joblib depends on them (Python 3.11+)

## Run
    python predict.py examples/sample_inputs.csv [out.csv]      # readable table
    python to_verdict.py examples/sample_inputs.csv verdicts.json [--tz UTC|+01:00] [--top-features]   # VerdictV1 JSON list (contract section A); --top-features adds SHAP top-5
    python explain.py examples/sample_inputs.csv artifacts.json [--methods shap,lime] [--topk 10] [--rows 0,5]   # ExplanationArtifact JSON (contract section B)
    python explain.py --global input.parquet outdir      # global SHAP importance (csv + png)

Input: CSV/parquet, one row per house and 15-min timestamp, with the 86 feature columns of `feature_columns.json`
(extra columns such as timestamp / house_id are ignored; NaN allowed). Rolling features (e.g. `P_resid_rel_mean_8`,
`..._trend_96`) are computed upstream: a live window needs enough history before it can be scored.

## Files
| file | role |
|---|---|
| `models/lgbm_3class.txt` | LightGBM booster (raw 3-class scores) |
| `models/calibrator.joblib` | dict `cal` (calibrator), `cols` (the 86 feature names, in order), `classes` |
| `predict.py` | scoring + abstention rule, prints table |
| `to_verdict.py` | same scoring, emits `VerdictV1` JSON |
| `explain.py` | explanation worker: SHAP + LIME -> `ExplanationArtifact` (contract B) |
| `models/background_train_sample.parquet` | 1500 unlabeled training rows: background/statistics for LIME (features only, no labels) |
| `explanations/` | global SHAP importance (csv + png) on 2000 test rows |
| `examples/sample_explanations.json` | example artifacts (SHAP + LIME) for 5 rows |
| `feature_columns.json` | feature list / groups |
| `examples/sample_inputs.csv` | 35 real test rows (no labels) to check your setup |
| `examples/sample_verdicts.json` | expected `to_verdict.py` output for them |
| `test_report.txt`, `score_table.md`, `sample_test_results.txt` | measured performance |

## What the output means (matches TEAM_CONTRACTS 3.A)
* `probs = [p_normal, p_measurement, p_physical]`, calibrated, sum to 1.
* `label = unresolved` when max prob < 0.55 or top-2 margin < 0.15. Then `confidence = max(probs)`; otherwise `confidence = probs[label]`.
* Confidence is copied by the agent, never recomputed.

## Performance (held-out Nov-Dec 2018, 76,119 rows, 2.29% anomalies)
accuracy 0.999; measurement_problem P 0.994 / R 0.950 / F1 0.971; physical_event 1.000 / 1.000 / 1.000;
PR-AUC any-anomaly 0.981; ECE 0.0014. Weak spot: `meter_drift` detected only 87.4% (missed drift looks "normal").
Sample of 200 (100 anomalies + 100 normals): 197/200 correct, all 3 errors are meter_drift -> normal.
Test houses: house_01..house_13 only, one season of data (see limits below).

## Known limits / to be completed (be aware)
* `to_verdict.py` fills only what the detector knows. **Left empty on purpose** (agent/team to fill or confirm):
  `channels`, `hypotheses`, `missing`, `physics_checks`, `evidence_ids`, `topology_snapshot_id`; `novel_regime = null`
  (unknown, so the policy treats it as True = human review); `model_run_id = "run-1"`.
  `incident_id` / `window_id` are generated from house + time; the incident coordinator may replace them.
* Timestamps in the data are naive: they are tagged with `--tz` (default UTC). Confirm the real timezone (Africa/Tunis?)
  or send `source_tz` in `POST /v1/verdicts`.
* Not yet checked with `python -m energymind_contracts.check VerdictV1 ...` (package was not available to the author):
  please run it on `examples/sample_verdicts.json` first.
* Model is being optimised: the model files and metrics may be updated; the input/output format will not change.
* Ground truth (labels, injector parameters) is deliberately NOT included (contract R10).

## Explanations (SHAP + LIME) - how to read them
* One `ExplanationArtifact` per row and method; `incident_id`, `node_id`, `model_run_id` and `input_hash` match the verdict
  (`input_hash` == the verdict's `content_hash`), so join on them. Run it asynchronously after the verdict: detection never waits (contract 3.B).
* Explained target = the class the detector chose (for `unresolved`: the most probable class, written in `target`).
* **SHAP** (TreeSHAP, exact): contributions are signed log-odds of the raw LightGBM, relative to the training cover (`background`).
  `fidelity` = additivity check (~1.0). `stability` = top-10 overlap when the input is perturbed by 1% noise (typically 0.5-0.9).
* **LIME** (regression on the calibrated log-odds, kernel width 1.5): features are readable rules, e.g. `P_TOT <= -684.13`.
  `fidelity` = local R2 of the linear surrogate, honestly low-to-medium (0.1-0.6) because the model is step-like;
  `stability` = top-10 overlap over 3 random seeds (0.3-0.6). Use SHAP as the main attribution and LIME as a readable rule view;
  the agent/UI should show `fidelity`/`stability` next to the explanation (they are `null`-able and never a confidence).
* NaN: LightGBM handles NaN natively, SHAP is exact; LIME needs median-imputed values (stated in `limits`).
* Physics-rule explanations (`method = physics_rules`, to be listed first per report 7.3) are NOT included: they belong to the feeder/physics owner.
* An attribution is not proof of a physical cause. Global view (`explanations/shap_global_importance.png`): the top drivers are
  `P_residual_rel`, `network_U_pu_min`, `P_resid_rel_mean_8`, `U_mean`; battery features (`battery_soc_percent`, `charge_deficit_w`)
  dominate on the battery-related physical events of the sample (worth a review for dataset artefacts).
