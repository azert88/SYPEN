"""Every number the paper states, with the file it comes from.

Run from the repository root:  python paper/check_numbers.py
It re-reads each source file, checks the value, and rewrites paper/NUMBERS.md.
A number that is in the paper but not in this table is a number nobody verified.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = lambda f: json.loads((ROOT / f).read_text(encoding="utf-8"))


def csv_row(f, key_col, key):
    with open(ROOT / f, newline="", encoding="utf-8") as h:
        for r in csv.DictReader(h):
            if r[key_col] == key:
                return r
    raise KeyError(key)


def second_meter(incident, outcome):
    rows = [r for r in J("results/services/check_power_v4.json")["rows"]
            if r["check"] == "check_meter_agreement" and r["incident"] == incident]
    return rows[0]["outcomes"].get(outcome, 0)


def git_json(rev, f):
    import subprocess
    out = subprocess.run(["git", "show", f"{rev}:{f}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return json.loads(out)


def md_has(f, pattern):
    return bool(re.search(pattern, (ROOT / f).read_text(encoding="utf-8")))


V3, V4 = "results/detector/v3_test.json", "results/detector/v4_test.json"
BC, AG = "results/agent/belief_calibration.json", "results/agent/ml_impact_agent.json"
EV = "results/agent/agent_eval.json"
BM = "docs/ml/baselines.csv"
CP = "results/services/check_power_v4.json"

# key: (source, getter, expected, tolerance, what the paper says with it)
N = {
    # --- the detector on v3 and v4 (same four test blocks, 13 houses, 69,888 steps)
    "v3_macro_f1_14": (V3, lambda: J(V3)["macro_f1_all_types"], 0.7296, 5e-4, "v3 macro F1 over all 14 types"),
    "v3_macro_f1_detected": (V3, lambda: J(V3)["macro_f1"], 0.9286, 5e-4, "v3 macro F1 over the types the model detects (not used for comparison)"),
    "v3_alarm_precision": (V3, lambda: J(V3)["detect"]["precision"], 0.98, 5e-3, "v3 step-level alarm precision"),
    "v3_alarm_recall": (V3, lambda: J(V3)["detect"]["recall"], 0.5217, 5e-4, "v3 step-level alarm recall"),
    "v3_event_precision": (V3, lambda: J(V3)["event_precision_macro"], 0.8267, 5e-4, "v3 event precision"),
    "v3_event_recall": (V3, lambda: J(V3)["event_recall_macro"], 0.9705, 5e-4, "v3 event recall"),
    "v3_false_alarms_hd": (V3, lambda: J(V3)["false_alarms_per_house_day"], 0.1401, 5e-4, "v3 false alarms per house-day"),
    "test_steps": (V4, lambda: J(V4)["steps"], 69888, 0, "steps in the four test blocks"),
    "test_house_days": (V4, lambda: J(V4)["house_days"], 728, 0, "house-days in the four test blocks"),
    "v4_macro_f1_14": (V4, lambda: J(V4)["macro_f1"], 0.6662, 5e-4, "v4 macro F1 over 14 types"),
    "v4_alarm_precision": (V4, lambda: J(V4)["detect"]["precision"], 0.7895, 5e-4, "v4 step-level alarm precision"),
    "v4_alarm_recall": (V4, lambda: J(V4)["detect"]["recall"], 0.8449, 5e-4, "v4 step-level alarm recall"),
    "v4_alarm_f1": (V4, lambda: J(V4)["detect"]["f1"], 0.8162, 5e-4, "v4 step-level alarm F1"),
    "v4_event_precision": (V4, lambda: J(V4)["event_precision_macro"], 0.4462, 5e-4, "v4 event precision"),
    "v4_event_recall": (V4, lambda: J(V4)["event_recall_macro"], 0.8667, 5e-4, "v4 events found"),
    "v4_false_alarms_hd": (V4, lambda: J(V4)["false_alarms_per_house_day"], 0.8942, 5e-4, "v4 false alarms per house-day"),
    "v4_hn_windows": (V4, lambda: J(V4)["hard_negatives"]["windows"], 404, 0, "hard-negative windows in the test blocks"),
    "v4_hn_alarmed": (V4, lambda: J(V4)["hard_negatives"]["alarmed"], 181, 0, "hard-negative windows the detector alarmed on"),
    "v4_hn_share": (V4, lambda: J(V4)["hard_negatives"]["alarmed_share"], 0.448, 5e-4, "share of hard negatives alarmed"),
    "v4_f1_outage": (V4, lambda: J(V4)["per_type"]["localized_grid_outage"]["f1"], 1.0, 5e-3, "outage F1"),
    "v4_f1_replay": (V4, lambda: J(V4)["per_type"]["falsified_replay"]["f1"], 0.99, 5e-3, "replay F1"),
    "v4_f1_frozen": (V4, lambda: J(V4)["per_type"]["meter_frozen"]["f1"], 0.49, 5e-3, "frozen meter F1"),
    "v4_f1_drift": (V4, lambda: J(V4)["per_type"]["meter_drift"]["f1"], 0.35, 5e-3, "drift F1"),
    "v4_f1_bias": (V4, lambda: J(V4)["per_type"]["meter_bias_current"]["f1"], 0.28, 5e-3, "current bias F1"),
    "v4_f1_discharge": (V4, lambda: J(V4)["per_type"]["battery_discharge_failure"]["f1"], 0.20, 5e-3, "battery discharge failure F1"),
    "v4_leak_suspect": ("detector/bundle_v4/leakage_audit.json", lambda: J("detector/bundle_v4/leakage_audit.json")["suspect"], 0, 0, "suspect features in the v4 audit"),
    "v4_leak_expected": ("detector/bundle_v4/leakage_audit.json", lambda: J("detector/bundle_v4/leakage_audit.json")["expected"], 55, 0, "expected (by definition) flagged pairs in the v4 audit"),
    # --- the model benchmark on v3 (docs/ml)
    "bm_xgb_macro_f1": (BM, lambda: float(csv_row(BM, "", "supervised_xgboost")["detect_f1"]), 0.6809, 5e-4, "XGBoost alarm F1 in the v3 benchmark"),
    "bm_xgb_fa": (BM, lambda: float(csv_row(BM, "", "supervised_xgboost")["false_alarms_per_house_day"]), 0.158, 5e-4, "XGBoost false alarms per house-day (benchmark)"),
    "bm_rf_f1": (BM, lambda: float(csv_row(BM, "", "supervised_random_forest")["detect_f1"]), 0.692, 5e-4, "random forest alarm F1 (highest of the six)"),
    "bm_rf_fa": (BM, lambda: float(csv_row(BM, "", "supervised_random_forest")["false_alarms_per_house_day"]), 0.231, 5e-4, "random forest false alarms per house-day"),
    "bm_lgbm_fa": (BM, lambda: float(csv_row(BM, "", "supervised_lightgbm")["false_alarms_per_house_day"]), 0.150, 5e-4, "LightGBM false alarms per house-day"),
    "bm_et_fa": (BM, lambda: float(csv_row(BM, "", "supervised_extra_trees")["false_alarms_per_house_day"]), 0.467, 5e-4, "extra trees false alarms per house-day"),
    "bm_xgb_precision_top": (BM, lambda: max(("supervised_xgboost", "supervised_lightgbm", "supervised_random_forest", "supervised_hist_gb", "supervised_mlp", "supervised_extra_trees"), key=lambda k: float(csv_row(BM, "", k)["detect_precision"])) == "supervised_xgboost", True, 0, "XGBoost has the highest alarm precision of the six"),
    "bm_stat_fa": (BM, lambda: float(csv_row(BM, "", "statistical")["false_alarms_per_house_day"]), 2.8736, 5e-4, "statistical baseline false alarms per house-day"),
    "bm_iforest_fa": (BM, lambda: float(csv_row(BM, "", "isolation_forest")["false_alarms_per_house_day"]), 3.7294, 5e-4, "isolation forest false alarms per house-day"),
    "bm_ocsvm_fa": (BM, lambda: float(csv_row(BM, "", "one_class_svm")["false_alarms_per_house_day"]), 0.3832, 5e-4, "one-class SVM false alarms per house-day"),
    "bm_ocsvm_f1": (BM, lambda: float(csv_row(BM, "", "one_class_svm")["detect_f1"]), 0.5112, 5e-4, "one-class SVM alarm F1"),
    "bm_stat_f1": (BM, lambda: float(csv_row(BM, "", "statistical")["detect_f1"]), 0.3047, 5e-4, "statistical baseline alarm F1"),
    "bm_iforest_f1": (BM, lambda: float(csv_row(BM, "", "isolation_forest")["detect_f1"]), 0.2939, 5e-4, "isolation forest alarm F1"),
    # --- explainability and leakage on the v3 model
    "xai_overlap": ("docs/ml/explainability.md", lambda: md_has("docs/ml/explainability.md", r"mean overlap \*\*2\.2 / 5\*\*"), True, 0, "SHAP/LIME top-5 overlap 2.2 of 5"),
    "xai_first": ("docs/ml/explainability.md", lambda: md_has("docs/ml/explainability.md", r"same first feature in \*\*50 %\*\*"), True, 0, "SHAP/LIME same first feature in 50 % of rows"),
    "v3_leak_removed": ("docs/ml/leakage_audit.md", lambda: md_has("docs/ml/leakage_audit.md", r"Features used by the models: 111") and md_has("docs/ml/leakage_audit.md", r"suspect: 0"), True, 0, "v3 audit: 111 features, 0 suspect"),
    # --- the second meter (v4 study on labelled events)
    "sm_tamper_disagree": (CP, lambda: second_meter("falsified_reporting", "meters_disagree"), 14, 0, "second meter disagreed on 14 tampering windows"),
    "sm_tamper_agree": (CP, lambda: second_meter("falsified_reporting", "meters_agree"), 4, 0, "and agreed on 4 (18 definite)"),
    "sm_frozen_disagree": (CP, lambda: second_meter("frozen_or_dropout", "meters_disagree"), 23, 0, "disagreed on 23 frozen or dropped-out windows"),
    "sm_frozen_agree": (CP, lambda: second_meter("frozen_or_dropout", "meters_agree"), 2, 0, "and agreed on 2 (25 definite)"),
    "sm_outage_disagree": (CP, lambda: second_meter("outage", "meters_disagree"), 0, 0, "never disagreed under an outage"),
    "sm_outage_agree": (CP, lambda: second_meter("outage", "meters_agree"), 48, 0, "outage windows where the meters agreed"),
    "sm_none_disagree": (CP, lambda: second_meter("none:p", "meters_disagree"), 33, 0, "disagreed on 33 definite no-fault windows"),
    "sm_none_agree": (CP, lambda: second_meter("none:p", "meters_agree"), 306, 0, "and agreed on 306 (339 definite)"),
    # --- the agent versus the rule baseline
    "se_scenarios": (EV, lambda: J(EV)["scenarios"], 324, 0, "stand-in detector scenarios"),
    "se_none_misrepairs": (EV, lambda: J(EV)["all"]["none"]["auto_misrepairs"], 24, 0, "wrong automatic repairs with no evidence layer"),
    "se_rules_misrepairs": (EV, lambda: J(EV)["all"]["rules"]["auto_misrepairs"], 0, 0, "wrong automatic repairs with the evidence layer"),
    "se_none_human": (EV, lambda: J(EV)["all"]["none"]["human_load"], 0.6667, 5e-4, "share sent to a person without the layer"),
    "se_rules_human": (EV, lambda: J(EV)["all"]["rules"]["human_load"], 0.9352, 5e-4, "share sent to a person with the layer"),
    "ag_events": (AG, lambda: J(AG)["summary"]["agent"]["events"], 5, 0, "LLM agent investigated 5 events on v3"),
    "ag_real": (AG, lambda: J(AG)["summary"]["agent"]["events_with_a_real_anomaly"], 3, 0, "of which 3 real anomalies"),
    "ag_wrong": (AG, lambda: J(AG)["summary"]["agent"]["wrong_repairs"], 0, 0, "agent wrong repairs"),
    "ag_p1_verdicts": (AG, lambda: J(AG)["summary"]["phase1"]["events"], 8, 0, "verdicts the Phase 1 rule acted on"),
    "ag_p1_wrong": (AG, lambda: J(AG)["summary"]["phase1"]["wrong_repairs"], 1, 0, "Phase 1 rule wrong repairs"),
    "ag_supported": (AG, lambda: J(AG)["summary"]["agent"]["true_cause_supported"], 0.667, 5e-4, "true cause backed by evidence (2 of 3 real events)"),
    "ag_kept": (AG, lambda: J(AG)["summary"]["agent"]["true_family_kept"], 1.0, 0, "true cause family kept open in every event"),
    "ag_ruled_out": (AG, lambda: J(AG)["summary"]["agent"]["true_cause_ruled_out"], 0, 0, "true cause never ruled out"),
    "ag_unavailable": (AG, lambda: J(AG)["summary"]["agent"]["agent_unavailable"], 1, 0, "one of five cases the agent could not conclude (quota)"),
    "ag_latency_p50": (AG, lambda: J(AG)["summary"]["agent"]["latency_p50_s"], 509.0, 0.5, "median seconds per investigation, free tier"),
    "ag_latency_p95": (AG, lambda: J(AG)["summary"]["agent"]["latency_p95_s"], 616.0, 0.5, "95th percentile seconds"),
    "ag_calls_p50": (AG, lambda: J(AG)["summary"]["agent"]["llm_calls_p50"], 8.5, 0, "median model calls"),
    "d1_p1_verdicts": ("results/services/ml_impact.json", lambda: J("results/services/ml_impact.json")["summary"]["phase1"]["events"], 217, 0, "dataset-1, LLM off: verdicts the rule acted on"),
    "d1_p1_wrong": ("results/services/ml_impact.json", lambda: J("results/services/ml_impact.json")["summary"]["phase1"]["wrong_repairs"], 4, 0, "dataset-1: rule wrong repairs"),
    "d1_ag_events": ("results/services/ml_impact.json", lambda: J("results/services/ml_impact.json")["summary"]["agent"]["events"], 72, 0, "dataset-1: events the agent (rules, no LLM) handled"),
    "d1_ag_wrong": ("results/services/ml_impact.json", lambda: J("results/services/ml_impact.json")["summary"]["agent"]["wrong_repairs"], 0, 0, "dataset-1: agent wrong repairs"),
    # --- weighing the evidence (RQ3)
    "bc_held_out": (BC, lambda: J(BC)["held_out_events"], 415, 0, "held-out events for the close threshold"),
    "bc_study": (BC, lambda: J(BC)["study_events"], 1609, 0, "events behind the measured likelihoods"),
    "bc_limit": (BC, lambda: J(BC)["limit"], 0.1, 0, "tolerated share of wrong closures"),
    "bc_close_min": (BC, lambda: J(BC)["close_min"], 1.0, 0, "close threshold on v4 (nothing closes)"),
    "bc_099_closed": (BC, lambda: J(BC)["by_threshold"]["0.99"]["closed"], 14, 0, "closures at 0.99"),
    "bc_099_wrong": (BC, lambda: J(BC)["by_threshold"]["0.99"]["wrong"], 6, 0, "wrong closures at 0.99"),
    "bc_08_closed": (BC, lambda: J(BC)["by_threshold"]["0.8"]["closed"], 16, 0, "closures at 0.8"),
    "bc_08_wrong": (BC, lambda: J(BC)["by_threshold"]["0.8"]["wrong"], 6, 0, "wrong closures at 0.8"),
    # --- the same weighing measured on v3 (git history: commit b1e6a14, 28 Nov), and the first v4 measure (020e43d, 30 Nov)
    "bc3_held_out": ("git b1e6a14", lambda: git_json("b1e6a14", BC)["held_out_events"], 191, 0, "v3: held-out events for the close threshold"),
    "bc3_close_min": ("git b1e6a14", lambda: git_json("b1e6a14", BC)["close_min"], 0.99, 0, "v3: close threshold"),
    "bc3_closed": ("git b1e6a14", lambda: git_json("b1e6a14", BC)["by_threshold"]["0.99"]["closed"], 21, 0, "v3: closures at 0.99"),
    "bc3_wrong": ("git b1e6a14", lambda: git_json("b1e6a14", BC)["by_threshold"]["0.99"]["wrong"], 0, 0, "v3: wrong closures at 0.99"),
    "bc4a_closed": ("git 020e43d", lambda: git_json("020e43d", BC)["by_threshold"]["0.99"]["closed"], 15, 0, "first v4 measure: closures at 0.99"),
    "bc4a_wrong": ("git 020e43d", lambda: git_json("020e43d", BC)["by_threshold"]["0.99"]["wrong"], 6, 0, "first v4 measure: wrong closures at 0.99"),
    # --- the model files, the first detector, and the recorded live run
    "v4_features": ("detector/bundle_v4/model/model_config.json", lambda: len(J("detector/bundle_v4/model/model_config.json")["features"]), 148, 0, "features of the v4 model"),
    "v4_classes": ("detector/bundle_v4/model/model_config.json", lambda: J("detector/bundle_v4/model/model_config.json")["n_classes"], 15, 0, "v4 classes: normal plus 14 types"),
    "leak_v3_pairs": ("docs/ml/leakage_audit.md", lambda: md_has("docs/ml/leakage_audit.md", r"Flagged: 59 .*expected: 58"), True, 0, "v3 audit: 59 flagged pairs, 58 expected"),
    "shap_additive": ("docs/ml/explainability.md", lambda: md_has("docs/ml/explainability.md", r"4\.2e-07"), True, 0, "SHAP contributions add up to the model output (4.2e-07)"),
    "lgbm_first": ("detector/legacy_lgbm/score_table.md", lambda: md_has("detector/legacy_lgbm/score_table.md", r"macro avg \| 0\.998 \| 0\.983 \| 0\.990") and md_has("detector/legacy_lgbm/score_table.md", r"2\.29% anomalies"), True, 0, "first detector: 0.99 macro F1 at 2.29 % anomalies"),
    "live_median": ("docs/report/workflow-and-escalation.md", lambda: md_has("docs/report/workflow-and-escalation.md", r"Median time from alarm to the agent's decision \| 30 s") and md_has("docs/report/workflow-and-escalation.md", r"Cases settled \| 5") and md_has("docs/report/workflow-and-escalation.md", r"Closed by the agent alone \| 0"), True, 0, "live run on v3: 5 cases, median 30 s, 0 closed alone"),
    # --- cost
    "cost_tokens_p50": ("results/agent/running_cost.json", lambda: J("results/agent/running_cost.json")["tokens_p50"], 33362.5, 0.5, "median tokens per investigation"),
    "cost_calls_p50": ("results/agent/running_cost.json", lambda: J("results/agent/running_cost.json")["calls_p50"], 8.0, 0, "median calls per investigation"),
    "cost_tpd": ("results/agent/running_cost.json", lambda: J("results/agent/running_cost.json")["limits"]["tokens_per_day"], 200000, 0, "free tier tokens a day"),
    "cost_runs": ("results/agent/running_cost.json", lambda: J("results/agent/running_cost.json")["investigations"], 4, 0, "investigations behind the cost figures"),
}


# --- the 11 reported anomaly types and what came after v4
MG = "results/detector/v4_test_merged.json"
POL, KAN, SQL = "agent/configs/policy.yaml", "knowledge/energymind_knowledge/kanon.py", "scripts/db/noosphere.sql"
N.update({
    "mg_types": (MG, lambda: len(J(MG)["per_type"]), 11, 0, "anomaly types reported"),
    "mg_macro_f1_11": (MG, lambda: J(MG)["macro_f1"], 0.7011, 5e-4, "macro F1 over the 11 reported types"),
    "mg_before_macro_f1": (MG, lambda: J(MG)["before"]["macro_f1"], 0.6662, 5e-4, "macro F1 over all classes scored one by one"),
    "mg_sf_precision": (MG, lambda: J(MG)["per_type"]["sensor_fault"]["precision"], 0.6256, 5e-4, "meter fault precision"),
    "mg_sf_recall": (MG, lambda: J(MG)["per_type"]["sensor_fault"]["recall"], 0.582, 5e-4, "meter fault recall"),
    "mg_sf_f1": (MG, lambda: J(MG)["per_type"]["sensor_fault"]["f1"], 0.603, 5e-4, "meter fault F1"),
    "mg_sf_events": (MG, lambda: J(MG)["per_type"]["sensor_fault"]["events"], 24, 0, "meter fault events in the test blocks"),
    "mg_sf_found": (MG, lambda: J(MG)["per_type"]["sensor_fault"]["events_found"], 24, 0, "meter fault events found"),
    "mg_before_found": (MG, lambda: sum(v["events_found"] for v in J(MG)["before"]["per_type"].values()), 20, 0, "events found by the four meter variants scored one by one (of 24)"),
    "mg_event_recall": (MG, lambda: J(MG)["event_recall_macro"], 0.8909, 5e-4, "events found (macro)"),
    "mg_event_precision": (MG, lambda: J(MG)["event_precision_macro"], 0.4685, 5e-4, "event precision"),
    "mg_hn_alarmed": (MG, lambda: J(MG)["hard_negatives"]["alarmed"], 181, 0, "hard negatives alarmed"),
    "mg_false_alarms": (MG, lambda: J(MG)["false_alarms_per_house_day"], 0.8942, 5e-4, "false alarms per house-day"),
    "mg_precision_unchanged": (MG, lambda: J(MG)["detect"]["precision"], J(V4)["detect"]["precision"], 1e-12, "alarm precision identical before and after"),
    "mg_differs_steps": (MG, lambda: J(MG)["or_of_thresholds_differs_steps"]["sensor_fault"], 15, 0, "steps where the listed flags differ from the OR of the four thresholds"),
    "mg_f1_discharge": (MG, lambda: J(MG)["per_type"]["battery_discharge_failure"]["f1"], 0.2, 5e-3, "battery discharge failure F1 (unchanged)"),
    "mg_f1_frozen": (MG, lambda: J(MG)["per_type"]["meter_frozen"]["f1"], 0.49, 5e-3, "frozen meter F1 (unchanged)"),
    "mg_f1_replay": (MG, lambda: J(MG)["per_type"]["falsified_replay"]["f1"], 0.99, 5e-3, "replay F1 (unchanged)"),
    "policy_version": (POL, lambda: md_has(POL, r'version: "policy-1\.5"'), True, 0, "policy version policy-1.5"),
    "policy_new_human_actions": (POL, lambda: sum(bool(re.search(rf"{a}:\s+\{{authority: human", (ROOT / POL).read_text(encoding="utf-8"))) for a in ("dispatch_crew", "notify_customers", "billing_review", "security_check", "relief_plan", "remote_meter_restart")), 6, 0, "six new actions, all of human authority"),
    "value_ranked_max": ("docs/report/actions-and-value.md", lambda: md_has("docs/report/actions-and-value.md", r"up to four ranked actions"), True, 0, "a proposal carries up to four ranked actions"),
    "value_placeholders": ("agent/configs/value.yaml", lambda: len(re.findall(r"^    assumption: true", (ROOT / "agent/configs/value.yaml").read_text(encoding="utf-8"), re.M)), 5, 0, "money and weight parameters, all marked assumption: true"),
    "card_k": (KAN, lambda: md_has(KAN, r"DEFAULT_K = 3"), True, 0, "k-anonymity: at least 3 houses or sites"),
    "card_crypto": ("knowledge/energymind_knowledge/cardvault.py", lambda: all(md_has("knowledge/energymind_knowledge/cardvault.py", t) for t in ("Ed25519 signature", "AES-256-GCM", "X25519")), True, 0, "cards signed with Ed25519, sealed with AES-256-GCM, key wrapped with X25519"),
    "card_ledger_trigger": (SQL, lambda: md_has(SQL, r"CREATE OR REPLACE TRIGGER ledger_append_only BEFORE UPDATE OR DELETE ON noosphere\.ledger"), True, 0, "the database refuses UPDATE and DELETE on the ledger"),
    "card_approvers": ("knowledge/energymind_knowledge/vault.py", lambda: md_has("knowledge/energymind_knowledge/vault.py", r'APPROVER_ROLES = \("client", "operator"\)'), True, 0, "only a client or a STEG operator approves a card"),
    "tb_scenarios": ("services/energymind_services/data/testbed.py", lambda: len(re.findall(r'^    Spec\("S\d"', (ROOT / "services/energymind_services/data/testbed.py").read_text(encoding="utf-8"), re.M)), 8, 0, "scenarios of the jury testbed"),
    "tb_min_gap_days": ("services/energymind_services/data/testbed.py", lambda: md_has("services/energymind_services/data/testbed.py", r"MIN_SCENARIO_GAP = pd.Timedelta\(days=4, hours=12\)"), True, 0, "testbed scenarios at least 4.5 days apart"),
    "tb_history_days": ("services/energymind_services/data/testbed.py", lambda: md_has("services/energymind_services/data/testbed.py", r"HISTORY_DAYS = 28"), True, 0, "28 days of history before each testbed block"),
    "tb_truth_role": ("scripts/db/testbed.sql", lambda: md_has("scripts/db/testbed.sql", r"GRANT SELECT ON ALL TABLES IN SCHEMA testbed_truth TO em_inspector"), True, 0, "only em_inspector reads the testbed answer key"),
})


HN = {"hn_holiday_absence": (4, 2), "hn_appliance_failure": (4, 4), "hn_new_appliance": (4, 3), "hn_cloud_passage": (96, 17),
      "hn_voltage_dip_ok": (65, 57), "hn_voltage_transient": (91, 33), "hn_heavy_load_day": (65, 23),
      "hn_overload_transient": (65, 33), "hn_comms_maintenance": (6, 5), "hn_meter_exchange": (4, 4)}
for _k, (_w, _a) in HN.items():
    N[f"{_k}_windows"] = (V4, (lambda k=_k: J(V4)["hard_negatives"]["per_kind"][k]["windows"]), _w, 0, f"{_k}: windows")
    N[f"{_k}_alarmed"] = (V4, (lambda k=_k: J(V4)["hard_negatives"]["per_kind"][k]["alarmed"]), _a, 0, f"{_k}: alarmed")


def test_all_numbers_match():
    bad = []
    for key, (src, get, want, tol, _) in N.items():
        try:
            got = get()
        except Exception as e:  # a missing file or key is a failure, not a skip
            bad.append(f"{key}: {src}: {type(e).__name__}: {e}")
            continue
        ok = got == want if isinstance(want, bool) else abs(got - want) <= tol
        if not ok:
            bad.append(f"{key}: {src}: found {got!r}, paper says {want!r}")
    assert not bad, "\n".join(bad)


def write_table():
    lines = ["# Numbers in the paper and where they come from", "",
             "Generated by `paper/check_numbers.py`, which re-reads every file below and fails if a value differs.", "",
             "| Key | Value | Says | Source |", "|---|---|---|---|"]
    for key, (src, _, want, _, says) in N.items():
        lines.append(f"| `{key}` | {want} | {says} | `{src}` |")
    (ROOT / "paper" / "NUMBERS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        test_all_numbers_match()
    except AssertionError as e:
        print("MISMATCH:\n" + str(e))
        sys.exit(1)
    write_table()
    print(f"OK {len(N)} numbers verified; paper/NUMBERS.md written")
