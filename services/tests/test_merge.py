"""Four sensor types reported as one, `sensor_fault` (detector/merge.py): merged on the model's OUTPUT, the model itself
untouched, scored with no retuning."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from energymind_contracts import VerdictV1
from energymind_services.benchmark.detector_eval import (merge_predictions, merge_truth, merged_types, score_merged,
                                                         score_steps)
from energymind_services.detector.merge import (MERGE, configured_merge, merge_active, merge_label, merge_probs,
                                                merge_row)
from energymind_services.detector.runtime.raw_stream import V3Plugin
from energymind_services.detector.v3_verdict import DERIVED, TYPES, folded_probs, to_verdict
from energymind_services.settings import load_yaml

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / "detector" / "bundle_v4"
FOUR = ("meter_drift", "meter_noise", "meter_bias_current", "voltage_sensor_fault")
LABELS = json.loads((BUNDLE / "model" / "model_config.json").read_text(encoding="utf-8"))["labels"]
INFO = json.loads((BUNDLE / "labels.json").read_text(encoding="utf-8"))
STEP = pd.Timedelta(minutes=15)

# The model is the teammate's and is not ours to change: the merge reads its output only. These are the hashes of the
# delivered files (also in leakage_audit.json); a change here means someone touched the model.
MODEL_SHA256 = {
    "model/model.json": "8600ce2b0744e5f13dbb17844eddb9907db7433204b377215d879a1ded19b966",
    "model/model_config.json": "7ef9b734af1a422fc337c74ff6fc803a06afb7bccf72bd64982c420bce874014",
    "model/lime_background.csv.gz": "f391bdb7f687c860f1bf68179d845614b9c73471c2a4e82ee310d1f094a3af49",
}


# ---------- the pure functions ----------

def test_merge_is_the_four_into_sensor_fault():
    assert MERGE == {"sensor_fault": FOUR}
    assert [merge_label(t) for t in FOUR] == ["sensor_fault"] * 4
    assert merge_label("meter_frozen") == "meter_frozen" and merge_label("meter_dropout") == "meter_dropout"
    assert merge_label("localized_grid_outage") == "localized_grid_outage"


def test_merge_probs_sums_the_four_and_keeps_the_total():
    p = {t: 0.01 * (i + 1) for i, t in enumerate(LABELS)}
    out = merge_probs(p)
    assert out["sensor_fault"] == pytest.approx(sum(p[t] for t in FOUR))
    assert sum(out.values()) == pytest.approx(sum(p.values()))
    assert not set(FOUR) & set(out) and len(out) == len(LABELS) - 3          # 14 types become 11
    assert all(out[t] == p[t] for t in LABELS if t not in FOUR)               # every other type unchanged


def test_merge_active_any_member_makes_it_active_once_in_a_stable_order():
    assert merge_active(["meter_noise"]) == ["sensor_fault"]
    assert merge_active(["meter_drift", "voltage_sensor_fault"]) == ["sensor_fault"]
    assert merge_active(["meter_frozen", "meter_bias_current"]) == ["meter_frozen", "sensor_fault"]
    assert merge_active(["meter_bias_current", "meter_frozen", "meter_noise"]) == ["sensor_fault", "meter_frozen"]
    assert merge_active(["meter_frozen", "meter_dropout"]) == ["meter_frozen", "meter_dropout"]
    assert merge_active([]) == []


def test_a_config_without_the_key_merges_nothing_and_the_platform_config_merges_the_four():
    assert configured_merge({"plugin": {}}) == {}
    assert merge_active(["meter_noise"], configured_merge({})) == ["meter_noise"]
    assert configured_merge(load_yaml("detector_runtime.yaml")) == MERGE
    assert "merge" not in load_yaml("detector_runtime_v3.yaml")               # the v3 detector's runtime is as it was
    with pytest.raises(ValueError):
        configured_merge({"merge": {"a": ["meter_noise"], "b": ["meter_noise"]}})


# ---------- the model is untouched ----------

@pytest.mark.parametrize("name", sorted(MODEL_SHA256))
def test_the_model_files_are_byte_identical_to_the_delivery(name):
    assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == MODEL_SHA256[name]


def test_the_leakage_audit_still_matches_the_model():
    from energymind_services.detector.runtime.gate import bundle_hashes, gate_status
    assert not gate_status(BUNDLE)["stale"]
    assert bundle_hashes(BUNDLE)["model/model.json"] == MODEL_SHA256["model/model.json"]


# ---------- the texts: labels.json, the training table, the verdict's types ----------

def test_labels_json_has_sensor_fault_beside_the_four_old_entries():
    assert set(FOUR) <= set(INFO) and "sensor_fault" in INFO
    e = INFO["sensor_fault"]
    assert e["category"] == "sensor_problem" and e["house_type"] == "A+B"
    assert e["category_text"] == INFO["meter_drift"]["category_text"]
    assert "separate channel" in e["agent_action"] and "raw kept" in e["agent_action"]
    assert "voltage" in e["agent_action"] and "only if" in e["agent_action"]
    assert "Recalibrate or replace" in e["human_decision"] and "approve" in e["human_decision"]
    assert set(INFO) - {"sensor_fault"} == set(LABELS)                        # the model's labels are still the 14


def test_the_training_actions_table_has_sensor_fault():
    spec = importlib.util.spec_from_file_location("training_common", REPO / "detector" / "training" / "scripts" /
                                                  "common.py")
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    assert common.ACTIONS["sensor_fault"] == (INFO["sensor_fault"]["agent_action"], INFO["sensor_fault"]["human_decision"])
    assert set(FOUR) <= set(common.ACTIONS) and common.LABELS == LABELS        # the model's label list is untouched


def test_verdict_types_has_sensor_fault_with_the_union_of_the_four():
    fam, hyps, chans = TYPES["sensor_fault"]
    assert fam == "measurement_problem" and "sensor_fault" in DERIVED
    for t in FOUR:
        assert t in TYPES                                                      # the old four load as before
        assert set(TYPES[t][1]) <= set(hyps) and set(TYPES[t][2]) <= set(chans)
    assert set(hyps) == {h for t in FOUR for h in TYPES[t][1]}
    assert set(chans) == {c for t in FOUR for c in TYPES[t][2]}


# ---------- the verdict ----------

def _row(anomalies: str, **probs) -> pd.Series:
    d = {"timestamp": pd.Timestamp("2018-02-12 10:00"), "house_id": "house_01", "anomalies": anomalies,
         "primary_anomaly": anomalies.split("|")[0], "confidence": max(probs.values(), default=0.0),
         "category": INFO[anomalies.split("|")[0]]["category_text"], "agent_action": "x", "needs_human": "y",
         "shap_top": "", "shap_items": [], "shap_exact": True, "review": 0}
    d.update({f"p_{t}": probs.get(t, 0.0) for t in LABELS})
    return pd.Series(d)


KW = dict(tz=ZoneInfo("Africa/Tunis"), model_version="xgb-v4-test", run_id="run-1", shap=[], margin=0.15,
          pv_houses=set())


def _plugin(merge) -> V3Plugin:
    bundle = SimpleNamespace(folder=BUNDLE, cfg={"framework_version": "t"}, features=[], predict_mod=SimpleNamespace(INFO=INFO))
    return V3Plugin({"constant_model_run_id": "run-1", "model_version_prefix": "xgb-v4"}, "Africa/Tunis", bundle,
                    margin=0.15, pv_houses=set(), merge=merge)


def test_merged_verdict_carries_sensor_fault_and_changes_neither_label_nor_confidence():
    r = _row("meter_drift|meter_noise", meter_drift=0.80, meter_noise=0.10)
    plain = to_verdict(r, **KW)
    v = _plugin(MERGE)._verdict(r)
    VerdictV1.model_validate(v)
    assert v["window"]["detector"]["types"] == ["sensor_fault"]
    assert v["window"]["detector"]["merged_from"] == ["meter_drift", "meter_noise"]
    assert v["label"] == plain["label"] == "measurement_problem"
    assert v["confidence"] == plain["confidence"] and v["probs"] == plain["probs"]      # the family folding is as it was
    assert v["window"]["cause_probs"] == plain["window"]["cause_probs"]
    assert set(v["hypotheses"]) == set(TYPES["sensor_fault"][1]) and set(v["channels"]) == {"p", "i", "v"}
    assert v["window"]["detector"]["suggests"] == INFO["sensor_fault"]["agent_action"]
    assert v["window"]["detector"]["human"] == INFO["sensor_fault"]["human_decision"]
    assert v["window"]["detector"]["teammate_confidence"] == pytest.approx(0.80)


def test_without_a_merge_config_the_verdict_names_the_old_types():
    r = _row("meter_noise", meter_noise=0.6)
    v = _plugin({})._verdict(r)
    assert v["window"]["detector"]["types"] == ["meter_noise"] and "merged_from" not in v["window"]["detector"]
    assert v["hypotheses"] == TYPES["meter_noise"][1]


def test_a_merged_type_mixed_with_a_physical_one_is_still_unresolved_and_texts_name_both():
    r = _row("localized_grid_outage|meter_bias_current", localized_grid_outage=0.5, meter_bias_current=0.4)
    v = _plugin(MERGE)._verdict(r)
    assert v["label"] == "unresolved" and v["window"]["detector"]["types"] == ["localized_grid_outage", "sensor_fault"]
    assert v["window"]["detector"]["suggests"].startswith("UNCLEAR CASE")
    assert "sensor_fault: " + INFO["sensor_fault"]["agent_action"] in v["window"]["detector"]["suggests"]


def test_folding_ignores_the_derived_type_so_the_families_are_unchanged():
    r = _row("meter_drift", meter_drift=0.3, meter_noise=0.2, meter_frozen=0.1, transformer_overload=0.05)
    meas = 0.3 + 0.2 + 0.1
    assert folded_probs(r) == pytest.approx([1 - meas - 0.05, meas, 0.05])
    assert merge_row(r, INFO, MERGE)["p_meter_drift"] == r["p_meter_drift"]               # the model's columns are kept


def test_the_merge_needs_the_bundles_text_for_every_merged_type():
    bundle = SimpleNamespace(folder=BUNDLE, cfg={}, predict_mod=SimpleNamespace(INFO={}))
    with pytest.raises(ValueError):
        V3Plugin({}, "Africa/Tunis", bundle, margin=0.15, pv_houses=set(), merge=MERGE)


# ---------- the benchmark: sensor_fault is the OR of the four, scored with no retuning ----------

T = pd.date_range("2018-02-12", periods=96, freq="15min")


def _pred() -> pd.DataFrame:
    df = pd.DataFrame([{"timestamp": t, "house_id": h, "anomalies": "normal"} for h in ("house_01", "house_02")
                       for t in T])
    def put(h, ks, a):
        for k in ks:
            df.loc[(df.house_id == h) & (df.timestamp == T[k]), "anomalies"] = a
    put("house_01", range(10, 14), "meter_drift")                    # event 1 (drift), caught by the drift flag
    put("house_01", range(30, 33), "voltage_sensor_fault")           # event 2 (bias on v): caught by another member
    put("house_01", [32], "meter_noise|voltage_sensor_fault")        # two members at once: still one sensor_fault step
    put("house_02", range(50, 53), "meter_frozen")                   # a frozen step the merge must leave alone
    put("house_02", [80, 81], "meter_noise")                         # a false alarm of the merged type
    return df


def _truth() -> pd.DataFrame:
    rows = [(T[k], "house_01", "meter_drift", 1) for k in range(10, 16)] + \
           [(T[k], "house_01", "meter_bias_current", 2) for k in range(30, 35)] + \
           [(T[k], "house_02", "meter_frozen", 3) for k in range(50, 54)] + \
           [(T[k], "house_02", "meter_noise", 4) for k in range(60, 63)]               # event 4: missed
    return pd.DataFrame(rows, columns=["timestamp", "house_id", "anomaly_type", "event_id"]).assign(is_anomaly=1)


TYPES14 = list(LABELS)


def test_merged_sensor_fault_tp_and_fp_are_the_or_of_the_four():
    pred, truth = _pred(), _truth()
    s = score_merged(pred, truth, types=TYPES14, disabled=[], merge=MERGE)
    assert len(s["per_type"]) == 11 and "sensor_fault" in s["per_type"] and not set(FOUR) & set(s["per_type"])
    r = s["per_type"]["sensor_fault"]
    # truth steps of the merged type: 6 (drift) + 5 (bias) + 3 (noise); flagged: 4 + 3 + 2 distinct steps (32 counts once)
    flagged = {(t, h) for t, h, a in zip(pred.timestamp, pred.house_id, pred.anomalies)
               if set(a.split("|")) & set(FOUR)}
    labelled = {(t, h) for t, h, a in zip(truth.timestamp, truth.house_id, truth.anomaly_type) if a in FOUR}
    assert r["steps_flagged"] == len(flagged) == 4 + 3 + 2 and r["steps_labelled"] == len(labelled) == 14
    tp = len(flagged & labelled)
    assert tp == 7
    assert r["precision"] == pytest.approx(tp / len(flagged)) and r["recall"] == pytest.approx(tp / len(labelled))
    assert r["events"] == 3 and r["events_found"] == 2                         # drift and bias events found, noise missed
    # the OR of the four OLD per-type scores: flagged steps are the union of the members' flagged steps
    before = score_steps(pred, truth, types=TYPES14, disabled=[])["per_type"]
    assert sum(before[t]["steps_flagged"] for t in FOUR) == 4 + 3 + 3          # step 32 counts for two members before
    assert r["steps_flagged"] == sum(before[t]["steps_flagged"] for t in FOUR) - 1


def test_the_merge_leaves_other_types_detection_and_false_alarms_as_they_were():
    pred, truth = _pred(), _truth()
    before = score_steps(pred, truth, types=TYPES14, disabled=[])
    after = score_merged(pred, truth, types=TYPES14, disabled=[], merge=MERGE)
    assert after["per_type"]["meter_frozen"] == before["per_type"]["meter_frozen"]
    assert after["detect"] == before["detect"]                                  # any alarm is an alarm either way
    assert after["false_alarms_per_house_day"] == before["false_alarms_per_house_day"]
    assert after["steps"] == before["steps"] and after["house_days"] == before["house_days"]


def test_macro_f1_is_over_the_merged_types_and_a_member_disabled_alone_does_not_disable_it():
    pred, truth = _pred(), _truth()
    s = score_merged(pred, truth, types=TYPES14, disabled=[], merge=MERGE)
    f1s = [v["f1"] or 0.0 for t, v in s["per_type"].items() if v["steps_labelled"]]
    assert s["macro_f1"] == pytest.approx(sum(f1s) / len(f1s))
    names, off = merged_types(TYPES14, ["meter_noise"], MERGE)
    assert len(names) == 11 and off == []
    assert merged_types(TYPES14, list(FOUR), MERGE)[1] == ["sensor_fault"]


def test_predictions_and_truth_are_merged_the_same_way_and_the_inputs_are_not_changed():
    pred, truth = _pred(), _truth()
    p0, t0 = pred.copy(), truth.copy()
    mp, mt = merge_predictions(pred, MERGE), merge_truth(truth, MERGE)
    assert not any(set(a.split("|")) & set(FOUR) for a in mp.anomalies) and set(mt.anomaly_type) == {
        "sensor_fault", "meter_frozen"}
    assert "meter_noise|voltage_sensor_fault" not in set(mp.anomalies) and (mp.anomalies == "sensor_fault").sum() == 9
    pd.testing.assert_frame_equal(pred, p0)
    pd.testing.assert_frame_equal(truth, t0)
