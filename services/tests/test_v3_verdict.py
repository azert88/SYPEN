"""The v3 detector's output row -> VerdictV1 (v3 plan Task 3)."""
from __future__ import annotations

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from energymind_contracts import VerdictV1
from energymind_services.detector.v3_verdict import DERIVED, TYPES, to_verdict

BUNDLE = Path(__file__).resolve().parents[2] / "detector" / "bundle"
LABELS = json.loads((BUNDLE / "model" / "model_config.json").read_text())["labels"]
KW = dict(tz=ZoneInfo("Africa/Tunis"), model_version="xgb-v3-3.2.0", run_id="run-1",
          shap=[{"feature": "U_zero", "value": 1.0, "shap": 2.5, "meaning": "voltage is zero"}],
          margin=0.15, pv_houses={"house_02", "house_04", "house_09", "house_11"})


def row(house_id="house_02", anomalies="normal", **probs) -> pd.Series:
    d = {"timestamp": pd.Timestamp("2018-02-12 10:00"), "house_id": house_id, "anomalies": anomalies,
         "primary_anomaly": anomalies.split("|")[0], "confidence": max(probs.values(), default=0.0),
         "category": "x", "agent_action": "flag and notify", "needs_human": "operator decides",
         "shap_top": "voltage is zero (U_zero = 1, SHAP +2.50)"}
    d.update({f"p_{lab}": probs.get(f"p_{lab}", 0.0) for lab in LABELS})
    return pd.Series(d)


def test_frozen_meter_becomes_a_measurement_verdict():
    v = VerdictV1.model_validate(to_verdict(row(anomalies="meter_frozen", p_meter_frozen=0.6), **KW))
    assert v.label == "measurement_problem" and v.hypotheses == ["frozen_or_dropout"] and "p" in v.channels
    assert v.proposed_action == "" and v.window["detector"]["suggests"] == "flag and notify"
    assert v.top_features[0].feature == "U_zero" and v.top_features[0].contribution == 2.5


def test_outage_is_physical_with_voltage_channel():
    v = VerdictV1.model_validate(to_verdict(row(anomalies="localized_grid_outage", p_localized_grid_outage=0.9), **KW))
    assert v.label == "physical_event" and v.hypotheses == ["outage"] and v.channels == ["v"]
    assert abs(v.confidence - v.probs[2]) < 1e-6 and abs(sum(v.probs) - 1) < 1e-6
    assert v.start.utcoffset().total_seconds() == 3600 and (v.end - v.start).total_seconds() == 900


def test_two_families_on_one_step_is_unresolved():
    v = VerdictV1.model_validate(to_verdict(row(anomalies="meter_frozen|localized_grid_outage",
                                                p_meter_frozen=0.4, p_localized_grid_outage=0.45), **KW))
    assert v.label == "unresolved" and set(v.hypotheses) == {"frozen_or_dropout", "outage"}
    assert abs(v.confidence - max(v.probs)) < 1e-6


def test_close_family_probabilities_are_unresolved():
    v = to_verdict(row(anomalies="meter_noise", p_meter_noise=0.30, p_sustained_undervoltage=0.27), **KW)
    assert v["label"] == "unresolved"
    # small probabilities far apart in ratio stay resolved (an absolute margin would make every weak alarm unresolved)
    v = to_verdict(row(anomalies="meter_noise", p_meter_noise=0.05, p_sustained_undervoltage=0.01), **KW)
    assert v["label"] == "measurement_problem"


def test_voltage_sensor_fault_names_bias_and_scale():
    v = to_verdict(row(anomalies="voltage_sensor_fault", p_voltage_sensor_fault=0.7), **KW)
    assert v["hypotheses"] == ["sensor_bias:v", "sensor_scale:v"] and v["label"] == "measurement_problem"


def test_grid_only_house_has_no_battery_channel():
    v = to_verdict(row(house_id="house_01", anomalies="battery_charge_failure", p_battery_charge_failure=0.5), **KW)
    assert "soc" not in v["channels"]
    assert "soc" in to_verdict(row(anomalies="battery_charge_failure", p_battery_charge_failure=0.5), **KW)["channels"]


def test_every_v3_type_is_mapped_and_hypotheses_are_contract_kinds():
    assert set(TYPES) - DERIVED == set(LABELS)           # the model's classes; sensor_fault is derived by the merge
    for t in [*LABELS, "sensor_fault"]:
        v = to_verdict(row(anomalies=t, **({f"p_{t}": 0.8} if t in LABELS else {"p_meter_noise": 0.8})), **KW)
        VerdictV1.model_validate(v)


def test_cause_probs_fold_the_models_classes_into_the_agents_causes():
    v = to_verdict(row(anomalies="meter_frozen", p_meter_frozen=0.5, p_meter_dropout=0.2, p_meter_noise=0.1), **KW)
    cp = v["window"]["cause_probs"]
    assert abs(cp["frozen_or_dropout"] - 0.7) < 1e-9 and abs(cp["sensor_noise"] - 0.1) < 1e-9
    assert abs(cp["normal"] - 0.2) < 1e-9 and abs(sum(cp.values()) - 1) < 1e-6
    assert all(":" not in k for k in cp)
