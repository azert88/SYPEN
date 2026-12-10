"""The impact study (the ML owner's detector -> the agent, scored against their labels): scoring is a pure function of
what the stack returned and of the labels, opened only after the run."""
from __future__ import annotations

import pandas as pd

from energymind_services.benchmark import ml_impact as m

TZ = "Africa/Tunis"
TH = {"auto_quarantine_min": 0.9, "advisory_min": 0.7}


def labels(rows):
    return pd.DataFrame([{"timestamp": pd.Timestamp(t), "house_id": h, "is_anomaly": int(a != "normal"),
                          "anomaly_type": a} for t, h, a in rows])


def event(nodes, verdicts, resource=None, applied=()):
    return {"event": 0, "nodes": nodes, "data_start": verdicts[0]["data_start"], "data_end": verdicts[-1]["data_end"],
            "verdicts": verdicts, "resource": resource or {}, "applied": list(applied), "seconds": 3.0, "errors": []}


def verdict(node, label, conf, start="2018-11-02T10:00:00+01:00", end="2018-11-02T10:15:00+01:00"):
    return {"node": node, "label": label, "confidence": conf, "data_start": start, "data_end": end,
            "investigation_id": f"INV-{node}"}


def resource(live, actions=(), pending=False, status="unresolved"):
    return {"state": "awaiting_approval" if pending else "closed",
            "pending_approval_action_hashes": ["h"] if pending else [],
            "proposal": {"status": status, "hypotheses": [{"kind": k, "status": s} for k, s in live],
                         "proposed_actions": [{"action": a, "action_hash": f"sha-{a}"} for a in actions]}}


def test_effort_is_read_from_the_agent_trace():
    trace = [
        {"type": "agent_turn", "tokens": 3000, "tool": "get_node_context"},
        {"type": "agent_turn", "tokens": 3500, "tool": "run_check"},
        {"type": "tool_call", "tool": "run_supported_check", "status": "unsupported",
         "error": "check could not be evaluated"},
        {"type": "tool_call", "tool": "evaluate_laws", "status": "timeout", "error": "POST /v1/laws/evaluate: timeout"},
        {"type": "agent_turn", "tokens": 0, "tool": "submit_proposal"},
    ]
    e = m.effort(trace)
    assert e["tokens"] == 6500 and e["turns"] == 2       # a turn with 0 tokens is a second call of the same reply
    assert e["checks"] == 1 and e["unsupported"] == 1
    assert e["error_kinds"] == {"unsupported": 1, "timeout": 1}


def test_effort_without_an_llm_is_unknown_not_zero():
    e = m.effort([{"type": "tool_call", "tool": "run_supported_check", "status": "ok"}])
    assert e["tokens"] is None and e["turns"] is None and e["checks"] == 1


def test_the_summary_reports_effort_over_the_agent_rows():
    lab = labels([("2018-11-02 10:00", "house_01", "localized_grid_outage")])
    trace = [{"type": "agent_turn", "tokens": 4000},
             {"type": "tool_call", "tool": "run_supported_check", "status": "unsupported"},
             {"type": "tool_call", "tool": "run_supported_check", "status": "ok"}]
    ev = {**event(["house_01"], [verdict("house_01", "physical_event", 0.99)], resource([("outage", "supported")])),
          "case": {"trace": trace}}
    s = m.summarise(m.score_events([ev], lab, TZ, TH))["agent"]
    assert s["tokens_p50"] == 4000 and s["turns_p50"] == 1 and s["unsupported_share"] == 0.5
    assert s["error_kinds"] == {"unsupported": 1}


def test_the_phase1_rule_repairs_a_confident_measurement_verdict():
    assert m.phase1_actions("measurement_problem", 0.95, TH) == ["quarantine_channel"]
    assert m.phase1_actions("measurement_problem", 0.8, TH) == ["advisory_estimate", "flag_sample"]
    assert m.phase1_actions("physical_event", 0.99, TH) == ["flag_sample", "request_inspection"]


def test_truth_comes_from_the_labels_of_the_event_houses_and_window():
    lab = labels([("2018-11-02 10:00", "house_01", "sustained_undervoltage"),
                  ("2018-11-02 10:00", "house_02", "sustained_undervoltage"),
                  ("2018-11-02 12:00", "house_01", "meter_bias")])
    ev = event(["house_01", "house_02"], [verdict("house_01", "physical_event", 0.99)])
    assert m.truth_of(ev, lab, TZ) == "sustained_undervoltage"
    assert m.truth_of(event(["house_05"], [verdict("house_05", "measurement_problem", 0.9)]), lab, TZ) is None


def test_a_real_event_repaired_by_phase1_but_not_by_the_agent_is_scored_both_ways():
    lab = labels([("2018-11-02 10:00", "house_01", "localized_grid_outage")])
    ev = event(["house_01"], [verdict("house_01", "measurement_problem", 0.95)],
               resource([("outage", "supported"), ("sensor_bias", "open")], ["flag_sample", "request_inspection"],
                        pending=True))
    rows = m.score_events([ev], lab, TZ, TH)
    p1, ag = rows["phase1"][0], rows["agent"][0]
    assert p1["wrong_repair"] and not ag["wrong_repair"]
    assert ag["family_kept"] and ag["cause_supported"] and ag["human"] and ag["truth"] == "localized_grid_outage"


def test_a_repair_counts_only_if_the_ledger_applied_it():
    lab = labels([("2018-11-02 10:00", "house_01", "meter_bias")])
    ev = event(["house_01"], [verdict("house_01", "measurement_problem", 0.97)],
               resource([("sensor_bias", "supported")], ["quarantine_channel"], status="proposed"),
               applied=["quarantine_channel"])
    ag = m.score_events([ev], lab, TZ, TH)["agent"][0]
    assert ag["correct_repair"] and not ag["wrong_repair"] and ag["family"] == "measurement"


def test_the_summary_breaks_results_down_by_anomaly_type():
    lab = labels([("2018-11-02 10:00", "house_01", "localized_grid_outage")])
    ev = event(["house_01"], [verdict("house_01", "physical_event", 0.99)], resource([("outage", "supported")]))
    s = m.summarise(m.score_events([ev, {**ev, "nodes": ["house_09"], "verdicts": [verdict("house_09", "physical_event",
                                                                                              0.99)]}], lab, TZ, TH))
    assert s["agent"]["events"] == 2 and s["agent"]["false_alarm_events"] == 1
    assert s["agent"]["by_truth"]["localized_grid_outage"]["n"] == 1


def test_a_case_trace_keeps_only_that_incident_in_order(tmp_path):
    import json
    p = tmp_path / "audit.jsonl"
    rows = [{"type": "context", "incident_id": "INC-1", "seq": 1}, {"type": "law_screen", "incident_id": "INC-2"},
            {"type": "hypotheses_updated", "incident_id": "INC-1", "seq": 2}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    got = m.case_trace(p, "INC-1")
    assert [r["seq"] for r in got] == [1, 2]
    assert m.case_trace(tmp_path / "absent.jsonl", "INC-1") == []


# ---------------------------------------------------------------- per house, per channel (found on the first full run)
def test_the_agent_is_judged_on_the_house_it_investigated():
    lab = labels([("2018-11-02 10:00", "house_09", "pv_partial_shading")])
    ev = event(["house_02", "house_09"], [verdict("house_02", "measurement_problem", 1.0),
                                          verdict("house_09", "physical_event", 1.0)],
               resource([("pv_underperformance", "eliminated"), ("sensor_bias", "open")]))
    ev["case"] = {"detail": {"verdict": {"node_id": "house_02"}}}
    ag = m.score_events([ev], lab, TZ, TH)["agent"][0]
    assert ag["node"] == "house_02" and ag["truth"] is None and ag["false_alarm"]      # house_02 was not shaded


def test_the_phase1_rule_is_judged_house_by_house():
    lab = labels([("2018-11-02 10:00", "house_09", "pv_partial_shading")])
    ev = event(["house_02", "house_09"], [verdict("house_02", "measurement_problem", 0.95),
                                          verdict("house_09", "measurement_problem", 0.95)], resource([("outage", "open")]))
    p1 = m.score_events([ev], lab, TZ, TH)["phase1"]
    assert [(r["node"], r["wrong_repair"]) for r in p1] == [("house_02", True), ("house_09", True)]
    assert [r["false_alarm"] for r in p1] == [True, False]


def test_a_power_fault_is_not_ruled_out_by_ruling_out_its_voltage_twin():
    lab = labels([("2018-11-02 10:00", "house_01", "meter_drift")])
    ev = event(["house_01"], [verdict("house_01", "physical_event", 1.0)], resource([]))
    ev["resource"]["proposal"]["hypotheses"] = [{"kind": "sensor_drift", "channel": "v", "status": "eliminated"},
                                                 {"kind": "sensor_drift", "channel": "p", "status": "open"}]
    ag = m.score_events([ev], lab, TZ, TH)["agent"][0]
    assert ag["cause_ruled_out"] is False and ag["family_kept"]
