from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

import energymind_contracts as c
from energymind_agent.case.hypotheses import default_hypotheses, from_strings
from energymind_agent.case.inquiry import Inquiry
from energymind_agent.coordination.policy import load_policy
from energymind_agent.case.proposal_builder import NoSafeAction, build_proposal, fallback_proposal, select_actions

from helpers import NOW, POLICY_PATH, example, request, verdict

POL = load_policy(POLICY_PATH)
ALL_ALLOWED = [a.value for a in c.ActionType]


def hy(*specs):
    """'kind[:channel][=status]' -> Hypothesis; eliminated ones cite E94."""
    out = []
    for s in specs:
        body, _, st_ = s.partition("=")
        h = from_strings([body])[0]
        status = st_ or "open"
        upd = {"status": status}
        if status == "eliminated":
            upd["contradicting_evidence_ids"] = ["E94"]
        if status == "supported":
            upd["supporting_evidence_ids"] = ["E92"]
        out.append(h.model_copy(update=upd))
    return out


def sel(hyps, *, label="measurement_problem", conf=0.95, sources=2, repeat=0, novel=False, stop=None,
        allowed=None, channels=("v",)):
    return select_actions(label=label, confidence=conf, hyps=hyps, sources=sources, repeat_count=repeat,
                          novel_regime=novel, stop_reason=stop, allowed=allowed or ALL_ALLOWED,
                          channels=list(channels), policy=POL)


def names(plan):
    return [a.action for a in plan.actions]


# ---- the action table (plan section 4) ----
def test_single_supported_benign_cause_proposes_nothing():
    p = sel(hy("benign_new_load=supported", "demand_change=eliminated"), label="measurement_problem", channels=("p",))
    assert p.actions == [] and p.status == "proposed" and p.escalation_reason == "none"


def test_several_benign_causes_only_flag():
    p = sel(hy("benign_new_load", "benign_pv_ramp"), channels=("p",))
    assert names(p) == ["flag_sample"] and p.escalation_reason == "none"


def test_two_families_open_is_unresolved_with_flag_and_inspection():
    p = sel(hy("grid_voltage_event", "sensor_bias:v"), label="unresolved", conf=0.45)
    assert names(p) == ["flag_sample", "request_inspection"]
    assert p.status == "unresolved" and p.escalation_reason == "ambiguous_hypotheses"


@pytest.mark.parametrize("stop,reason", [("budget_exhausted", "budget_exhausted"), ("deadline", "deadline"),
                                         ("tool_failure", "tool_failure")])
def test_stop_reason_is_reported_when_families_stay_open(stop, reason):
    p = sel(hy("grid_voltage_event", "sensor_bias:v"), stop=stop)
    assert p.status == "unresolved" and p.escalation_reason == reason


def test_falsified_reporting_open_goes_to_a_human_never_to_quarantine():
    p = sel(hy("falsified_reporting:p", "sensor_scale:p"), channels=("p",))
    assert names(p) == ["flag_sample", "request_inspection"] and p.escalation_reason == "human_only_action"


def test_grid_cause_only_goes_to_inspection():
    p = sel(hy("grid_voltage_event=supported", "sensor_bias:v=eliminated"), label="physical_event")
    assert names(p) == ["flag_sample", "request_inspection"] and p.escalation_reason == "human_only_action"


def test_measurement_only_high_confidence_with_two_sources_quarantines():
    p = sel(hy("sensor_bias:v", "sensor_drift:v", "grid_voltage_event=eliminated"))
    assert names(p) == ["quarantine_channel"] and p.escalation_reason == "none"


def test_single_remaining_calibration_cause_also_proposes_recalibration_to_a_human():
    p = sel(hy("sensor_bias:v=supported", "sensor_drift:v=eliminated", "grid_voltage_event=eliminated"))
    assert names(p) == ["quarantine_channel", "recalibrate_meter"] and p.escalation_reason == "human_only_action"


def test_high_confidence_on_a_single_source_does_not_ask_for_quarantine():
    p = sel(hy("sensor_bias:v", "grid_voltage_event=eliminated"), sources=1)
    assert names(p) == ["flag_sample", "advisory_estimate"] and p.escalation_reason == "single_source_evidence"


def test_medium_confidence_proposes_advisory_estimate():
    assert names(sel(hy("sensor_bias:v", "grid_voltage_event=eliminated"), conf=0.8)) == ["advisory_estimate", "flag_sample"]


def test_low_confidence_only_flags():
    assert names(sel(hy("sensor_bias:v", "grid_voltage_event=eliminated"), conf=0.6)) == ["flag_sample"]


def test_repeated_low_confidence_adds_inspection():
    p = sel(hy("sensor_bias:v", "grid_voltage_event=eliminated"), conf=0.6, repeat=3)
    assert "request_inspection" in names(p) and p.escalation_reason == "repeated_low_confidence"


def test_unresolved_label_on_one_family_is_flagged_and_inspected_as_low_confidence():
    p = sel(hy("sensor_bias:v", "grid_voltage_event=eliminated"), label="unresolved", conf=0.45)
    assert names(p) == ["flag_sample", "request_inspection"] and p.escalation_reason == "low_confidence"


def test_remaining_family_that_contradicts_the_label_is_unresolved():
    p = sel(hy("grid_voltage_event=supported", "sensor_bias:v=eliminated"), label="measurement_problem", conf=0.95)
    assert p.status == "unresolved" and names(p) == ["flag_sample", "request_inspection"]


def test_an_abstaining_detector_always_leaves_an_escalation_reason():
    # found by the property test: unresolved verdict + one benign cause used to give reason "none" -> contract violation
    p = sel(hy("benign_new_load"), label="unresolved", conf=1.0, channels=("p",))
    assert p.escalation_reason == "low_confidence"
    p2 = sel(hy("benign_new_load=supported", "demand_change=eliminated"), label="unresolved", conf=0.45, channels=("p",))
    assert p2.actions == [] and p2.escalation_reason == "low_confidence"


def test_action_outside_allowed_actions_is_dropped_and_escalated():
    p = sel(hy("sensor_bias:v", "grid_voltage_event=eliminated"),
            allowed=["flag_sample", "request_inspection"])
    assert "quarantine_channel" not in names(p) and "request_inspection" in names(p)
    assert p.escalation_reason == "human_only_action"


def test_no_safe_action_allowed_raises():
    with pytest.raises(NoSafeAction):
        sel(hy("sensor_bias:v"), allowed=["recalibrate_meter"])


# ---- proposal construction ----
def i17_inquiry():
    req = c.InvestigationRequest.model_validate(example("01_investigation_request"))
    hyps = hy("grid_voltage_event=eliminated", "sensor_bias:v", "service_connection_fault")
    return Inquiry(request=req, hyps=hyps, checks_run=[c.CheckSummary(
        check_id="neighbour_voltage_consistency", evidence_id="E94", outcome="neighbours_normal")],
        evidence_ids=["E92", "E93", "E94"], contradiction_ids=[], missing=["terminal_voltage"],
        sources=3, repeat_count=0, retrieved_case_ids=["C09"])


def test_i17_matches_the_golden_example():
    inq = i17_inquiry()
    p = build_proposal(inq, POL, NOW, trace_id="T-I17-3", proposal_id="P17-3-a")
    gold = c.Proposal.model_validate(example("20_proposal"))
    assert [a.action for a in p.proposed_actions] == [a.action for a in gold.proposed_actions]
    assert [a.action_hash for a in p.proposed_actions] == [a.action_hash for a in gold.proposed_actions]
    assert (p.status, p.escalation_reason, p.confidence, p.verdict_label) == \
           (gold.status, gold.escalation_reason, gold.confidence, gold.verdict_label)
    assert c.proposal_violations(p, inq.request) == []


def test_confidence_and_label_are_copied_even_after_conclusive_checks():
    inq = i17_inquiry()
    inq.hyps = hy("sensor_bias:v=supported", "grid_voltage_event=eliminated", "service_connection_fault=eliminated",
                  "sensor_drift:v=eliminated", "sensor_scale:v=eliminated", "frozen_or_dropout:v=eliminated",
                  "delay_or_replay:v=eliminated")
    p = build_proposal(inq, POL, NOW, trace_id="T", proposal_id="P1")
    assert p.confidence == 0.45 and p.verdict_label == "unresolved"
    assert "quarantine_channel" not in [a.action for a in p.proposed_actions]  # 0.45 earns no automatic action


def test_unresolved_proposal_recommends_the_check_that_would_separate_the_causes():
    p = build_proposal(i17_inquiry(), POL, NOW, trace_id="T", proposal_id="P1")
    assert p.recommended_check == "on_site_terminal_voltage"


def test_other_nodes_of_the_incident_get_their_own_flag_scoped_to_them():
    v1, v2 = verdict("H12", conf=0.45), verdict("H13", conf=0.7, label="physical_event", hypotheses=("grid_voltage_event",))
    req = request([v1, v2])
    inq = Inquiry(request=req, hyps=hy("grid_voltage_event", "sensor_bias:v"), checks_run=[], evidence_ids=["E92"],
                  contradiction_ids=[], missing=[], sources=1, repeat_count=0, retrieved_case_ids=[])
    p = build_proposal(inq, POL, NOW, trace_id="T", proposal_id="P1")
    assert {a.scope.node_id for a in p.proposed_actions if a.action == "flag_sample"} == {"H12", "H13"}


def test_fallback_proposal_is_minimal_valid_and_marked():
    req = request()
    p = fallback_proposal(req, "deadline", POL, NOW, trace_id="T", proposal_id="PF")
    assert p.status == "fallback" and p.escalation_reason == "deadline"
    assert [a.action for a in p.proposed_actions] == ["flag_sample", "request_inspection"]
    assert p.explanation.generator == "template" and c.proposal_violations(p, req) == []


def test_fraud_rationale_uses_neutral_wording():
    inq = i17_inquiry()
    inq.hyps = hy("falsified_reporting:p", "sensor_scale:p")
    inq.request = request([verdict(channels=("p",), hypotheses=("falsified_reporting:p",))])
    p = build_proposal(inq, POL, NOW, trace_id="T", proposal_id="P1")
    text = " ".join(a.rationale for a in p.proposed_actions).lower() + p.explanation.text.lower()
    assert not any(w in text for w in ("fraude", "fraud", "vol ", "theft", "voleur"))


# ---- property: whatever the investigation concluded, the proposal is contract-valid and safe ----
@st.composite
def scenarios(draw):
    channels = draw(st.sampled_from([("v",), ("p",)]))
    names_ = default_hypotheses(channels, per_phase=False)
    chosen = draw(st.lists(st.sampled_from(names_), min_size=1, max_size=len(names_), unique=True))
    statuses = [draw(st.sampled_from(["open", "supported", "eliminated"])) for _ in chosen]
    if all(s == "eliminated" for s in statuses):
        statuses[0] = "open"
    label = draw(st.sampled_from(["normal", "measurement_problem", "physical_event", "unresolved"]))
    return dict(channels=channels, hyps=[f"{h}={s}" for h, s in zip(chosen, statuses)], label=label,
                conf=draw(st.floats(0.34, 1.0)), sources=draw(st.integers(0, 3)), repeat=draw(st.integers(0, 4)),
                novel=draw(st.sampled_from([True, False, None])),
                stop=draw(st.sampled_from([None, "budget_exhausted", "deadline", "tool_failure"])))


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(scenarios())
def test_random_investigation_outcomes_always_yield_a_valid_safe_proposal(s):
    v = verdict(channels=s["channels"], label=s["label"], conf=s["conf"], novel=s["novel"])
    req = request([v])
    inq = Inquiry(request=req, hyps=hy(*s["hyps"]), checks_run=[], evidence_ids=["E92", "E94"], contradiction_ids=[],
                  missing=[], sources=s["sources"], repeat_count=s["repeat"], retrieved_case_ids=[],
                  stop_reason=s["stop"])
    p = build_proposal(inq, POL, NOW, trace_id="T", proposal_id="P")
    assert c.proposal_violations(p, req) == []
    assert p.status != "fallback", "select_actions produced something the contract refuses"
    assert p.confidence == v.confidence and p.verdict_label == v.label
    still_open = {h.kind for h in p.hypotheses if h.status != "eliminated"}
    grid_open = any(c.HYPOTHESIS_FAMILY[k] == "grid" for k in still_open)
    assert not (grid_open and {a.action for a in p.proposed_actions} & set(c.DATA_REPAIR_ACTIONS))
    assert len(p.checks_run) <= 3


# ---- the weighing's threshold is per cause (plan less-human-approval, task 2) ----

PER_CAUSE = {**POL, "belief": {**POL["belief"], "close_min": 1.0, "close_min_by_cause": {"delay_or_replay": 0.95},
                               "validated_causes": ["delay_or_replay", "frozen_or_dropout"], "falsified_alert": 0.05,
                               "min_supported_answers": 1}}


def test_a_cause_with_its_own_threshold_closes_at_it():
    from energymind_agent.case.proposal_builder import _weighed
    got = _weighed("measurement_problem", {"delay_or_replay": 0.97, "no_fault": 0.03}, 1, False, PER_CAUSE,
                   {"delay_or_replay": 0.2})
    assert got == {"cause": "delay_or_replay", "p": 0.97, "close_min": 0.95}


def test_a_cause_without_its_own_threshold_still_never_closes():
    from energymind_agent.case.proposal_builder import _weighed
    assert _weighed("measurement_problem", {"frozen_or_dropout": 0.999, "no_fault": 0.001}, 1, False, PER_CAUSE,
                    {"frozen_or_dropout": 0.2}) is None
