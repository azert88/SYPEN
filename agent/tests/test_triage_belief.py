"""Closing on the weighed evidence (design 2026-11-28, 5.4 and 6): a meter/data fault at or above close_min, with a
supported answer, closes with the flag alone; never in the excluded situations."""
from __future__ import annotations

from energymind_agent.case.belief import NO_FAULT
from energymind_agent.case.proposal_builder import select_actions

from test_builder import ALL_ALLOWED, POL, hy, names

POLICY = {**POL, "belief": {**(POL.get("belief") or {}), "close_min": 0.9, "falsified_alert": 0.05,
                            "validated_causes": ["frozen_or_dropout", "delay_or_replay"],
                            "min_supported_answers": 1}}
HYPS = hy("frozen_or_dropout:p=supported", "demand_change=open", "outage=open")


def sel(belief, *, answers=1, label="measurement_problem", disagrees=False, policy=POLICY, hyps=HYPS):
    return select_actions(label=label, confidence=0.9, hyps=hyps, sources=1, repeat_count=0, novel_regime=None,
                          stop_reason=None, allowed=ALL_ALLOWED, channels=["p"], policy=policy, lead_basis="model_only",
                          model_disagrees=disagrees, belief=belief, supported_answers=answers)


STRONG = {"frozen_or_dropout": 0.95, NO_FAULT: 0.04, "outage": 0.01}


def test_a_strong_meter_fault_closes_with_the_flag_alone():
    plan = sel(STRONG)
    assert names(plan) == ["flag_sample"] and plan.escalation_reason == "none"
    assert plan.weighed == {"cause": "frozen_or_dropout", "p": 0.95, "close_min": 0.9}


def test_not_without_a_supported_answer():
    assert sel(STRONG, answers=0).weighed is None


def test_not_below_the_threshold_or_with_close_min_one():
    assert sel({"frozen_or_dropout": 0.85, NO_FAULT: 0.15}).weighed is None
    one = {**POLICY, "belief": {**POLICY["belief"], "close_min": 1.0}}
    assert sel(STRONG, policy=one).weighed is None


def test_never_for_an_unresolved_or_other_family_label_or_a_disagreement():
    assert sel(STRONG, label="unresolved").weighed is None
    assert sel(STRONG, label="physical_event").weighed is None
    assert sel(STRONG, disagrees=True).weighed is None


def test_never_for_a_calibration_kind_falsified_or_an_untabled_leader():
    assert sel({"sensor_drift": 0.95, NO_FAULT: 0.05}, hyps=hy("sensor_drift:p", "outage")).weighed is None
    assert sel({**STRONG, "falsified_reporting": 0.06}).weighed is None
    assert sel({"model_mismatch": 0.95, NO_FAULT: 0.05}, hyps=hy("model_mismatch", "outage")).weighed is None


def test_a_no_fault_leader_does_not_close():
    assert sel({NO_FAULT: 0.95, "frozen_or_dropout": 0.05}).weighed is None


def test_a_weighed_closure_makes_a_weighed_card():
    from datetime import datetime, timezone
    from energymind_agent.service.cards import card_from_a_confirming_check
    from test_triage import _Engine, _Res
    st = {"proposal": {"evidence_ids": ["E-1"], "weighed": {"cause": "frozen_or_dropout", "p": 0.95, "close_min": 0.9}},
          "evidence": {"E-1": {}}, "hyps": [{"kind": "frozen_or_dropout", "status": "supported"}]}
    sent = []
    out = card_from_a_confirming_check(_Engine(st), lambda i, o: sent.append(o) or {"ok": 1}, _Res(),
                                       datetime(2026, 11, 28, tzinfo=timezone.utc))
    assert out == {"ok": 1} and sent[0].source == "weighed" and sent[0].verified_cause == "frozen_or_dropout"


def test_only_causes_validated_by_the_calibration_close():
    # final review: the calibration closed only frozen_or_dropout and delay_or_replay; noise never reached a replay
    pol = {**POLICY, "belief": {**POLICY["belief"], "validated_causes": ["frozen_or_dropout"]}}
    assert sel({"sensor_noise": 0.99, NO_FAULT: 0.01}, hyps=hy("sensor_noise:p", "outage"), policy=pol).weighed is None
    assert sel(STRONG, policy=pol).weighed is not None


def test_the_evidence_must_have_raised_the_leading_cause():
    # never close on the model alone: the answers must have raised the lead above the detector's own start
    pol = {**POLICY, "belief": {**POLICY["belief"], "validated_causes": ["frozen_or_dropout"]}}
    flat = select_actions(label="measurement_problem", confidence=0.9, hyps=HYPS, sources=1, repeat_count=0,
                          novel_regime=None, stop_reason=None, allowed=ALL_ALLOWED, channels=["p"], policy=pol,
                          lead_basis="model_only", belief=STRONG, supported_answers=1,
                          belief_prior={"frozen_or_dropout": 0.97, NO_FAULT: 0.03})
    assert flat.weighed is None
