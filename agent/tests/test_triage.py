"""Triage (design 5.4): a meter or data fault confirmed by a check, with reversible actions only, closes without a
person; a physical cause, a disagreement between the model and the evidence, falsified reporting, a recalibration, or
causes still open go to a person. The policy's guards are unchanged (over-trust, novel regime)."""
from __future__ import annotations

from energymind_agent.case.proposal_builder import select_actions

from test_builder import ALL_ALLOWED, POL, hy, names


def sel(hyps, *, conf=0.99, sources=1, novel=None, basis="model_confirmed", disagrees=False, label="measurement_problem",
        confirmed=False):
    return select_actions(label=label, confidence=conf, hyps=hyps, sources=sources, repeat_count=0, novel_regime=novel,
                          stop_reason=None, allowed=ALL_ALLOWED, channels=["p"], policy=POL, lead_basis=basis,
                          model_disagrees=disagrees, model_confirmed=confirmed)


def test_a_confirmed_frozen_meter_closes_without_a_person():
    plan = sel(hy("frozen_or_dropout:p=supported", "outage=eliminated", "sensor_scale:p=eliminated"))
    assert names(plan) == ["flag_sample"] and plan.escalation_reason == "none"
    assert all(POL["actions"][a]["authority"] == "auto" for a in names(plan))


def test_a_disagreement_goes_to_a_person():
    plan = sel(hy("frozen_or_dropout:p=open", "sensor_bias:p=open"), basis="model_only", disagrees=True)
    assert "request_inspection" in names(plan) and plan.escalation_reason == "model_disagrees"


def test_falsified_reporting_still_goes_to_a_person():
    plan = sel(hy("falsified_reporting:p=supported"))
    assert "request_inspection" in names(plan)


def test_recalibration_still_needs_a_person():
    plan = sel(hy("sensor_scale:p=supported"), sources=2, novel=False, basis="scored")
    assert "recalibrate_meter" in names(plan) and plan.escalation_reason == "human_only_action"


def test_an_unconfirmed_meter_fault_is_unchanged():
    # model_only, not confirmed: today's table (the advisory estimate the policy may send to a person)
    plan = sel(hy("frozen_or_dropout:p=supported"), basis="model_only")
    assert "flag_sample" in names(plan) and names(plan) != ["flag_sample"]


def test_ambiguous_families_still_go_to_a_person():
    plan = sel(hy("frozen_or_dropout:p=open", "outage=open"))
    assert "request_inspection" in names(plan) and plan.escalation_reason == "ambiguous_hypotheses"


def test_a_physical_cause_still_goes_to_a_person():
    plan = sel(hy("outage=supported"), label="physical_event")
    assert "request_inspection" in names(plan)


class _Engine:
    def __init__(self, state):
        self.state = state

    def snapshot(self, thread):
        return self.state


class _Res:
    def __init__(self, state="closed", pending=()):
        self.investigation_id, self.incident_id, self.incident_version = "INV-1", "INC-1", 1
        self.state, self.pending_approval_action_hashes = state, list(pending)


def _confirmed_state():
    return {"lead_basis": "model_confirmed", "model_confirmed": True, "model_suspect": "frozen_or_dropout",
            "hyps": [{"kind": "frozen_or_dropout", "status": "supported"}],
            "proposal": {"evidence_ids": ["E-1"]}, "evidence": {"E-1": {}}}


def test_a_case_the_agent_closes_on_a_check_makes_a_candidate_card():
    from datetime import datetime, timezone
    from energymind_agent.service.cards import card_from_a_confirming_check
    sent = []
    out = card_from_a_confirming_check(_Engine(_confirmed_state()), lambda i, o: sent.append((i, o)) or {"ok": 1},
                                       _Res(), datetime(2026, 11, 27, tzinfo=timezone.utc))
    assert out == {"ok": 1} and sent[0][0] == "INV-1"
    o = sent[0][1]
    assert o.source == "check_confirmed" and o.reviewer_id == "agent" and o.verified_cause == "frozen_or_dropout"


def test_no_card_when_a_person_is_still_needed_or_nothing_was_confirmed():
    from datetime import datetime, timezone
    from energymind_agent.service.cards import card_from_a_confirming_check
    now = datetime(2026, 11, 27, tzinfo=timezone.utc)
    rec = lambda i, o: (_ for _ in ()).throw(AssertionError("no card expected"))   # noqa: E731
    assert card_from_a_confirming_check(_Engine(_confirmed_state()), rec, _Res(pending=["sha256:x"]), now) is None
    assert card_from_a_confirming_check(_Engine(_confirmed_state()), rec, _Res(state="awaiting_approval"), now) is None
    unconfirmed = {**_confirmed_state(), "lead_basis": "model_only", "model_confirmed": False}
    assert card_from_a_confirming_check(_Engine(unconfirmed), rec, _Res(), now) is None


def test_a_scored_case_confirmed_by_its_check_closes_with_a_flag():
    # final review: a violated law AND a confirming check is stronger evidence than a confirming check alone
    plan = sel(hy("frozen_or_dropout:p=supported", "outage=eliminated"), basis="scored", confirmed=True)
    assert names(plan) == ["flag_sample"] and plan.escalation_reason == "none"


def _state(**kw):
    return {**_confirmed_state(), **kw}


def test_the_card_needs_the_suspect_to_be_the_one_measurement_cause_left():
    from datetime import datetime, timezone
    from energymind_agent.service.cards import card_from_a_confirming_check
    now = datetime(2026, 11, 27, tzinfo=timezone.utc)
    sent = []
    rec = lambda i, o: sent.append(o) or {"ok": 1}                                    # noqa: E731
    open_rival = _state(hyps=[{"kind": "frozen_or_dropout", "status": "supported"},
                              {"kind": "sensor_drift", "status": "open"}])
    assert card_from_a_confirming_check(_Engine(open_rival), rec, _Res(), now) is None
    gone = _state(hyps=[{"kind": "frozen_or_dropout", "status": "eliminated"}])
    assert card_from_a_confirming_check(_Engine(gone), rec, _Res(), now) is None
    scored = _state(lead_basis="scored", model_confirmed=True,
                    hyps=[{"kind": "frozen_or_dropout", "status": "supported"}, {"kind": "outage", "status": "eliminated"},
                          {"kind": "demand_change", "status": "open"}])
    assert card_from_a_confirming_check(_Engine(scored), rec, _Res(), now) == {"ok": 1} and sent
