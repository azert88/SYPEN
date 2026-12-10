"""2.7.0 (value-oriented actions): six field actions, a value that says what it rests on or that it cannot be computed,
a work order, and a ranked list that only ever orders actions the policy decides."""
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

import energymind_contracts as c

T = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
FIELD = ["dispatch_crew", "notify_customers", "billing_review", "security_check", "relief_plan", "remote_meter_restart"]


def test_the_version_is_2_7_0():
    assert c.CONTRACT_VERSION == "2.7.0"


def test_the_six_field_actions_are_in_the_vocabulary():
    assert set(FIELD) <= {a.value for a in c.ActionType}
    assert c.FIELD_ACTIONS == set(FIELD)


def test_only_the_meter_restart_changes_an_asset():
    assert "remote_meter_restart" in c.MUTATING_ACTIONS
    assert not (set(FIELD) - {"remote_meter_restart"}) & c.MUTATING_ACTIONS


def _value(**over):
    base = dict(value_model="outage_customer_minutes", computable=True, unit="customer_minutes", amount=120.0,
                drivers=[c.ValueDriver(name="alarming_houses", value=4, evidence_id="E-1", source="evidence")],
                evidence_ids=["E-1"])
    base.update(over)
    return c.ActionValue(**base)


def test_a_computable_value_needs_its_unit_amount_and_drivers():
    assert _value().computable
    for bad in ({"unit": None}, {"amount": None}, {"drivers": []}):
        with pytest.raises(ValidationError):
            _value(**bad)


def test_a_value_that_cannot_be_computed_says_why_and_carries_no_number():
    v = c.ActionValue(value_model="x", computable=False, reason="no footprint")
    assert v.amount is None and v.tnd_equivalent is None
    with pytest.raises(ValidationError):
        c.ActionValue(value_model="x", computable=False)
    with pytest.raises(ValidationError):
        c.ActionValue(value_model="x", computable=False, reason="no", amount=3.0)


def test_a_work_order_has_a_closed_set_of_statuses():
    assert {s.value for s in c.WorkOrderStatus} == {"open", "in_progress", "done", "cancelled"}
    with pytest.raises(ValidationError):
        c.WorkOrderStatusIn(status="finished")


def _ranked(h: str, rank: int = 1, **over):
    base = dict(rank=rank, action="dispatch_crew", action_hash=h, authority="human", title="t", why="w",
                evidence_ids=["E1"], value=_value(evidence_ids=["E1"], drivers=[
                    c.ValueDriver(name="n", value=1, evidence_id="E1", source="evidence")]))
    base.update(over)
    return c.RankedAction(**base)


def _proposal(ranked, evidence=("E1",)):
    ex = c.Proposal.model_validate_json(open(__import__("pathlib").Path(__file__).resolve().parents[1]
                                             / "examples" / "20_proposal.json", encoding="utf-8").read())
    act = c.build_action(action="dispatch_crew", scope=ex.proposed_actions[0].scope, params={"cause": "outage"},
                         rationale="r", expires_at=T + timedelta(hours=4), incident_id=ex.incident_id,
                         incident_version=ex.incident_version, evidence_version=ex.evidence_version)
    data = ex.model_dump(mode="json")
    data["proposed_actions"] = [act.model_dump(mode="json")]
    data["evidence_ids"] = sorted({*data["evidence_ids"], *evidence})
    data["ranked_actions"] = [r.model_dump(mode="json") if hasattr(r, "model_dump") else r for r in ranked]
    return act, data


def test_a_ranked_action_must_be_one_of_the_proposed_actions():
    act, data = _proposal([])
    data["ranked_actions"] = [_ranked(act.action_hash).model_dump(mode="json")]
    assert c.Proposal.model_validate(data).ranked_actions[0].rank == 1
    data["ranked_actions"] = [_ranked("sha256:" + "a" * 64).model_dump(mode="json")]
    with pytest.raises(ValidationError, match="not one of the proposed actions"):
        c.Proposal.model_validate(data)


def test_ranks_run_one_two_three_and_evidence_must_be_the_cases():
    act, data = _proposal([])
    data["ranked_actions"] = [_ranked(act.action_hash, rank=2).model_dump(mode="json")]
    with pytest.raises(ValidationError, match="numbered 1"):
        c.Proposal.model_validate(data)
    data["ranked_actions"] = [_ranked(act.action_hash, evidence_ids=["E-unknown"]).model_dump(mode="json")]
    with pytest.raises(ValidationError, match="unknown evidence"):
        c.Proposal.model_validate(data)


def test_at_most_four_actions_are_ranked():
    act, data = _proposal([])
    data["ranked_actions"] = [_ranked(act.action_hash).model_dump(mode="json")] * 5
    with pytest.raises(ValidationError):
        c.Proposal.model_validate(data)
