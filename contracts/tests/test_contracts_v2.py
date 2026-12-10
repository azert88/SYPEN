"""Contract v2.0.0: rules that the report requires and v1.0.0 could not express."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import energymind_contracts as c

EX = Path(__file__).resolve().parents[1] / "examples"


def load(name: str) -> dict:
    return json.loads((EX / f"{name}.json").read_text(encoding="utf-8"))


def proposal_data(**over) -> dict:
    d = load("20_proposal")
    d.update(over)
    return d


def action(p: c.Proposal, name: str, channels=("v",)) -> dict:
    return c.build_action(
        action=name, scope=c.ActionScope(node_id="H12", channels=list(channels)), params={}, rationale="x",
        expires_at=p.created_at, incident_id=p.incident_id, incident_version=p.incident_version,
        evidence_version=p.evidence_version).model_dump(mode="json")


def hyp(kind, status="open", channel=None, support=("E92",), contra=()):
    return {"kind": kind, "channel": channel, "status": status, "supporting_evidence_ids": list(support),
            "contradicting_evidence_ids": list(contra), "note": ""}


def test_contract_version_is_2():
    # 2.x: additive changes only (2.1.0 adds GridContext, CheckCapabilities, WindowManifest, estimates, CaseReference)
    major, minor, _ = c.CONTRACT_VERSION.split(".")
    assert major == "2" and int(minor) >= 1


def test_quarantine_rejected_while_grid_hypothesis_open():
    base = c.Proposal.model_validate(load("20_proposal"))
    d = proposal_data(
        hypotheses=[hyp("grid_voltage_event"), hyp("sensor_bias", channel="v")],
        proposed_actions=[action(base, "quarantine_channel")])
    with pytest.raises(ValidationError, match="grid"):
        c.Proposal.model_validate(d)


def test_advisory_estimate_also_rejected_while_grid_hypothesis_open():
    base = c.Proposal.model_validate(load("20_proposal"))
    d = proposal_data(
        hypotheses=[hyp("grid_voltage_event"), hyp("sensor_bias", channel="v")],
        proposed_actions=[action(base, "advisory_estimate")])
    with pytest.raises(ValidationError, match="grid"):
        c.Proposal.model_validate(d)


def test_quarantine_allowed_once_grid_family_is_eliminated():
    base = c.Proposal.model_validate(load("20_proposal"))
    d = proposal_data(
        hypotheses=[hyp("grid_voltage_event", "eliminated", support=(), contra=("E94",)),
                    hyp("sensor_bias", channel="v")],
        proposed_actions=[action(base, "quarantine_channel")], escalation_reason="none", status="proposed")
    assert c.Proposal.model_validate(d).proposed_actions[0].action == "quarantine_channel"


def test_benign_single_supported_hypothesis_allows_no_action():
    d = proposal_data(
        hypotheses=[hyp("benign_new_load", "supported"),
                    hyp("grid_voltage_event", "eliminated", support=(), contra=("E94",))],
        proposed_actions=[], escalation_reason="none", status="proposed")
    assert c.Proposal.model_validate(d).proposed_actions == []


def test_no_action_rejected_while_measurement_hypothesis_open():
    d = proposal_data(hypotheses=[hyp("sensor_bias", channel="v")], proposed_actions=[],
                      escalation_reason="none", status="proposed")
    with pytest.raises(ValidationError, match="no action"):
        c.Proposal.model_validate(d)


def test_same_family_ambiguity_needs_no_escalation():
    d = proposal_data(
        hypotheses=[hyp("sensor_bias", channel="v"), hyp("sensor_scale", channel="v")],
        escalation_reason="none", status="proposed")
    d["proposed_actions"] = [d["proposed_actions"][0]]  # flag_sample only
    assert c.Proposal.model_validate(d).escalation_reason == "none"


def test_two_families_open_still_need_an_escalation_reason():
    d = proposal_data(escalation_reason="none", status="proposed")
    with pytest.raises(ValidationError, match="escalation_reason"):
        c.Proposal.model_validate(d)


def test_every_injected_subtype_maps_to_a_hypothesis():
    kinds = {k.value for k in c.HypothesisKind}
    assert set(c.SUBTYPE_TO_KIND) == {
        "bias", "drift", "scale", "noise", "frozen", "dropout", "delay", "replay", "falsified",
        "voltage_sag", "outage", "demand_step", "duty_cycle", "phase_imbalance",
        "benign_new_load", "benign_pv_ramp"}
    assert set(c.SUBTYPE_TO_KIND.values()) <= kinds


def test_every_hypothesis_has_a_family():
    assert {k.value for k in c.HypothesisKind} == set(c.HYPOTHESIS_FAMILY)
    assert c.families_of(["sensor_bias:v", "grid_voltage_event"]) == {"measurement", "grid"}


def test_override_requires_action_and_reason():
    with pytest.raises(ValidationError):
        c.ResumeRequest(approval_id="A1", action_hash="sha256:" + "a" * 64, expected_incident_version=1,
                        decision="overridden", reason="x")
    base = c.Proposal.model_validate(load("20_proposal"))
    ok = c.ResumeRequest(approval_id="A1", action_hash="sha256:" + "a" * 64, expected_incident_version=1,
                         decision="overridden", reason="x",
                         override_action=c.ProposedAction.model_validate(action(base, "flag_sample")))
    assert ok.override_action.action == "flag_sample"


def test_expired_decision_exists_on_resume_but_not_on_approval():
    c.ResumeRequest(approval_id="SWEEP-1", action_hash="sha256:" + "a" * 64, expected_incident_version=1,
                    decision="expired")
    rec = load("40_approval_record")
    rec["decision"] = "expired"
    with pytest.raises(ValidationError):
        c.ApprovalRecord.model_validate(rec)


def test_unknown_policy_inputs_are_not_reassuring():
    r = c.PolicyRequest.model_validate(load("30_policy_request_1"))
    assert r.novel_regime is None and r.repeat_count == 0


def test_confidence_component_none_means_unknown_never_one():
    comp = c.ConfidenceComponents()
    assert comp.surprise is None and comp.cause is None and comp.localisation is None and comp.inputs is None


def test_case_candidate_has_no_identity_fields():
    assert not {"node_id", "house_id", "start", "end"} & set(c.CaseCandidate.model_fields)


def test_reviewed_outcome_needs_a_reviewer_and_a_known_cause():
    c.ReviewedOutcome(outcome_id="O1", incident_id="I17", incident_version=3, verified_cause="sensor_bias",
                      evidence_ids=["E92"], reviewer_id="op-01", source="inspection",
                      decided_at="2026-07-15T10:00:00Z")
    with pytest.raises(ValidationError):
        c.ReviewedOutcome(outcome_id="O1", incident_id="I17", incident_version=3, verified_cause="mystery",
                          evidence_ids=["E92"], reviewer_id="op-01", source="inspection",
                          decided_at="2026-07-15T10:00:00Z")


def test_case_hit_records_gate_state():
    cert = load("14_tool_evidence_certificate")
    assert cert["hits"][0]["staged_gate_passed"] is False


def test_cross_check_rejects_changed_confidence_components():
    req = c.InvestigationRequest.model_validate(load("01_investigation_request"))
    d = proposal_data(confidence_components={"surprise": 0.9, "cause": None, "localisation": None, "inputs": None})
    assert any("confidence_components" in e for e in c.proposal_violations(c.Proposal.model_validate(d), req))


def test_every_public_contract_model_is_exported():
    import importlib
    import inspect
    import pkgutil

    import energymind_contracts as pkg
    from energymind_contracts.common import ContractModel
    missing = []
    for mod in pkgutil.iter_modules(pkg.__path__):
        m = importlib.import_module(f"energymind_contracts.{mod.name}")
        for name, obj in inspect.getmembers(m, inspect.isclass):
            if (issubclass(obj, ContractModel) and obj is not ContractModel  # the base class is not a message
                    and obj.__module__ == m.__name__ and not hasattr(pkg, name)):
                missing.append(name)
    assert missing == []
