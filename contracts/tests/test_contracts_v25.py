"""Contract 2.5.0 (additive, 2026-11-18): an incident may be opened by a physics lead, without a detector verdict.
`IncidentSnapshot.leads` carries the leads; `IncidentSnapshot.origin` tells where the case came from;
`PolicyRequest.lead_basis` tells the policy whether the case is scored, physics-only or model-only."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

import energymind_contracts as c
from test_contracts_v2 import load

T0 = datetime(2026, 7, 14, 17, 0, tzinfo=timezone.utc)
EV = "sha256:" + "0" * 64


def lead(node="H07", origin="physics"):
    return c.LeadRef(node_id=node, start=T0, end=T0 + timedelta(minutes=15), origin=origin,
                     law_evidence_id="EV-L-1", violated_laws=["L1_meter_consistency"], channels=["s"])


def incident(verdicts=(), leads=(), nodes=("H07",)):
    return c.IncidentSnapshot(incident_id="INC-F1-0001", incident_version=1, evidence_version=EV,
                              node_ids=list(nodes), opened_at=T0, verdicts=list(verdicts), leads=list(leads))


def a_verdict(incident_id="INC-F1-0001", node="H07"):
    d = load("02_verdict")
    d.update(incident_id=incident_id, node_id=node)
    return c.VerdictV1.model_validate(d)


def test_version():
    assert tuple(map(int, c.CONTRACT_VERSION.split("."))) >= (2, 5, 0)      # 2.5.0 or a later additive version


def test_incident_with_physics_lead_only_is_valid():
    inc = incident(leads=[lead()])
    assert inc.verdicts == []
    assert inc.origin == "physics"
    assert inc.leads[0].law_evidence_id == "EV-L-1"


def test_incident_needs_a_verdict_or_a_lead():
    with pytest.raises(ValidationError):
        incident()


def test_lead_node_must_be_in_node_ids():
    with pytest.raises(ValidationError):
        incident(leads=[lead(node="H99")], nodes=("H07",))


def test_origin_both_when_physics_lead_and_verdict():
    inc = incident(verdicts=[a_verdict()], leads=[lead()])
    assert inc.origin == "both"


def test_origin_model_without_a_physics_lead():
    assert incident(verdicts=[a_verdict()]).origin == "model"
    assert incident(verdicts=[a_verdict()], leads=[lead(origin="model")]).origin == "model"


def test_a_verdict_of_another_incident_is_still_refused():
    with pytest.raises(ValidationError):
        incident(verdicts=[a_verdict(incident_id="INC-F1-0002")], leads=[lead()])


def test_policy_request_lead_basis_defaults_to_scored():
    d = load("30_policy_request_1")
    d.pop("lead_basis", None)
    assert c.PolicyRequest.model_validate(d).lead_basis == "scored"
    d["lead_basis"] = "physics_unscored"
    assert c.PolicyRequest.model_validate(d).lead_basis == "physics_unscored"
    d["lead_basis"] = "bogus"
    with pytest.raises(ValidationError):
        c.PolicyRequest.model_validate(d)


def test_v24_incident_json_still_parses():
    req = c.InvestigationRequest.model_validate(load("01_investigation_request"))
    assert req.incident.leads == [] and req.incident.origin == "model"
    assert len(req.incident.verdicts) == 1


def test_physics_lead_example_validates_and_is_physics():
    req = c.InvestigationRequest.model_validate(load("02b_incident_physics_lead"))
    assert req.incident.verdicts == [] and req.incident.origin == "physics"


def _physics_request():
    req = c.InvestigationRequest.model_validate(load("01_investigation_request"))
    inc = req.incident.model_copy(update={"verdicts": [], "leads": [lead(node=req.incident.node_ids[0])]})
    return req.model_copy(update={"incident": inc})


def test_proposal_violations_accepts_a_physics_only_case():
    """No verdict to copy from: the proposal is unresolved with the 0.0 policy floor and no components."""
    req = _physics_request()
    d = load("20_proposal")
    d.update(incident_id=req.incident.incident_id, incident_version=req.incident.incident_version,
             evidence_version=req.incident.evidence_version, verdict_label="unresolved", confidence=0.0,
             confidence_components=None, escalation_reason="low_confidence")
    assert c.proposal_violations(c.Proposal.model_validate(d), req) == []
    d["confidence"] = 0.7
    assert any("confidence" in e for e in c.proposal_violations(c.Proposal.model_validate(d), req))
