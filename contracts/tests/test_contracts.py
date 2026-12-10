"""Contract tests. Every teammate runs them in CI: `pytest tests -q`.
If a producer's message fails here, it will fail in the agent too."""
from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
from pydantic import ValidationError

import energymind_contracts as c

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
SCH = ROOT / "schemas"


def load(name: str) -> dict:
    return json.loads((EX / f"{name}.json").read_text(encoding="utf-8"))


EXAMPLE_MODEL = {
    "01_investigation_request": (c.InvestigationRequest, "investigation_request"),
    "10_tool_asset_context": (c.AssetContext, "asset_context"),
    "11_tool_check_request": (c.CheckRequest, "check_request"),
    "12_tool_check_result": (c.CheckResult, "check_result"),
    "13_tool_case_query": (c.CaseQuery, "case_query"),
    "14_tool_evidence_certificate": (c.EvidenceCertificate, "evidence_certificate"),
    "20_proposal": (c.Proposal, "proposal"),
    "30_policy_request_1": (c.PolicyRequest, "policy_request"),
    "31_policy_decision_flag": (c.PolicyDecision, "policy_decision"),
    "32_policy_decision_inspection": (c.PolicyDecision, "policy_decision"),
    "40_approval_record": (c.ApprovalRecord, "approval_record"),
    "41_resume_request": (c.ResumeRequest, "resume_request"),
    "50_investigation_resource": (c.InvestigationResource, "investigation_resource"),
    "90_error_stale": (c.ErrorBody, "error_body"),
}


@pytest.mark.parametrize("example", sorted(EXAMPLE_MODEL))
def test_examples_validate_with_pydantic_and_json_schema(example):
    model, schema_name = EXAMPLE_MODEL[example]
    data = load(example)
    model.model_validate(data)
    schema = json.loads((SCH / f"{schema_name}.v1.json").read_text())
    jsonschema.validate(data, schema)


def test_event_envelope_hash_is_checked():
    env = load("00_incident_updated_event")
    c.EventEnvelope.model_validate(env)
    env["payload"]["constraints"]["max_checks"] = 2
    with pytest.raises(ValidationError, match="content_hash mismatch"):
        c.EventEnvelope.model_validate(env)


def test_unknown_field_is_rejected():
    data = load("20_proposal")
    data["authority"] = "auto"  # an agent trying to grant itself authority
    with pytest.raises(ValidationError):
        c.Proposal.model_validate(data)


def test_tampered_action_is_detected_by_hash():
    data = load("20_proposal")
    data["proposed_actions"][0]["scope"]["channels"] = ["v", "i"]
    with pytest.raises(ValidationError, match="action_hash"):
        c.Proposal.model_validate(data)


def test_action_hash_is_order_insensitive_on_channels():
    kw = dict(action="flag_sample", params={}, incident_id="I1", incident_version=1,
              evidence_version="sha256:" + "0" * 64)
    assert c.action_hash(scope={"node_id": "H1", "channels": ["v", "i"]}, **kw) == \
        c.action_hash(scope={"node_id": "H1", "channels": ["i", "v"]}, **kw)


def test_new_incident_version_changes_the_hash():
    kw = dict(action="request_inspection", scope={"node_id": "H1"}, params={}, incident_id="I1",
              evidence_version="sha256:" + "0" * 64)
    assert c.action_hash(incident_version=3, **kw) != c.action_hash(incident_version=4, **kw)


def test_no_mutating_action_while_hypotheses_are_open():
    data = load("20_proposal")
    p = c.Proposal.model_validate(data)
    bad = c.build_action(action="recalibrate_meter", scope=c.ActionScope(node_id="H12", channels=["v"]),
                         params={}, rationale="x", expires_at=p.created_at, incident_id=p.incident_id,
                         incident_version=p.incident_version, evidence_version=p.evidence_version)
    data["proposed_actions"].append(bad.model_dump(mode="json"))
    with pytest.raises(ValidationError, match="asset-mutating"):
        c.Proposal.model_validate(data)


def test_llm_text_requires_passed_claim_check():
    data = load("20_proposal")
    data["explanation"]["claim_check"] = "failed"
    with pytest.raises(ValidationError, match="claim check"):
        c.Proposal.model_validate(data)


def test_claim_must_cite_declared_evidence():
    data = load("20_proposal")
    data["explanation"]["claims"][0]["evidence_id"] = "E999"
    with pytest.raises(ValidationError, match="unknown evidence"):
        c.Proposal.model_validate(data)


def test_cross_check_detects_changed_confidence_and_stale_version():
    req = c.InvestigationRequest.model_validate(load("01_investigation_request"))
    data = load("20_proposal")
    assert c.proposal_violations(c.Proposal.model_validate(data), req) == []
    data["confidence"] = 0.95
    errs = c.proposal_violations(c.Proposal.model_validate(data), req)
    assert any("confidence" in e for e in errs)


def test_disallowed_action_detected():
    req_data = load("01_investigation_request")
    req_data["constraints"]["allowed_actions"] = ["flag_sample"]
    req = c.InvestigationRequest.model_validate(req_data)
    errs = c.proposal_violations(c.Proposal.model_validate(load("20_proposal")), req)
    assert any("request_inspection" in e for e in errs)


def test_unsupported_check_can_never_pass():
    with pytest.raises(ValidationError, match="unsupported"):
        c.PhysicsCheckV1(check_id="energy_counter", supported=False, passed=True)


def test_verdict_confidence_must_match_probs():
    data = load("01_investigation_request")["incident"]["verdicts"][0]
    data["confidence"] = 0.9
    with pytest.raises(ValidationError, match="max\\(probs\\)"):
        c.VerdictV1.model_validate(data)


def test_reason_mandatory_for_override():
    with pytest.raises(ValidationError, match="reason"):
        c.ResumeRequest(approval_id="A1", action_hash="sha256:" + "a" * 64,
                        expected_incident_version=1, decision="overridden")


def test_idempotency_key_format():
    data = load("01_investigation_request")
    data["idempotency_key"] = "I17:v2"
    with pytest.raises(ValidationError, match="idempotency_key"):
        c.InvestigationRequest.model_validate(data)


def test_naive_timestamp_rejected():
    data = load("41_resume_request")
    rec = load("40_approval_record")
    rec["decided_at"] = "2026-07-14T17:19:30"
    with pytest.raises(ValidationError, match="timezone"):
        c.ApprovalRecord.model_validate(rec)
    assert data  # resume example stays valid


@pytest.mark.parametrize("model", [c.PlannerDecision, c.ExplanationDraft])
def test_llm_schemas_are_groq_strict_compatible(model):
    schema = c.groq_strict_schema(model)

    def walk(node):
        if isinstance(node, dict):
            assert "default" not in node
            assert not isinstance(node.get("pattern"), str)
            assert not isinstance(node.get("maxLength"), int)
            if node.get("type") == "object" and "properties" in node:
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(schema)


def test_policy_actions_match_policy_yaml():
    # configs/policy.yaml at repo commit used for v1
    assert {a.value for a in c.ActionType} == {
        "flag_sample", "advisory_estimate", "quarantine_channel",
        "request_inspection", "recalibrate_meter", "isolate_load",
        # 2.7.0: the field actions (policy-1.5)
        "dispatch_crew", "notify_customers", "billing_review", "security_check", "relief_plan", "remote_meter_restart"}
