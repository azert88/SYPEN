"""Approval service (Task 9) and shared case library (Task 11)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

import energymind_contracts as c
from energymind_services.approvals.app import ApprovalService
from energymind_services.approvals.app import create_app as approvals_app
from energymind_services.cases.app import CaseLibrary
from energymind_services.cases.app import create_app as cases_app
from energymind_services.common import ScopeVerifier

H = "sha256:" + "ab" * 32
NOW = datetime.now(timezone.utc)


class RecordingAgent:
    """Test double for the agent's resume endpoint: records calls, can be 'down'."""

    def __init__(self):
        self.calls, self.down = [], False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("agent down")
        self.calls.append((request.url.path, request.headers.get("x-api-key"), request.read()))
        return httpx.Response(200, json={"state": "closed"})


@pytest.fixture()
def approvals(tmp_path):
    agent = RecordingAgent()
    svc = ApprovalService(tmp_path, agent_url="http://agent", agent_key="appr-key",
                          http=httpx.Client(transport=httpx.MockTransport(agent)))
    return TestClient(approvals_app(svc, operators={"key-1": "op-1", "key-2": "op-2"})), agent, svc


def decision(**kw):
    base = {"investigation_id": "INV-1", "incident_id": "INC-1", "incident_version": 3, "action_hash": H,
            "decision": "approved", "reason": ""}
    return {**base, **kw}


def test_reject_or_override_without_a_reason_is_refused(approvals):
    client, agent, _ = approvals
    assert client.post("/v1/approvals", json=decision(decision="rejected"), headers={"X-API-Key": "key-1"}).status_code == 400
    assert client.post("/v1/approvals", json=decision(decision="overridden", reason="x"),
                       headers={"X-API-Key": "key-1"}).status_code == 400          # no replacement action
    assert agent.calls == []


def test_operator_id_comes_from_the_key_not_the_body(approvals):
    client, agent, _ = approvals
    r = client.post("/v1/approvals", json={**decision(), "operator_id": "op-2"}, headers={"X-API-Key": "key-1"}).json()
    assert r["approval"]["operator_id"] == "op-1" and r["delivered"]
    assert client.post("/v1/approvals", json=decision(), headers={"X-API-Key": "nope"}).status_code == 401


def test_approval_is_delivered_with_the_approvals_key_and_tied_to_hash_and_version(approvals):
    client, agent, _ = approvals
    r = client.post("/v1/approvals", json=decision(), headers={"X-API-Key": "key-1"}).json()
    path, key, body = agent.calls[0]
    resume = c.ResumeRequest.model_validate_json(body)
    assert path == "/v1/investigations/INV-1/resume" and key == "appr-key"
    assert resume.action_hash == H and resume.expected_incident_version == 3
    rec = c.ApprovalRecord.model_validate(client.get(f"/v1/approvals/{r['approval']['approval_id']}").json())
    assert rec.action_hash == H and rec.incident_version == 3


def test_agent_down_keeps_the_record_and_redelivers_once(approvals):
    client, agent, svc = approvals
    agent.down = True
    r = client.post("/v1/approvals", json=decision(), headers={"X-API-Key": "key-1"}).json()
    assert r["delivered"] is False and agent.calls == []
    agent.down = False
    assert client.post("/v1/admin/redeliver").json()["delivered"] == 1
    assert client.post("/v1/admin/redeliver").json()["delivered"] == 0           # delivered once
    assert len(agent.calls) == 1


def test_two_operators_race_one_wins(approvals):
    client, agent, _ = approvals
    a = client.post("/v1/approvals", json=decision(), headers={"X-API-Key": "key-1"})
    b = client.post("/v1/approvals", json=decision(decision="rejected", reason="no"), headers={"X-API-Key": "key-2"})
    assert a.status_code == 200 and b.status_code == 409 and len(agent.calls) == 1


# ------------------------------------------------------------------ cases
@pytest.fixture()
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("EMS_CURATION_KEY", "cur-k")
    lib = CaseLibrary(tmp_path)
    return TestClient(cases_app(lib, ScopeVerifier(b"s"), reviewers={"rev-k": "rev-1"})), lib


def cand(cid="K1", cause="sensor_bias", eq="smart-3ph", sig=None, days=30):
    return c.CaseCandidate(candidate_id=cid, outcome_id=f"O-{cid}", equipment_class=eq, verified_cause=cause,
                           supported_checks=["neighbour_voltage_consistency"], proposed_scope="epoch:2026-Q4/equipment:x",
                           expires_at=NOW + timedelta(days=days),
                           signature=sig or {"label_measurement": 1.0, "res_neighbour_voltage_consistency": 0.4}
                           ).model_dump(mode="json")


def query(client, eq="smart-3ph", sig=None):
    import base64, hashlib, hmac, json, time
    body = {"i": "I", "v": 1, "n": ["house_07"], "f": None, "x": time.time() + 60}
    p = base64.urlsafe_b64encode(json.dumps(body, sort_keys=True).encode()).decode().rstrip("=")
    tok = f"scope.{p}.{hmac.new(b's', p.encode(), hashlib.sha256).hexdigest()}"
    q = {"incident_id": "INC-9", "incident_version": 1, "signature": sig or {"label_measurement": 1.0,
         "res_neighbour_voltage_consistency": 0.5}, "equipment_class": eq, "top_k": 3, "scope_token": tok}
    return c.EvidenceCertificate.model_validate(client.post("/v1/retrieval/evidence", json=q).json())


def approve(client, cid="K1"):
    return client.post(f"/v1/cases/candidates/{cid}/review", json={"decision": "approve", "scope": "feeder:FDR-1"},
                       headers={"X-API-Key": "rev-k"}).json()["case_reference"]


def test_only_reviewed_cards_are_returned(library):
    client, _ = library
    assert client.post("/v1/cases/candidates", json=cand(), headers={"X-API-Key": "cur-k"}).json()["status"] == "pending"
    assert query(client).hits == []
    ref = c.CaseReference.model_validate(approve(client))
    hits = query(client).hits
    assert [h.case_id for h in hits] == [ref.case_id] and hits[0].review_status == "approved"


def test_revocation_blocks_retrieval_at_once(library):
    client, lib = library
    client.post("/v1/cases/candidates", json=cand(), headers={"X-API-Key": "cur-k"})
    ref = approve(client)
    r = client.post(f"/v1/cases/{ref['case_id']}/revoke", json={"reason": "wrong label"}, headers={"X-API-Key": "rev-k"})
    assert c.CaseReference.model_validate(r.json()).status == "revoked"
    assert query(client).hits == [] and lib.kv.get("cases", ref["case_id"]) is not None   # references are kept


def test_expired_card_is_not_returned(library):
    client, lib = library
    client.post("/v1/cases/candidates", json=cand(), headers={"X-API-Key": "cur-k"})
    ref = approve(client)
    case = lib.kv.get("cases", ref["case_id"])
    lib.kv.put("cases", ref["case_id"], {**case, "valid_until": (NOW - timedelta(days=1)).isoformat()})
    assert query(client).hits == []


def test_other_equipment_class_is_refused(library):
    client, _ = library
    client.post("/v1/cases/candidates", json=cand(), headers={"X-API-Key": "cur-k"})
    approve(client)
    assert query(client, eq="smart-1ph").hits == []


def test_duplicate_candidate_is_merged(library):
    client, _ = library
    client.post("/v1/cases/candidates", json=cand("K1"), headers={"X-API-Key": "cur-k"})
    r = client.post("/v1/cases/candidates", json=cand("K2"), headers={"X-API-Key": "cur-k"}).json()
    assert r == {"status": "duplicate", "of": "K1"}


def test_card_with_an_identity_in_its_signature_is_refused(library):
    client, _ = library
    bad = {**cand(), "signature": {"house_07_voltage": 1.0}}      # raw JSON: the contract refuses it at once
    with pytest.raises(ValueError):
        c.CaseCandidate.model_validate(bad)
    assert client.post("/v1/cases/candidates", json=bad, headers={"X-API-Key": "cur-k"}).status_code == 422


def test_gate_closed_card_is_never_shown_as_usable(library):
    client, _ = library
    client.post("/v1/cases/candidates", json=cand(sig={"label_measurement": 1.0, "res_a_b": 1.0, "res_c_d": 2.0,
                                                       "res_e_f": 3.0}), headers={"X-API-Key": "cur-k"})
    approve(client)
    hits = query(client, sig={"label_measurement": 1.0}).hits    # the house can only test 1 of the card's 4 features
    assert hits and hits[0].staged_gate_passed is False


def test_the_library_keeps_the_origin_on_the_published_card(library):
    client, _ = library
    body = {**cand("K-sim"), "origin": "simulated_inspection"}
    assert client.post("/v1/cases/candidates", json=body, headers={"X-API-Key": "cur-k"}).json()["status"] == "pending"
    ref = approve(client, "K-sim")
    assert ref["origin"] == "simulated_inspection"
    assert any(e["origin"] == "simulated_inspection" for e in client.get("/v1/cases/events").json())
