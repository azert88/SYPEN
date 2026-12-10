"""Secure Noosphere cards through the service: approval roles, sealed cards, alerts for the technical manager, the
ledger, the demo controls, and `search_cases` reading only cards that verify."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import energymind_contracts as c
from energymind_agent.adapters.policy_file import PolicyFilePort as LocalPolicyPort
from energymind_agent.coordination.policy import load_policy
from energymind_agent.infra.clock import FakeClock
from energymind_agent.infra.config import Settings
from energymind_agent.infra.gateway import Ports
from energymind_agent.service.app import create_app
from energymind_knowledge.cardvault import KeyStore, MemoryKeys
from energymind_knowledge.sealed_index import SealedIndex
from energymind_knowledge.vault import Vault
from energymind_knowledge.vaultstore import MemoryVaultStore, VaultUnavailable

from doubles import FakeApprovals, FakeWorld
from helpers import NOW, POLICY_PATH
from test_service import DET, KEYS, verdict_body

OPR, OPS = {"X-API-Key": "k-operator"}, {"X-API-Key": "k-ops"}
CLI, TECH, INS = {"X-API-Key": "k-client"}, {"X-API-Key": "k-tech"}, {"X-API-Key": "k-inspector"}
HOUSES = ["H1", "H2", "H3"]


def build(tmp_path, *, with_vault=True, k=3, catalogue=None, **settings_kw):
    clock = FakeClock(NOW)
    world = FakeWorld(truth="sensor_bias", clock=clock)
    policy = load_policy(POLICY_PATH)
    roles = {"operator_api_key": "k-operator", "client_api_key": "k-client", "tech_manager_api_key": "k-tech",
             "inspector_api_key": "k-inspector"}
    settings = Settings(data_dir=str(tmp_path), hmac_secret="service-test-secret", llm_enabled=False, groq_api_key=None,
                        **{**KEYS, **roles, **settings_kw})
    ports = Ports(context=world, evidence=world, checks=world, simulation=world, retrieval=world,
                  policy=LocalPolicyPort(policy, clock), approvals=FakeApprovals())
    cat = catalogue if catalogue is not None else []
    vault = Vault(MemoryVaultStore(), MemoryKeys(), k=k, now=clock.now, catalogue=lambda: cat,
                  index=SealedIndex(location=":memory:", now=clock.now)) if with_vault else None
    from env import planner_agent
    app = create_app(settings, ports=ports, clock=clock, policy=policy, agent=planner_agent, vault=vault)
    return TestClient(app), app, vault, cat


@pytest.fixture()
def sec(tmp_path):
    return build(tmp_path)


def record_cause(client, cat):
    """A verdict, the agent's proposal, the operator recording the true cause: a candidate card, pending."""
    assert client.post("/v1/verdicts", json=verdict_body(), headers=DET).status_code == 202
    inv = client.get("/v1/platform/incidents", headers=OPR).json()[0]["investigation_id"]
    r = client.post(f"/v1/platform/incidents/{inv}/outcome", json={"verified_cause": "sensor_bias", "source": "operator"},
                    headers=OPR)
    assert r.status_code == 200, r.text
    cand = r.json()["candidate"]
    cat[:] = [(h, cand["signature"]) for h in HOUSES]            # three houses could match it, finely
    return cand


def query(app, sig):
    q = c.CaseQuery(incident_id="INC-x", incident_version=1, signature=sig, equipment_class=None, top_k=3,
                    scope_token="t")
    return app.state.engine.ports.retrieval.query_cases(q)


def publish(client, cid, headers, **kw):
    """Approve, then publish: two decisions by a client or an operator."""
    assert client.post(f"/v1/security/candidates/{cid}/approve", headers=headers).status_code == 200
    return client.post(f"/v1/security/candidates/{cid}/publish", headers=headers, **kw)


@pytest.fixture()
def sealed(sec):
    client, app, vault, cat = sec
    cand = record_cause(client, cat)
    card = publish(client, cand["candidate_id"], CLI)
    assert card.status_code == 200, card.text
    return client, app, vault, cand, card.json()["card_id"]


# ---------------------------------------------------------------- the roles
def test_the_new_roles_authenticate_and_unset_keys_are_nobody(tmp_path):
    client, *_ = build(tmp_path, tech_manager_api_key=None)
    assert client.get("/v1/security/alerts", headers=TECH).status_code == 401      # unset key: fail closed
    assert client.get("/v1/security/alerts", headers=OPS).status_code == 200
    assert client.get("/v1/security/alerts").status_code == 401


def test_alerts_are_for_the_technical_manager_and_admin_only(sec):
    client, *_ = sec
    for who in (TECH, OPS):
        assert client.get("/v1/security/alerts", headers=who).status_code == 200
    for who in (OPR, CLI, DET, INS, {"X-API-Key": "k-approvals"}):
        assert client.get("/v1/security/alerts", headers=who).status_code == 403
        assert client.get("/v1/security/ledger", headers=who).status_code == 403
        assert client.get("/v1/security/ledger/verify", headers=who).status_code == 403
        assert client.get("/v1/security/cards", headers=who).status_code == 403
        assert client.post("/v1/security/alerts/1/ack", headers=who).status_code == 403


def test_the_demo_controls_are_admin_only(sealed):
    client, _, _, _, cid = sealed
    for who in (TECH, OPR, CLI, DET):
        assert client.post("/v1/security/demo/tamper-card", json={"card_id": cid}, headers=who).status_code == 403
        assert client.post("/v1/security/demo/unauthorized-read", json={"card_id": cid, "as_site": "x"},
                           headers=who).status_code == 403
        assert client.post("/v1/security/demo/tamper-ledger", json={"index": 0}, headers=who).status_code == 403
        for path in ("restore-ledger", "restore-card"):
            assert client.post(f"/v1/security/demo/{path}", headers=who).status_code == 403


def test_without_a_vault_the_routes_say_why(tmp_path):
    client, *_ = build(tmp_path, with_vault=False)
    r = client.get("/v1/security/alerts", headers=TECH)
    assert r.status_code == 503 and "EM_NOOSPHERE_DSN" in r.json()["detail"]


def test_a_dsn_that_cannot_be_reached_stops_the_service_at_start(tmp_path):
    keys = tmp_path / "keys"
    KeyStore(keys).generate(["tunis-feeder"])
    with pytest.raises(VaultUnavailable):
        build(tmp_path, with_vault=False, noosphere_dsn="postgresql://nobody:x@127.0.0.1:1/none", keys_dir=str(keys))


def test_a_dsn_without_this_sites_keys_stops_the_service_at_start(tmp_path):
    with pytest.raises(RuntimeError, match="scripts/keys.py"):
        build(tmp_path, with_vault=False, noosphere_dsn="postgresql://u:p@127.0.0.1:1/x", keys_dir=str(tmp_path / "none"))


# ---------------------------------------------------------------- approval
def test_a_detector_verdict_alone_never_makes_a_card(sec):
    client, _, vault, _ = sec
    assert client.post("/v1/verdicts", json=verdict_body(), headers=DET).status_code == 202
    assert vault.store.candidate_list() == [] and vault.store.card_list() == []


def test_a_recorded_cause_waits_as_a_pending_candidate(sec):
    client, _, vault, cat = sec
    cand = record_cause(client, cat)
    assert vault.store.card_list() == []
    rows = client.get("/v1/security/candidates", headers=CLI).json()["candidates"]
    assert [(x["candidate_id"], x["status"]) for x in rows] == [(cand["candidate_id"], "pending")]


def test_only_a_client_or_an_operator_approves(sec):
    client, _, vault, cat = sec
    cid = record_cause(client, cat)["candidate_id"]
    for who in (DET, INS, TECH, OPS, {"X-API-Key": "k-approvals"}):
        assert client.post(f"/v1/security/candidates/{cid}/approve", headers=who).status_code == 403
    assert client.post(f"/v1/security/candidates/{cid}/approve").status_code == 401
    assert vault.store.card_list() == []
    r = client.post(f"/v1/security/candidates/{cid}/approve", headers=OPR)
    assert r.status_code == 200 and r.json()["status"] == "approved" and vault.store.card_list() == []   # nothing shared yet
    for who in (DET, INS, TECH, OPS):
        assert client.post(f"/v1/security/candidates/{cid}/publish", headers=who).status_code == 403
    r = client.post(f"/v1/security/candidates/{cid}/publish", headers=OPR)
    assert r.status_code == 200 and r.json()["status"] == "sealed"
    ledger = client.get("/v1/security/ledger", headers=TECH).json()["entries"]
    assert ledger[0]["event"] == "publish" and ledger[0]["approved_by_role"] == "operator"


def test_the_k_anonymity_population_reads_the_incidents_the_store_really_holds(sec):
    """store_catalogue read none of the coordinator's stored incidents (it validated them as snapshots): k was always 0."""
    from energymind_agent.service.security import store_catalogue
    client, app, _, _ = sec
    assert list(store_catalogue(app.state.store)()) == []
    assert client.post("/v1/verdicts", json=verdict_body(), headers=DET).status_code == 202
    got = list(store_catalogue(app.state.store)())
    assert len(got) == 1 and got[0][0] and got[0][1]           # one house, with its signature
    # an incident with detector verdicts from three houses is three houses seen, not one (the first)
    body = app.state.store.incidents_all()[0]
    v0 = body["verdicts"][0]
    body = {**body, "verdicts": [{**v0, "node_id": h} for h in ("H1", "H2", "H3")]}
    three = type("Fake", (), {"incidents_all": lambda self: [body]})()
    assert sorted(h for h, _ in store_catalogue(three)()) == ["H1", "H2", "H3"]


def test_a_card_that_too_few_houses_could_match_is_refused_with_the_reason(tmp_path):
    client, _, vault, cat = build(tmp_path)
    cand = record_cause(client, cat)
    cat[:] = cat[:1]
    r = publish(client, cand["candidate_id"], CLI)
    assert r.status_code == 422 and "k-anonymity" in r.json()["detail"]
    ev = client.get("/v1/platform/events?after=0", headers=OPR).json()["events"]
    assert any(e["type"] == "card_refused" for e in ev) and vault.store.card_list() == []


def test_declining_needs_a_reason(sec):
    client, _, vault, cat = sec
    cid = record_cause(client, cat)["candidate_id"]
    assert client.post(f"/v1/security/candidates/{cid}/decline", json={}, headers=CLI).status_code == 422
    assert client.post(f"/v1/security/candidates/{cid}/decline", json={"reason": "not typical"}, headers=CLI).status_code == 200
    assert vault.store.candidate_get(cid)["status"] == "declined"


def test_the_card_the_agent_can_read_carries_the_lesson_and_no_identity(sealed):
    client, app, vault, cand, cid = sealed
    hits = query(app, cand["signature"]).hits
    assert [h.case_id for h in hits] == [cid] and hits[0].verified_cause == cand["verified_cause"]
    assert hits[0].review_status == "approved" and hits[0].source_hash.startswith("sha256:")
    stored = json.dumps(vault.store.card_get(cid))
    assert "sensor_bias" not in stored and "house" not in stored


# ---------------------------------------------------------------- search_cases: only verified cards
def test_a_tampered_card_is_never_returned_by_search_cases(sealed):
    client, app, vault, cand, cid = sealed
    assert query(app, cand["signature"]).hits
    r = client.post("/v1/security/demo/tamper-card", json={"card_id": cid}, headers=OPS)
    assert r.status_code == 200 and r.json()["outcome"] == "TAMPERED"
    assert query(app, cand["signature"]).hits == []
    alerts = client.get("/v1/security/alerts", headers=TECH).json()
    assert alerts["open"] >= 1 and alerts["alerts"][0]["kind"] == "integrity" and alerts["alerts"][0]["card_id"] == cid
    assert client.get("/v1/security/alerts", headers=OPR).status_code == 403


def test_a_broken_ledger_returns_no_card_and_alerts(sealed):
    client, app, vault, cand, cid = sealed
    r = client.post("/v1/security/demo/tamper-ledger", json={"index": 0}, headers=OPS)
    assert r.status_code == 200 and r.json()["ok"] is False and r.json()["first_broken"] == 0
    assert query(app, cand["signature"]).hits == []
    v = client.get("/v1/security/ledger/verify", headers=TECH).json()
    assert v["ok"] is False and v["first_broken"] == 0
    assert any(a["outcome"] == "LEDGER_BROKEN" for a in client.get("/v1/security/alerts", headers=TECH).json()["alerts"])


def test_the_demo_tampering_can_be_undone_without_wiping_the_vault(sealed):
    client, app, vault, cand, cid = sealed
    assert client.post("/v1/security/demo/tamper-card", json={"card_id": cid}, headers=OPS).json()["outcome"] == "TAMPERED"
    assert query(app, cand["signature"]).hits == []
    r = client.post("/v1/security/demo/restore-card", headers=OPS)
    assert r.status_code == 200 and r.json()["cards"] == [cid] and r.json()["chain"]["ok"] is True
    assert query(app, cand["signature"]).hits                                # readable again, nothing was wiped
    client.post("/v1/security/demo/tamper-ledger", json={"index": 0}, headers=OPS)
    assert client.get("/v1/security/ledger/verify", headers=TECH).json()["ok"] is False and query(app, cand["signature"]).hits == []
    r = client.post("/v1/security/demo/restore-ledger", headers=OPS)
    assert r.json()["ledger"] == [0] and client.get("/v1/security/ledger/verify", headers=TECH).json()["ok"] is True
    assert query(app, cand["signature"]).hits
    assert [e for e in app.state.audit.read() if e.get("type") == "security_demo" and e.get("action") == "restore"]
    ev = [e["event"] for e in client.get("/v1/security/ledger?limit=100", headers=TECH).json()["entries"]]
    assert "demo_restore" in ev and ev.count("publish") == 1                 # the restore is on the ledger, the card was not re-published


def test_publishing_a_revoked_card_again_seals_nothing_new(sealed):
    client, app, vault, cand, cid = sealed
    client.post("/v1/security/cards/" + cid + "/revoke", json={"reason": "reissue"}, headers=OPR)
    again = vault.publish(cand["candidate_id"], "client")
    assert again["status"] == "revoked" and len(vault.store.card_list()) == 1 and query(app, cand["signature"]).hits == []


def test_an_unauthorized_peer_read_alerts_the_technical_manager(tmp_path):
    client, app, vault, cat = build(tmp_path)
    cand = record_cause(client, cat)
    cid = publish(client, cand["candidate_id"], CLI, json={"recipients": ["sfax-factory"]}).json()["card_id"]
    assert client.post("/v1/security/demo/unauthorized-read", json={"card_id": cid, "as_site": "sfax-factory"},
                       headers=OPS).status_code == 422                       # a recipient: the demo will not fake it
    r = client.post("/v1/security/demo/unauthorized-read", json={"card_id": cid, "as_site": "djerba-microgrid"},
                    headers=OPS)
    assert r.status_code == 200 and r.json()["outcome"] == "UNAUTHORIZED"
    a = client.get("/v1/security/alerts", headers=TECH).json()["alerts"][0]
    assert (a["kind"], a["reader_site"], a["card_id"]) == ("unauthorized_access", "djerba-microgrid", cid)
    assert query(app, cand["signature"]).hits                                # this site's reads still work
    ack = client.post(f"/v1/security/alerts/{a['id']}/ack", headers=TECH)
    assert ack.status_code == 200 and ack.json()["acked_by"] == "tech_manager"
    assert client.get("/v1/security/alerts?open=true", headers=TECH).json()["open"] == 0


# ---------------------------------------------------------------- the console's view
def test_alerts_reach_the_audit_trail_and_the_technical_managers_stream(sealed):
    client, _, _, _, cid = sealed
    client.post("/v1/security/demo/tamper-card", json={"card_id": cid}, headers=OPS)
    trail = client.get("/v1/platform/events?after=0", headers=OPR).json()["events"]
    live = [e for e in trail if e["type"] == "security_alert"]
    assert live and live[0]["alert_kind"] == "integrity" and live[0]["card_id"] == cid
    assert any(e["type"] == "security_demo" and e["action"] == "tamper-card" for e in trail)     # the demo is audited
    r = client.get("/v1/security/stream?key=k-tech&max_events=1")
    assert r.status_code == 200 and r.text.startswith("event: alert") and cid in r.text
    assert client.get("/v1/security/stream?key=k-operator").status_code == 403
    assert client.get("/v1/security/stream?key=nope").status_code == 401


def test_the_noosphere_summary_follows_each_card_and_lists_the_peers(sealed):
    client, app, _, cand, cid = sealed
    query(app, cand["signature"])
    for who in (OPR, CLI, TECH, OPS):
        assert client.get("/v1/security/noosphere/summary", headers=who).status_code == 200
    assert client.get("/v1/security/noosphere/summary", headers=DET).status_code == 403
    s = client.get("/v1/security/noosphere/summary", headers=CLI).json()
    card = s["cards"][0]
    assert card["stage"] == "retrieved" and card["approved_by_role"] == "client" and card["retrieved_count"] == 1
    assert card["fingerprint"] and "tunis-feeder" in card["recipients"] and card["k"] == 3
    assert {p["site"] for p in s["peers"]} >= {"sfax-factory", "djerba-microgrid", "tunis-2"}
    assert s["recent_reads"] and s["recent_reads"][0]["site"] == "tunis-feeder"


def test_recent_reads_are_the_newest_once_the_ledger_passes_one_page(sealed, monkeypatch):
    client, _, vault, _, _ = sealed
    rows = [{"index": i, "event": "read", "site": f"s{i}"} for i in range(600)]
    monkeypatch.setattr(vault, "ledger_page", lambda after=0, limit=50: {
        "entries": rows[after:after + min(limit, 500)], "next": 0, "total": len(rows)})
    s = client.get("/v1/security/noosphere/summary", headers=CLI).json()
    assert [e["site"] for e in s["recent_reads"][:2]] == ["s599", "s598"]


def test_card_integrity_and_a_recording_scan(sealed):
    client, _, vault, _, cid = sealed
    cards = client.get("/v1/security/cards", headers=TECH).json()["cards"]
    assert [(x["card_id"], x["integrity"]) for x in cards] == [(cid, "verified")]
    vault.store.raw_cards()[cid]["sealed"]["nonce"] = "AAAAAAAAAAAAAAAA"
    assert client.get("/v1/security/cards", headers=TECH).json()["cards"][0]["integrity"] == "tampered"
    assert client.get("/v1/security/alerts", headers=TECH).json()["alerts"] == []
    assert client.post("/v1/security/scan", headers=TECH).status_code == 200
    assert len(client.get("/v1/security/alerts", headers=TECH).json()["alerts"]) == 1


def test_the_ledger_is_paged_and_verified(sealed):
    client, app, _, cand, _ = sealed
    for _ in range(3):
        query(app, cand["signature"])
    page = client.get("/v1/security/ledger?after=1&limit=2", headers=TECH).json()
    assert [e["index"] for e in page["entries"]] == [1, 2] and page["total"] == 4 and page["next"] == 3
    assert client.get("/v1/security/ledger/verify", headers=TECH).json()["ok"] is True
    for e in page["entries"]:
        assert "verified_cause" not in json.dumps(e)


# ---------------------------------------------------------------- revoke keeps working
def test_revoking_needs_a_reason_and_stops_retrieval(sealed):
    client, app, vault, cand, cid = sealed
    assert client.post(f"/v1/security/cards/{cid}/revoke", json={}, headers=OPR).status_code == 422
    assert client.post(f"/v1/security/cards/{cid}/revoke", json={"reason": "x"}, headers=DET).status_code == 403
    assert query(app, cand["signature"]).hits
    r = client.post(f"/v1/security/cards/{cid}/revoke", json={"reason": "wrong cause"}, headers=OPR)
    assert r.status_code == 200 and query(app, cand["signature"]).hits == []
    trail = client.get("/v1/platform/events?after=0", headers=OPR).json()["events"]
    assert any(e["type"] == "card_revoked" and e["case_id"] == cid for e in trail)
    assert client.post("/v1/security/cards/N-none/revoke", json={"reason": "x"}, headers=OPR).status_code == 404


def test_an_alert_is_pushed_into_the_platform_live_stream(sealed):
    client, _, _, _, cid = sealed
    client.post("/v1/security/demo/tamper-card", json={"card_id": cid}, headers=OPS)
    rows = len(client.get("/v1/platform/events?after=0", headers=OPR).json()["events"])
    r = client.get(f"/v1/platform/stream?key=k-operator&after=0&budget=0&max_events={rows}")
    assert r.status_code == 200 and '"type": "security_alert"' in r.text and cid in r.text
    assert "ciphertext" not in r.text and "wrapped" not in r.text            # an alert names a card, never its contents


def test_a_key_in_the_streams_query_never_reaches_the_access_log():
    import logging
    from energymind_agent.service.logredact import RedactKey, log_config, redact
    assert redact("GET /v1/security/stream?key=sekret&max_events=1 HTTP/1.1") == "GET /v1/security/stream?key=***&max_events=1 HTTP/1.1"
    rec = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                            ("127.0.0.1:5", "GET", "/v1/platform/stream?after=3&key=sekret", "1.1", 200), None)
    assert RedactKey().filter(rec) and "sekret" not in rec.getMessage() and "after=3" in rec.getMessage()
    assert log_config()["handlers"]["access"]["filters"] == ["redact_key"]      # wired into uvicorn's own access handler


def test_a_card_cannot_be_published_before_it_is_approved(sec):
    client, _, vault, cat = sec
    cid = record_cause(client, cat)["candidate_id"]
    r = client.post(f"/v1/security/candidates/{cid}/publish", headers=OPR)
    assert r.status_code == 409 and "approve it" in r.json()["detail"] and vault.store.card_list() == []
