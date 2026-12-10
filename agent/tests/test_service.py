"""The HTTP service: roles, fail-closed auth, ingestion, approvals, health, metrics, maintenance, shadow mode."""
from __future__ import annotations

from datetime import timedelta

import energymind_contracts as c
import pytest
from fastapi.testclient import TestClient

from energymind_agent.infra.clock import FakeClock
from energymind_agent.infra.config import Settings
from doubles import FakeApprovals, FakeWorld, LocalPolicyPort
from energymind_agent.infra.gateway import Ports
from energymind_agent.coordination.policy import load_policy
from energymind_agent.service.app import create_app

from helpers import NOW, POLICY_PATH
from test_coordinator import phase1_dict

KEYS = {"detector_api_key": "k-detector", "approvals_api_key": "k-approvals", "ops_api_key": "k-ops"}
DET, APP, OPS = ({"X-API-Key": v} for v in ("k-detector", "k-approvals", "k-ops"))


def build(tmp_path, *, truth="sensor_bias", ports_kw=None, **settings_kw):
    clock = FakeClock(NOW)
    world = FakeWorld(truth=truth, clock=clock)
    approvals = FakeApprovals()
    policy = load_policy(POLICY_PATH)
    settings = Settings(data_dir=str(tmp_path), hmac_secret="service-test-secret", llm_enabled=False, groq_api_key=None,
                        **{**KEYS, **settings_kw})
    ports = Ports(context=world, evidence=world, checks=world, simulation=world, retrieval=world,
                  policy=LocalPolicyPort(policy, clock), approvals=approvals, **(ports_kw or {}))
    from env import planner_agent
    app = create_app(settings, ports=ports, clock=clock, policy=policy, agent=planner_agent)
    return TestClient(app), app, clock, approvals, world


def verdict_body(**kw):
    # window 18:00-18:10 Tunis time = 17:00-17:10Z: five minutes old on the test clock (17:15:30Z), so the evidence is fresh
    return {"verdict": phase1_dict(label="unresolved", conf=0.45, evidence_ids=["E92"], start="2026-07-14 18:00:00",
                                   end="2026-07-14 18:10:00",
                                   hypotheses=["sensor_bias:v", "service_connection_fault", "grid_voltage_event"], **kw),
            "feeder_id": "F1", "source_tz": "Africa/Tunis"}


# ---------------- security ----------------
def test_the_service_refuses_to_start_without_api_keys(tmp_path):
    with pytest.raises(RuntimeError, match="api key"):
        create_app(Settings(data_dir=str(tmp_path), hmac_secret="s", groq_api_key=None), ports=Ports())


def test_the_service_refuses_to_start_without_a_scope_secret(tmp_path):
    with pytest.raises(RuntimeError, match="hmac"):
        create_app(Settings(data_dir=str(tmp_path), groq_api_key=None, **KEYS), ports=Ports())


def test_requests_without_a_key_are_401_and_a_wrong_role_is_403(tmp_path):
    client, *_ = build(tmp_path)
    assert client.post("/v1/verdicts", json=verdict_body()).status_code == 401
    assert client.post("/v1/verdicts", json=verdict_body(), headers={"X-API-Key": "nope"}).status_code == 401
    assert client.post("/v1/verdicts", json=verdict_body(), headers=APP).status_code == 403     # approvals cannot ingest
    assert client.get("/v1/incidents/rejected", headers=DET).status_code == 403
    assert client.get("/healthz").status_code == 200                                              # probes need no key


# ---------------- ingestion and investigation ----------------
def test_a_verdict_is_ingested_investigated_and_readable(tmp_path):
    client, *_ = build(tmp_path)
    r = client.post("/v1/verdicts", json=verdict_body(), headers=DET)
    assert r.status_code == 202
    body = r.json()
    got = client.get(f"/v1/investigations/{body['investigation_id']}", headers=DET)
    assert got.status_code == 200
    res = c.InvestigationResource.model_validate(got.json())
    assert res.state == "awaiting_approval" and res.proposal is not None and res.checks_used == 1
    assert [a.action for a in res.proposal.proposed_actions] == ["flag_sample", "request_inspection"]


def test_a_normal_verdict_opens_no_incident(tmp_path):
    client, *_ = build(tmp_path)
    body = {"verdict": phase1_dict(label="normal", conf=0.9), "feeder_id": "F1", "source_tz": "UTC"}
    r = client.post("/v1/verdicts", json=body, headers=DET)
    assert r.status_code == 200 and r.json()["incident_id"] is None


def test_an_invalid_verdict_is_422_and_stays_visible_to_operators(tmp_path):
    client, *_ = build(tmp_path)
    r = client.post("/v1/verdicts", json={"verdict": {"node_id": "H1", "label": "banana"}, "feeder_id": "F1",
                                          "source_tz": "UTC"}, headers=DET)
    assert r.status_code == 422
    rej = client.get("/v1/incidents/rejected", headers=OPS).json()
    assert len(rej) == 1 and rej[0]["raw"]["node_id"] == "H1" and rej[0]["reason"]


def test_an_unknown_investigation_is_404_with_the_contract_error_body(tmp_path):
    client, *_ = build(tmp_path)
    r = client.get("/v1/investigations/INV-NOPE-1", headers=DET)
    assert r.status_code == 404 and c.ErrorBody.model_validate(r.json()).error.code == "NOT_FOUND"


# ---------------- approvals ----------------
def approve(client, approvals, clock, res, name="request_inspection", decision="approved", **kw):
    h = next(a.action_hash for a in res.proposal.proposed_actions if a.action == name)
    inc = res.incident_id
    approvals.put(c.ApprovalRecord(
        approval_id=kw.get("approval_id", "A1"), incident_id=inc, incident_version=res.incident_version, action_hash=h,
        decision=decision, operator_id="op-1", reason=kw.get("reason", ""), decided_at=clock.now(),
        expires_at=clock.now() + timedelta(hours=2)))
    return client.post(f"/v1/investigations/{res.investigation_id}/resume", headers=APP, json={
        "approval_id": kw.get("approval_id", "A1"), "action_hash": h, "expected_incident_version": res.incident_version,
        "decision": decision, "reason": kw.get("reason", "")})


def started(client):
    b = client.post("/v1/verdicts", json=verdict_body(), headers=DET).json()
    return c.InvestigationResource.model_validate(client.get(f"/v1/investigations/{b['investigation_id']}", headers=DET).json())


def test_only_the_approval_service_can_resume_and_an_approval_closes_the_investigation(tmp_path):
    client, _, clock, approvals, _ = build(tmp_path)
    res = started(client)
    h = res.pending_approval_action_hashes[0]
    body = {"approval_id": "A1", "action_hash": h, "expected_incident_version": res.incident_version, "decision": "approved"}
    assert client.post(f"/v1/investigations/{res.investigation_id}/resume", json=body, headers=DET).status_code == 403
    r = approve(client, approvals, clock, res)
    assert r.status_code == 200 and r.json()["state"] == "closed"


def test_a_stale_approval_is_409_with_versions_in_the_error_body(tmp_path):
    client, app, clock, approvals, _ = build(tmp_path)
    res = started(client)
    app.state.store.register_version(res.incident_id, res.incident_version + 1)
    r = approve(client, approvals, clock, res)
    err = c.ErrorBody.model_validate(r.json()).error
    assert r.status_code == 409 and err.code == "STALE_INCIDENT" and err.current_version == res.incident_version + 1


def test_a_resume_without_an_approval_record_is_refused(tmp_path):
    client, _, clock, approvals, _ = build(tmp_path)
    res = started(client)
    h = res.pending_approval_action_hashes[0]
    r = client.post(f"/v1/investigations/{res.investigation_id}/resume", headers=APP, json={
        "approval_id": "GHOST", "action_hash": h, "expected_incident_version": res.incident_version,
        "decision": "approved"})
    assert r.status_code == 409 and c.ErrorBody.model_validate(r.json()).error.code == "PRECONDITION_FAILED"


def test_a_malformed_resume_body_is_422(tmp_path):
    client, *_ = build(tmp_path)
    res = started(client)
    r = client.post(f"/v1/investigations/{res.investigation_id}/resume", headers=APP,
                    json={"approval_id": "A", "action_hash": "nope", "expected_incident_version": 1, "decision": "approved"})
    assert r.status_code == 422


# ---------------- health, metrics, maintenance ----------------
def test_readiness_reflects_the_state_of_the_audit_chain(tmp_path):
    client, app, *_ = build(tmp_path)
    assert client.get("/readyz").status_code == 200
    started(client)
    assert client.get("/readyz").status_code == 200
    log = tmp_path / "audit.jsonl"
    log.write_text(log.read_text().replace("tool_call", "tool_cal1", 1), encoding="utf-8")       # tamper
    r = client.get("/readyz")
    assert r.status_code == 503 and "audit" in r.text


def test_metrics_expose_investigations_policy_decisions_tool_calls_and_waiting_threads(tmp_path):
    client, *_ = build(tmp_path)
    started(client)
    text = client.get("/metrics").text
    assert 'em_audit_events_total{status="ok",type="tool_call"}' in text      # Prometheus prints labels alphabetically
    assert 'em_policy_decisions_total{outcome="allow"}' in text and 'em_policy_decisions_total{outcome="review"}' in text
    assert 'em_executions_total{state="succeeded"}' in text
    assert 'em_investigations{status="awaiting_approval"} 1.0' in text
    assert "gsk_" not in text


def test_maintenance_expires_unattended_actions_and_is_ops_only(tmp_path):
    client, app, clock, approvals, _ = build(tmp_path)
    res = started(client)
    clock.advance(25 * 3600)
    assert client.post("/v1/admin/maintenance", headers=DET).status_code == 403
    r = client.post("/v1/admin/maintenance", headers=OPS)
    assert r.status_code == 200 and r.json()["expired"] == 1
    assert client.get(f"/v1/investigations/{res.investigation_id}", headers=DET).json()["state"] == "closed"


def test_maintenance_gives_a_hung_investigation_its_fallback_proposal(tmp_path):
    client, app, clock, *_ = build(tmp_path)
    from energymind_agent.coordination.coordinator import normalise_verdict
    from energymind_agent.engine import SimulatedCrash

    def stall(point):
        if point == "before:investigate":
            raise SimulatedCrash(point)
    req = app.state.coordinator.ingest(normalise_verdict(verdict_body()["verdict"], source_tz="UTC"), feeder_id="F1")
    app.state.engine.crash = stall
    with pytest.raises(SimulatedCrash):
        app.state.engine.investigate(req)                                    # the worker dies mid-investigation
    app.state.engine.crash = lambda point: None
    from energymind_agent.infra.runtime_config import default_config
    inv = default_config().investigation
    clock.advance(inv.deadline_s + inv.watchdog_margin_s + 1)      # past the configured deadline and margin
    r = client.post("/v1/admin/maintenance", headers=OPS).json()
    assert r["watchdog"] == 1
    res = c.InvestigationResource.model_validate(client.get(f"/v1/investigations/INV-{req.incident.incident_id}-1",
                                                            headers=DET).json())
    assert res.proposal is not None and res.proposal.status == "fallback"


def test_an_accepted_verdict_is_investigated_even_if_the_process_dies_before_starting_it(tmp_path):
    client, app, *_ = build(tmp_path)
    from energymind_agent.coordination.coordinator import normalise_verdict
    req = app.state.coordinator.ingest(normalise_verdict(verdict_body()["verdict"], source_tz="UTC"), feeder_id="F1")
    thread = app.state.engine.accept(req)                  # accepted (202 sent) ... and the process dies here
    assert app.state.store.status_of(thread) is None
    assert client.post("/v1/admin/maintenance", headers=OPS).json()["recovered"] == 1
    got = client.get(f"/v1/investigations/{thread}", headers=DET).json()
    assert got["state"] == "awaiting_approval" and got["proposal"] is not None


# ---------------- shadow mode ----------------
def test_shadow_mode_evaluates_policy_and_logs_but_executes_nothing(tmp_path):
    client, app, clock, approvals, _ = build(tmp_path, execution_mode="shadow")
    res = started(client)
    assert res.proposal is not None and app.state.executor.effects == []
    types = [e["type"] for e in app.state.audit.read()]
    assert "policy_decision" in types and "shadow_not_executed" in types and "execution_intent" not in types
    r = approve(client, approvals, clock, res)
    assert r.status_code == 200 and app.state.executor.effects == []        # even a human approval executes nothing


def test_scope_tokens_never_reach_the_logs(tmp_path):
    """httpx logs request URLs at INFO and scope tokens travel in the query string (contract): keep it at WARNING."""
    import logging
    root, httpx_log = logging.getLogger(), logging.getLogger("httpx")
    saved = root.level, httpx_log.level
    root.setLevel(logging.INFO)            # as in production
    httpx_log.setLevel(logging.NOTSET)
    try:
        build(tmp_path)
        assert httpx_log.getEffectiveLevel() >= logging.WARNING
    finally:
        root.setLevel(saved[0]); httpx_log.setLevel(saved[1])


def test_a_key_is_rotated_with_both_keys_valid_during_the_switch(tmp_path):
    """Batch 2, D3: a key setting may hold several comma-separated keys, so the new key is added next to the old one,
    clients move over, then the old key is removed: no verdict is refused during the switch."""
    client, *_ = build(tmp_path / "a", detector_api_key="old-det-key,new-det-key")
    for key in ("old-det-key", "new-det-key"):
        assert client.post("/v1/verdicts", json=verdict_body(), headers={"X-API-Key": key}).status_code in (200, 202)
    assert client.post("/v1/verdicts", json=verdict_body(), headers={"X-API-Key": "other"}).status_code == 401
    after, *_ = build(tmp_path / "b", detector_api_key="new-det-key")          # rotation finished: the old one is gone
    assert after.post("/v1/verdicts", json=verdict_body(), headers={"X-API-Key": "old-det-key"}).status_code == 401


# ---------------------------------------------------------------- the physics watch inside the service (task 7)
import threading  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from doubles import FakeGrid  # noqa: E402
from test_watch import VIOLATED, FakeContexts, FakeLaws, end_of  # noqa: E402


def watch_build(tmp_path, *, laws=None, nodes="H12", enabled=True, **kw):
    laws = laws or FakeLaws()
    out = build(tmp_path, watch_enabled=enabled, watch_nodes=nodes, operator_api_key="k-operator",
                ports_kw={"laws": laws, "node_context": FakeContexts(), "grid": FakeGrid(feeder="F1")}, **kw)
    return (*out, laws)


def test_environment_overrides_the_watch_section(tmp_path, monkeypatch):
    monkeypatch.setenv("EM_WATCH_ENABLED", "1")
    monkeypatch.setenv("EM_WATCH_NODES", "H01, H02,,H03")
    s = Settings(data_dir=str(tmp_path), hmac_secret="x", groq_api_key=None, **KEYS)
    assert s.watch_overrides() == {"enabled": True, "nodes": ["H01", "H02", "H03"]}
    monkeypatch.delenv("EM_WATCH_ENABLED")
    monkeypatch.delenv("EM_WATCH_NODES")
    assert Settings(data_dir=str(tmp_path), hmac_secret="x", groq_api_key=None, **KEYS).watch_overrides() == {}


def test_watch_thread_starts_only_when_enabled(tmp_path):
    client, app, *_ = build(tmp_path / "off")
    assert app.state.watch is None and app.state.watch_thread is None
    with client:
        assert app.state.watch_thread is None                       # off by default: no thread, no pool
        assert client.get("/readyz").json()["watch"]["enabled"] is False
    client, app, *_ = watch_build(tmp_path / "on", nodes="H12, H13")
    assert app.state.watch.cfg.nodes == ["H12", "H13"]               # the environment's list, not the config's empty one
    assert app.state.watch_thread is None                            # created with the app, started with its lifespan
    with client:
        t = app.state.watch_thread
        assert t is not None and t.is_alive() and t.daemon
        assert client.get("/readyz").json()["watch"]["enabled"] is True
    assert not t.is_alive()                                          # shutdown sets the event and joins


def test_enabled_watch_without_nodes_refuses_to_start(tmp_path):
    with pytest.raises(ValueError, match="watch.nodes is empty"):
        watch_build(tmp_path, nodes=None)


def test_readyz_reports_watch(tmp_path):
    client, app, clock, _, _, laws = watch_build(tmp_path)
    assert client.get("/readyz").json()["watch"] == {"enabled": True, "last_window_end": None, "gaps_last_hour": 0}
    app.state.watch.tick(end_of(0))
    assert client.get("/readyz").json()["watch"] == {
        "enabled": True, "last_window_end": end_of(0).isoformat(), "gaps_last_hour": 0}
    laws.fail = True
    app.state.watch.tick(end_of(1))
    w = client.get("/readyz").json()["watch"]
    assert w["gaps_last_hour"] == 1 and w["last_window_end"] == end_of(1).isoformat()
    clock.advance(7200)
    assert client.get("/readyz").json()["watch"]["gaps_last_hour"] == 0       # only the last hour counts


def test_the_watch_is_counted_in_the_metrics_including_its_gaps(tmp_path):
    """The service gives the watch its metered audit: a gap reaches em_watch_gaps_total (carried item c)."""
    client, app, clock, _, _, laws = watch_build(tmp_path, laws=FakeLaws({("H12", end_of(0)): VIOLATED}))
    app.state.watch.tick(end_of(0))
    laws.fail = True
    app.state.watch.tick(end_of(0))                                    # the same window again, the law service now down
    text = client.get("/metrics").text
    assert "em_watch_gaps_total 1.0" in text
    assert "em_watch_windows_total 2.0" in text
    assert 'em_watch_leads_total{origin="physics"} 1.0' in text
    assert f"em_watch_lag_seconds {(clock.now() - end_of(0)).total_seconds()}" in text   # 30 s after the window closed


def test_the_case_is_accepted_at_once_and_investigated_off_the_watch_thread(tmp_path):
    client, app, *_ = watch_build(tmp_path, laws=FakeLaws({("H12", end_of(0)): VIOLATED}))
    seen = {}
    done = threading.Event()
    real = app.state.engine.investigate

    def spy(req):
        seen["thread"] = threading.current_thread()
        seen["accepted"] = app.state.store.inbox_get(f"INV-{req.incident.incident_id}-{req.incident.incident_version}")
        try:
            return real(req)
        finally:
            done.set()

    app.state.engine.investigate = spy
    leads = app.state.watch.tick(end_of(0))
    assert len(leads) == 1
    assert done.wait(30)
    assert seen["thread"] is not threading.current_thread() and seen["thread"].name.startswith("watch-investigate")
    assert seen["accepted"] is not None                                # durable before the investigation began
    app.state.watch_pool.shutdown(wait=True)
    assert app.state.store.list_investigations(["evidence_received", "investigating", "awaiting_approval", "closed",
                                                "proposing", "retrieving", "policy_evaluated", "failed"])


def test_verdict_intake_works_while_watch_gaps(tmp_path):
    client, app, _, _, _, laws = watch_build(tmp_path)
    laws.fail = True                                                   # the law service is down
    app.state.watch.tick(end_of(0))
    assert app.state.audit._audit.read()[-1]["type"] == "watch_gap"
    r = client.post("/v1/verdicts", json=verdict_body(), headers=DET)
    assert r.status_code == 202
