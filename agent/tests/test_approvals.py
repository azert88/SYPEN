"""Human approvals, overrides, expiry and the races around them (plan Task 10)."""
from __future__ import annotations

import energymind_contracts as c
import pytest
from energymind_agent.engine import EngineError

from env import Env, effect_actions
from helpers import verdict


def started(tmp_path, **kw):
    env = Env(tmp_path, version=3, **kw)               # I17 version 3, like the golden example
    eng = env.engine()
    res = eng.investigate(env.request)
    return env, eng, res


def test_a_valid_approval_executes_the_inspection_and_closes(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    out = eng.resume(env.thread, env.resume_request(h))
    assert out.state == "closed" and out.pending_approval_action_hashes == []
    assert effect_actions(env) == {"flag_sample", "request_inspection"}


def test_slow_approval_within_its_expiry_is_not_refused(tmp_path):
    env, eng, res = started(tmp_path)
    env.clock.advance(3600)                            # an hour later; the inspection is valid for 24 h
    out = eng.resume(env.thread, env.resume_request(env.action(res, "request_inspection").action_hash))
    assert out.state == "closed"


def test_approval_for_an_old_version_gets_409_and_executes_nothing(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    rr = env.resume_request(h)
    env.store.register_version("I17", 4)               # newer evidence arrived while the human was deciding
    with pytest.raises(EngineError) as e:
        eng.resume(env.thread, rr)
    assert e.value.code == "STALE_INCIDENT" and e.value.current_version == 4
    assert effect_actions(env) == {"flag_sample"}


def test_a_tampered_hash_is_rejected(tmp_path):
    env, eng, res = started(tmp_path)
    forged = "sha256:" + "f" * 64
    with pytest.raises(EngineError) as e:
        eng.resume(env.thread, env.resume_request(forged))
    assert e.value.code == "PRECONDITION_FAILED" and effect_actions(env) == {"flag_sample"}


def test_a_resume_without_an_approval_record_is_rejected(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    with pytest.raises(EngineError):
        eng.resume(env.thread, env.resume_request(h, put=False, approval_id="NOPE"))
    assert effect_actions(env) == {"flag_sample"}


def test_an_approval_record_for_another_action_is_rejected(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    rr = env.resume_request("sha256:" + "a" * 64)      # approval recorded for some other hash
    with pytest.raises(EngineError):
        eng.resume(env.thread, rr.model_copy(update={"action_hash": h}))
    assert effect_actions(env) == {"flag_sample"}


def test_an_expired_approval_is_refused(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    rr = env.resume_request(h, expires_in_s=60)
    env.clock.advance(120)
    with pytest.raises(EngineError):
        eng.resume(env.thread, rr)
    assert effect_actions(env) == {"flag_sample"}


def test_an_unattended_action_expires_and_is_never_executed(tmp_path):
    env, eng, res = started(tmp_path)
    env.clock.advance(25 * 3600)
    assert eng.sweep_expired() == 1
    out = eng.resource(env.thread)
    assert out.state == "closed" and out.pending_approval_action_hashes == []
    with pytest.raises(EngineError):
        eng.resume(env.thread, env.resume_request(env.action(res, "request_inspection").action_hash))
    assert effect_actions(env) == {"flag_sample"}


def test_rejection_executes_nothing_and_keeps_the_reason(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    out = eng.resume(env.thread, env.resume_request(h, decision="rejected", reason="already inspected last week"))
    assert out.state == "closed" and effect_actions(env) == {"flag_sample"}
    assert any(e.get("reason") == "already inspected last week" for e in env.audit.read())


def test_rejection_without_a_reason_cannot_even_be_expressed():
    with pytest.raises(Exception):
        c.ResumeRequest(approval_id="A", action_hash="sha256:" + "a" * 64, expected_incident_version=3,
                        decision="rejected")


def test_double_approval_executes_once(tmp_path):
    env, eng, res = started(tmp_path)
    rr = env.resume_request(env.action(res, "request_inspection").action_hash)
    eng.resume(env.thread, rr)
    again = env.engine().resume(env.thread, rr)        # the approval service retried
    assert again.state == "closed"
    keys = env.effects()
    assert len(keys) == len(set(keys)) == 2


def test_override_cannot_bypass_a_policy_deny(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    bad = c.build_action(action="quarantine_channel", scope=c.ActionScope(node_id="H12", channels=["v"]), params={},
                         rationale="operator wants it", expires_at=env.clock.now().replace(year=2027),
                         incident_id="I17", incident_version=3, evidence_version=res.proposal.evidence_version)
    rr = env.resume_request(h, decision="overridden", reason="I know better", override_action=bad)
    with pytest.raises(EngineError):
        eng.resume(env.thread, rr)                     # confidence 0.45 is below the 0.90 minimum: deny stays deny
    assert effect_actions(env) == {"flag_sample"}


def test_a_human_override_with_an_allowed_action_executes_it(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    repl = c.build_action(action="recalibrate_meter", scope=c.ActionScope(node_id="H12", channels=["v"]), params={},
                          rationale="operator decision", expires_at=env.clock.now().replace(year=2027),
                          incident_id="I17", incident_version=3, evidence_version=res.proposal.evidence_version)
    out = eng.resume(env.thread, env.resume_request(h, decision="overridden", reason="site visit done: bias confirmed",
                                                    override_action=repl))
    assert out.state == "closed"
    assert (repl.action_hash + ":v3") in env.effects() and (h + ":v3") not in env.effects()
    assert eng.resource(env.thread).state == "closed"


def test_an_override_whose_hash_is_not_canonical_is_rejected(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    repl = c.build_action(action="flag_sample", scope=c.ActionScope(node_id="H12", channels=["v"]), params={},
                          rationale="x", expires_at=env.clock.now().replace(year=2027), incident_id="I17",
                          incident_version=3, evidence_version=res.proposal.evidence_version)
    forged = repl.model_copy(update={"scope": c.ActionScope(node_id="H12", channels=["v", "i"])})
    with pytest.raises(EngineError):
        eng.resume(env.thread, env.resume_request(h, decision="overridden", reason="x", override_action=forged))


def test_policy_or_workflow_change_during_the_pause_requires_a_new_approval(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    redeployed = env.engine(policy_dict={**env.policy, "version": env.policy["version"] + "-redeployed"})
    with pytest.raises(EngineError):
        redeployed.resume(env.thread, env.resume_request(h))
    assert env.engine().resource(env.thread).state == "superseded" and effect_actions(env) == {"flag_sample"}


def test_audit_outage_blocks_execution_and_keeps_the_action_pending(tmp_path):
    env = Env(tmp_path, version=3)
    env.audit.broken_types = {"execution_intent"}
    eng = env.engine()
    res = eng.investigate(env.request)
    assert env.effects() == []                          # no trace, no action
    flag = env.action(res, "flag_sample").action_hash
    assert flag in res.pending_approval_action_hashes and res.state == "awaiting_approval"
    env.audit.broken_types = set()                      # the log is back
    assert env.engine().recover_all() >= 1
    assert effect_actions(env) == {"flag_sample"}


def test_authentication_of_the_approver_is_the_approval_services_job_but_an_empty_operator_is_refused():
    with pytest.raises(Exception):
        c.ApprovalRecord(approval_id="A", incident_id="I", incident_version=1, action_hash="sha256:" + "a" * 64,
                         decision="approved", operator_id="", decided_at="2026-07-14T17:00:00Z",
                         expires_at="2026-07-15T17:00:00Z")


def test_more_evidence_creates_a_new_incident_version_and_supersedes_the_old_one(tmp_path):
    from energymind_agent.coordination.coordinator import LocalIncidentCoordinator, normalise_verdict
    from test_coordinator import phase1_dict
    env = Env(tmp_path)
    coord = LocalIncidentCoordinator(env.store, env.clock, env.scope, env.policy)
    req = coord.ingest(normalise_verdict(phase1_dict(label="unresolved", conf=0.45, evidence_ids=["E92"],
                                                     hypotheses=["sensor_bias:v", "service_connection_fault",
                                                                 "grid_voltage_event"]), source_tz="UTC"),
                       feeder_id="F1")
    eng = env.engine(coordinator=coord)
    res = eng.investigate(req)
    inc = req.incident.incident_id
    h = env.action(res, "request_inspection").action_hash
    out = eng.resume(res.investigation_id, env.resume_request(h, decision="more_evidence", incident_id=inc, version=1,
                                                              reason="need a terminal reading"))
    assert out.incident_version == 2 and out.investigation_id == f"INV-{inc}-2"
    assert env.store.status_of(res.investigation_id) == "superseded" and out.checks_used <= 2   # budget not renewed
    assert coord.repeat_count("H12", ["v"]) >= 1
    with pytest.raises(EngineError) as e:                      # the old approval flow is dead: a new version supersedes
        eng.resume(res.investigation_id, env.resume_request(h, incident_id=inc, version=1, approval_id="A2"))
    assert e.value.code == "STALE_INCIDENT"
