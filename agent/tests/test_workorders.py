"""Work orders: opened by an approval, once, with the approver's id; moved by a person; closed by the inspection report.
Every opening and change is in the hash-chained audit, and the field actions never run without an approval."""
from __future__ import annotations

from datetime import timedelta

import pytest

import energymind_contracts as c
from energymind_agent.coordination import workorders as WO
from energymind_agent.coordination.executor import SandboxExecutor
from energymind_agent.coordination.policy import evaluate_action, load_policy
from energymind_agent.engine import EngineError
from energymind_agent.infra.store import Store

from env import Env, effect_actions
from helpers import NOW, POLICY_PATH
from test_policy import preq

FIELD = sorted(c.FIELD_ACTIONS)


def started(tmp_path, **kw):
    env = Env(tmp_path, version=3, **kw)
    env.executor = SandboxExecutor(env.store, env.clock, approvals=env.approvals)    # the approver comes from the record
    eng = env.engine()
    return env, eng, eng.investigate(env.request)


def trail(env):
    return env.audit.read()


# ---------------------------------------------------------------- the store
def wo_row(i="WO-1", h="sha256:" + "a" * 64):
    return {"work_order_id": i, "investigation_id": "INV-I17-3", "incident_id": "I17", "incident_version": 3,
            "action": "dispatch_crew", "action_hash": h, "approval_id": "A1", "approver_id": "op-1", "node_id": "H12",
            "who": "Field crew", "what": "go", "where": "H12", "due": NOW.isoformat(), "checklist": ["a", "b"],
            "created_at": NOW.isoformat()}


def test_one_work_order_per_approved_action(tmp_path):
    s = Store(tmp_path / "a.db")
    assert s.workorder_open(wo_row()) is True and s.workorder_open(wo_row("WO-2")) is False
    assert [w["work_order_id"] for w in s.workorders()] == ["WO-1"]
    got = s.workorder_get("WO-1")
    assert got["status"] == "open" and got["where"] == "H12" and got["checklist"] == ["a", "b"]


def test_status_moves_forward_only_and_the_same_status_twice_is_a_no_op(tmp_path):
    s = Store(tmp_path / "a.db")
    s.workorder_open(wo_row())
    assert WO.set_status(s, "WO-1", "in_progress", "on my way", NOW)[0] == "updated"
    assert WO.set_status(s, "WO-1", "in_progress", "", NOW)[0] == "unchanged"
    assert WO.set_status(s, "WO-1", "done", "fixed", NOW + timedelta(hours=1))[0] == "updated"
    out, wo = WO.set_status(s, "WO-1", "open", "", NOW)
    assert out == "refused" and wo["status"] == "done" and wo["outcome_note"] == "fixed"        # done is final
    assert WO.set_status(s, "WO-1", "cancelled", "", NOW)[0] == "refused"
    assert WO.set_status(s, "WO-9", "done", "", NOW)[0] == "missing"


def test_a_status_change_without_a_note_keeps_the_previous_note(tmp_path):
    s = Store(tmp_path / "a.db")
    s.workorder_open(wo_row())
    WO.set_status(s, "WO-1", "in_progress", "left the depot", NOW)
    WO.set_status(s, "WO-1", "done", "", NOW)
    assert s.workorder_get("WO-1")["outcome_note"] == "left the depot"


# ---------------------------------------------------------------- opened by an approval
def test_approving_an_inspection_opens_one_work_order_with_the_approvers_id(tmp_path):
    env, eng, res = started(tmp_path)
    assert env.store.workorders() == []                       # nothing is asked of anyone before a person decides
    h = env.action(res, "request_inspection").action_hash
    rr = env.resume_request(h)
    eng.resume(env.thread, rr)
    [wo] = env.store.workorders()
    assert wo["action"] == "request_inspection" and wo["approver_id"] == "op-1" and wo["approval_id"] == "A1"
    assert wo["node_id"] == wo["where"] == "H12" and wo["status"] == "open" and wo["checklist"] and wo["who"]
    assert wo["due"] == (env.clock.now() + timedelta(minutes=1440)).isoformat()
    again = env.engine().resume(env.thread, rr)               # the approval service retried
    assert again.state == "closed" and len(env.store.workorders()) == 1
    types = [e["type"] for e in trail(env)]
    assert types.count("workorder_opened") == 1 and "action_approved" in types
    opened = next(e for e in trail(env) if e["type"] == "workorder_opened")
    assert opened["work_order_id"] == wo["work_order_id"] and opened["approver_id"] == "op-1"
    assert env.audit.verify()


def test_a_rejected_action_opens_nothing(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    eng.resume(env.thread, env.resume_request(h, decision="rejected", reason="not needed today"))
    assert env.store.workorders() == []
    assert any(e["type"] == "action_rejected" and e["operator_id"] == "op-1" for e in trail(env))


def test_an_override_to_a_field_action_opens_its_work_order_from_the_template(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    crew = c.build_action(action="dispatch_crew", scope=c.ActionScope(node_id="H12"), params={"cause": "outage"},
                          rationale="operator decision", expires_at=env.clock.now() + timedelta(hours=4),
                          incident_id="I17", incident_version=3, evidence_version=res.proposal.evidence_version)
    out = eng.resume(env.thread, env.resume_request(h, decision="overridden", reason="a crew is already nearby",
                                                    override_action=crew))
    assert out.state == "closed"
    [wo] = env.store.workorders()
    assert wo["action"] == "dispatch_crew" and wo["action_hash"] == crew.action_hash and "H12" in wo["what"]
    assert wo["approver_id"] == "op-1"
    over = next(e for e in trail(env) if e["type"] == "action_overridden")
    assert over["action_hash"] == h and over["executed_hash"] == crew.action_hash


# ------------------------------------- the field actions need a person, except a check the agent may send alone
@pytest.mark.autonomy
@pytest.mark.parametrize("action", FIELD)
def test_a_field_action_needs_a_person_unless_it_only_sends_someone_to_check(action):
    pol = load_policy(POLICY_PATH)
    assert pol["actions"][action]["authority"] == "human"
    alone = action in pol["auto_dispatch"]
    assert alone == (action in ("security_check", "billing_review"))
    for label in ("measurement_problem", "physical_event", "unresolved", "normal"):
        for conf in (0.0, 0.5, 0.99):
            for basis in ("scored", "model_confirmed", "physics_unscored", "model_only"):
                d = evaluate_action(preq(action, label, conf, 3, False, basis=basis), pol, NOW)
                assert (d.outcome, d.authority) == (("allow", "auto") if alone else ("review", "human"))


@pytest.mark.parametrize("action", FIELD)
def test_a_field_action_is_denied_by_default_if_the_table_does_not_know_it(action):
    pol = load_policy(POLICY_PATH)
    pol = {**pol, "actions": {k: v for k, v in pol["actions"].items() if k != action}}
    d = evaluate_action(preq(action, "physical_event", 0.99, 3, False), pol, NOW)
    assert d.outcome == "deny" and "deny-by-default" in d.reason


def test_a_field_action_with_old_evidence_is_denied_not_reviewed():
    pol = load_policy(POLICY_PATH)
    assert evaluate_action(preq("dispatch_crew", "physical_event", 0.9, 3, False, age=901), pol, NOW).outcome == "deny"


def test_a_field_action_the_executor_is_handed_without_an_approval_runs_nothing(tmp_path):
    """A hash nobody approved is not executed: the executor only knows actions of a stored proposal."""
    env, eng, res = started(tmp_path)
    unknown = c.ExecutionRequest(execution_id="X-1", proposal_id=res.proposal.proposal_id,
                                 action_hash="sha256:" + "d" * 64, policy_request_id="PR-1", approval_id=None,
                                 expected_incident_version=3, idempotency_key="sha256:" + "d" * 64 + ":v3")
    out = env.executor.submit(unknown)
    assert out.state == "rejected_stale" and env.store.workorders() == []


def test_the_executor_changes_no_data_and_no_asset_for_a_field_action(tmp_path):
    env, eng, res = started(tmp_path)
    h = env.action(res, "request_inspection").action_hash
    crew = c.build_action(action="dispatch_crew", scope=c.ActionScope(node_id="H12"), params={}, rationale="r",
                          expires_at=env.clock.now() + timedelta(hours=4), incident_id="I17", incident_version=3,
                          evidence_version=res.proposal.evidence_version)
    eng.resume(env.thread, env.resume_request(h, decision="overridden", reason="crew nearby", override_action=crew))
    done = env.executor.status(crew.action_hash + ":v3")
    assert done.state == "succeeded" and "no data or asset changed" in done.detail
    assert all(e["action"] != "dispatch_crew" for e in env.executor.ledger.effects(None, None))


# ---------------------------------------------------------------- the pins
def test_the_actions_pin_is_checked_when_a_decision_resumes_a_case(tmp_path):
    env, eng, res = started(tmp_path)
    state = eng.snapshot(env.thread)
    assert state["actions_version"].startswith("sha256:") and eng._pinned_changes(state) == []
    stale = {**state, "actions_version": "sha256:" + "0" * 64}
    assert eng._pinned_changes(stale) == ["actions"]
    old = {k: v for k, v in state.items() if k != "actions_version"}          # a checkpoint from before the pin existed
    assert eng._pinned_changes(old) == []
