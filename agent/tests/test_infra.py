"""Store, audit log, scope tokens and the tool gateway: the plumbing every guarantee stands on."""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import timedelta

import pytest

import energymind_contracts as c
from energymind_agent.infra.audit import AuditUnavailable, JsonlAudit
from energymind_agent.infra.clock import FakeClock
from doubles import FakeWorld
from energymind_agent.infra.gateway import Budget, CallContext, Ports, ToolGateway
from energymind_agent.coordination.scope import HmacScope
from energymind_agent.infra.store import Store

from helpers import NOW

ALL_TOOLS = [t.value for t in c.ToolName]


# ---------------- store ----------------
def test_incident_versions_are_monotonic(tmp_path):
    s = Store(tmp_path / "a.db")
    assert s.register_version("I1", 2) == 2
    assert s.register_version("I1", 1) == 2          # an older version never lowers the latest
    assert s.latest_version("I1") == 2 and s.latest_version("nope") == 0


def test_first_proposal_for_an_incident_version_wins(tmp_path):
    s = Store(tmp_path / "a.db")
    assert s.insert_proposal("I1", 1, "P-a", '{"n":1}') is True
    assert s.insert_proposal("I1", 1, "P-b", '{"n":2}') is False   # zombie worker loses
    assert json.loads(s.get_proposal("I1", 1)) == {"n": 1}


def test_execution_reservation_is_unique(tmp_path):
    s = Store(tmp_path / "a.db")
    assert s.reserve_execution("k", "h", 1) is True
    assert s.reserve_execution("k", "h", 1) is False


def test_idempotent_response_is_stored_once(tmp_path):
    s = Store(tmp_path / "a.db")
    calls = []
    def fn():
        calls.append(1)
        return '{"v": 1}'
    assert s.get_or_run("k", fn) == s.get_or_run("k", fn) == '{"v": 1}' and len(calls) == 1


# ---------------- audit ----------------
def _audit(tmp_path, clock=None):
    return JsonlAudit(tmp_path / "audit.jsonl", clock or FakeClock(NOW))


def test_audit_chain_is_compatible_with_the_phase1_decision_log(tmp_path):
    a = _audit(tmp_path)
    a.append({"type": "x", "incident_id": "I1"})
    a.append({"type": "y", "incident_id": "I1"})
    rows = a.read()
    prev = "0" * 64
    for r in rows:   # same algorithm as energymind/decision_log.py
        body = {k: v for k, v in r.items() if k not in ("hash", "prev_hash")}
        assert r["prev_hash"] == prev
        assert r["hash"] == hashlib.sha256((prev + json.dumps(body, sort_keys=True, default=str)).encode()).hexdigest()
        prev = r["hash"]
    assert all(r["kind"] == "decision" for r in rows) and a.verify()


def test_editing_an_entry_breaks_verification(tmp_path):
    a = _audit(tmp_path)
    a.append({"type": "x", "n": 1}); a.append({"type": "y", "n": 2})
    p = tmp_path / "audit.jsonl"
    p.write_text(p.read_text().replace('"n": 1', '"n": 9').replace('"n":1', '"n":9'), encoding="utf-8")
    assert not a.verify()


def test_truncation_is_detected_with_an_anchor(tmp_path):
    a = _audit(tmp_path)
    for i in range(3):
        a.append({"type": "x", "n": i})
    anchor = tmp_path / "anchor.txt"
    a.anchor(anchor)
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    (tmp_path / "audit.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    assert a.verify()                       # a shortened chain is still internally consistent...
    assert not a.verify_anchor(anchor)      # ...but the anchor notices the missing tail


def test_partial_last_line_is_detected(tmp_path):
    a = _audit(tmp_path)
    a.append({"type": "x"})
    with open(tmp_path / "audit.jsonl", "a", encoding="utf-8") as f:
        f.write('{"type": "half')
    assert not a.verify()


def test_concurrent_appends_keep_the_chain_valid(tmp_path):
    a = _audit(tmp_path)
    ts = [threading.Thread(target=lambda i=i: [a.append({"type": "x", "w": i, "n": n}) for n in range(25)])
          for i in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(a.read()) == 100 and a.verify()


def test_append_failure_raises_and_is_never_swallowed(tmp_path):
    class Broken(JsonlAudit):
        def _write(self, line):
            raise OSError("disk full")
    with pytest.raises(AuditUnavailable):
        Broken(tmp_path / "b.jsonl", FakeClock(NOW)).append({"type": "x"})


def test_raw_series_and_identities_cannot_enter_the_log(tmp_path):
    a = _audit(tmp_path)
    with pytest.raises(ValueError):
        a.append({"type": "x", "series": [1.0, 2.0]})
    with pytest.raises(ValueError):
        a.append({"type": "x", "detail": {"samples": list(map(float, range(40)))}})


# ---------------- scope tokens ----------------
def test_scope_token_is_bound_to_nodes_and_expires_with_the_clock():
    clock = FakeClock(NOW)
    sc = HmacScope(b"k", clock)
    tok = sc.issue("I17", 3, ["H12"], "F1", ttl_s=60)
    assert sc.check(tok, "H12") and not sc.check(tok, "H99") and sc.check(tok, None)
    clock.advance(61)
    assert not sc.check(tok, "H12")


def test_tampered_or_foreign_scope_token_is_rejected():
    sc = HmacScope(b"k", FakeClock(NOW))
    tok = sc.issue("I17", 3, ["H12"], "F1")
    head, payload, sig = tok.split(".")
    assert not sc.check(f"{head}.{payload}.{'0' * len(sig)}", "H12")
    assert not HmacScope(b"other", FakeClock(NOW)).check(tok, "H12")
    assert not sc.check("scope.garbage", "H12")


# ---------------- gateway ----------------
def gw(tmp_path, world=None, clock=None):
    clock = clock or FakeClock(NOW)
    world = world or FakeWorld(truth="sensor_bias", channels=("v",), clock=clock)
    scope = HmacScope(b"k", clock)
    store = Store(tmp_path / "a.db")
    audit = JsonlAudit(tmp_path / "audit.jsonl", clock)
    g = ToolGateway(Ports(context=world, evidence=world, checks=world, simulation=world, retrieval=world),
                    clock, audit, store, scope)
    tok = scope.issue("I17", 1, ["H12"], "F1")
    ctx = CallContext(scope_token=tok, allowed_tools=ALL_TOOLS, deadline=NOW + timedelta(minutes=3),
                      budget=Budget(max_checks=3, max_attempts=5))
    return g, world, ctx, audit, store, clock


def check_req(check="neighbour_voltage_consistency", asset="H12", key="K1"):
    return c.CheckRequest(check_id=check, window_id="W44", target_asset_id=asset, scope_token="x", idempotency_key=key)


def test_scope_mismatch_is_denied_not_called_and_logged(tmp_path):
    g, world, ctx, audit, *_ = gw(tmp_path)
    r = g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(asset="H99"), ctx=ctx)
    assert r.status == "denied" and sum(world.check_calls.values()) == 0
    assert any(e["type"] == "tool_call" and e["status"] == "denied" for e in audit.read())


def test_fourth_check_is_denied_without_calling_the_port(tmp_path):
    g, world, ctx, *_ = gw(tmp_path)
    for i, chk in enumerate(["neighbour_voltage_consistency", "upstream_voltage_consistency", "frozen_run"]):
        assert g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(chk, key=f"K{i}"), ctx=ctx).status in ("ok", "unsupported")
    r = g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req("replay_match", key="K9"), ctx=ctx)
    assert r.status == "denied" and sum(world.check_calls.values()) == 3 and ctx.budget.checks_used == 3


def test_simulation_consumes_the_check_budget(tmp_path):
    g, world, ctx, *_ = gw(tmp_path)
    req = c.SimulationRequest(template_id="voltage_drop_fit", hypothesis="grid_voltage_event", target_asset_id="H12",
                              topology_snapshot_id="G44", scope_token="x")
    assert g.call(c.ToolName.SIMULATE_HYPOTHESIS, req, ctx=ctx).status == "ok"
    assert ctx.budget.checks_used == 1


def test_expired_deadline_returns_timeout_without_calling(tmp_path):
    g, world, ctx, _, _, clock = gw(tmp_path)
    clock.advance(181)
    r = g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(), ctx=ctx)
    assert r.status == "timeout" and sum(world.check_calls.values()) == 0


def test_same_idempotency_key_calls_the_port_once(tmp_path):
    g, world, ctx, *_ = gw(tmp_path)
    a = g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(key="SAME"), ctx=ctx)
    b = g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(key="SAME"), ctx=ctx)
    assert a.value == b.value and world.check_calls["neighbour_voltage_consistency"] == 1


def test_idempotent_response_survives_a_new_gateway_instance(tmp_path):
    g, world, ctx, audit, store, clock = gw(tmp_path)
    first = g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(key="SAME"), ctx=ctx)
    g2 = ToolGateway(Ports(context=world, evidence=world, checks=world), clock, audit, store, HmacScope(b"k", clock))
    again = g2.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(key="SAME"), ctx=ctx)
    assert again.value == first.value and world.check_calls["neighbour_voltage_consistency"] == 1


def test_port_exception_becomes_an_error_record_never_an_exception(tmp_path):
    class Boom(FakeWorld):
        def run_check(self, req):
            raise ConnectionError("down")
    clock = FakeClock(NOW)
    g, _, ctx, audit, *_ = gw(tmp_path, world=Boom(truth="sensor_bias", channels=("v",), clock=clock), clock=clock)
    r = g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(), ctx=ctx)
    assert r.status == "error" and r.value is None and ctx.budget.attempts == 1


def test_a_port_that_returns_garbage_is_an_error(tmp_path):
    class Garbage(FakeWorld):
        def run_check(self, req):
            return {"not": "a CheckResult"}
    clock = FakeClock(NOW)
    g, _, ctx, *_ = gw(tmp_path, world=Garbage(truth="sensor_bias", channels=("v",), clock=clock), clock=clock)
    assert g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(), ctx=ctx).status == "error"


def test_tool_not_in_allowed_tools_is_denied(tmp_path):
    g, world, ctx, *_ = gw(tmp_path)
    ctx.allowed_tools = ["get_asset_context"]
    assert g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(), ctx=ctx).status == "denied"


def test_unknown_check_id_is_denied(tmp_path):
    g, world, ctx, *_ = gw(tmp_path)
    assert g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req("rm_rf"), ctx=ctx).status == "denied"
    assert sum(world.check_calls.values()) == 0


def test_unsupported_check_is_reported_as_unsupported_and_still_costs_budget(tmp_path):
    clock = FakeClock(NOW)
    g, world, ctx, *_ = gw(tmp_path, world=FakeWorld(truth="sensor_bias", channels=("v",), neighbours=(), clock=clock),
                           clock=clock)
    r = g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(), ctx=ctx)
    assert r.status == "unsupported" and r.value.check.supported is False and ctx.budget.checks_used == 1


def test_every_call_is_recorded_with_request_and_response_hashes(tmp_path):
    g, world, ctx, audit, *_ = gw(tmp_path)
    r = g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(), ctx=ctx)
    assert r.record.request_hash.startswith("sha256:") and r.record.response_hash.startswith("sha256:")
    assert r.record.status == "ok" and r.record.evidence_id


def test_audit_outage_does_not_stop_read_only_investigation(tmp_path):
    class Broken(JsonlAudit):
        def _write(self, line):
            raise OSError("disk full")
    g, world, ctx, _, store, clock = gw(tmp_path)
    g.audit = Broken(tmp_path / "x.jsonl", clock)
    assert g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(), ctx=ctx).status == "ok"


def test_a_failed_call_costs_an_attempt_not_a_check(tmp_path):
    class Boom(FakeWorld):
        def run_check(self, req):
            raise ConnectionError("down")
    clock = FakeClock(NOW)
    g, _, ctx, *_ = gw(tmp_path, world=Boom(truth="sensor_bias", channels=("v",), clock=clock), clock=clock)
    g.call(c.ToolName.RUN_SUPPORTED_CHECK, check_req(), ctx=ctx)
    assert ctx.budget.checks_used == 0 and ctx.budget.attempts == 1
