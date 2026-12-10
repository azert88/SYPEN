"""The physics watch (task 6): every house, every window, the law service decides; a broken law opens a case.
Fake ports only; the coordinator, store, scope and audit are the real ones."""
from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import energymind_contracts as c
import pytest
from energymind_agent.infra.audit import JsonlAudit
from energymind_agent.infra.clock import FakeClock
from energymind_agent.coordination.coordinator import LocalIncidentCoordinator
from energymind_agent.case.inquiry import window_ref
from energymind_agent.coordination.policy import load_policy
from energymind_agent.infra.runtime_config import RuntimeConfig, Watch
from energymind_agent.coordination.scope import HmacScope
from energymind_agent.infra.store import Store
from energymind_agent.watch import PhysicsWatch

from doubles import FakeGrid
from test_law_screen import FULL, _law
from helpers import POLICY_PATH

T0 = datetime(2026, 7, 14, 17, 0, tzinfo=timezone.utc)
W = timedelta(seconds=900)


def end_of(k: int) -> datetime:
    """End of the k-th window (window k covers [T0 + k*W, T0 + (k+1)*W))."""
    return T0 + (k + 1) * W


VIOLATED = [_law("L7_voltage_sensitivity", "violated", observed=6.8, meters=("meter:H12", "meter:J1")),
            _law("L4_zone_balance_p", "verified", observed=0.0, lo=-0.02, hi=0.02, unit="1"),
            _law("L10_pv_bounds", "not_applicable")]
CLEAN = [_law("L7_voltage_sensitivity", "verified", observed=0.1), _law("L10_pv_bounds", "not_applicable")]
ALL_NA = [_law("L7_voltage_sensitivity", "not_applicable"), _law("L10_pv_bounds", "not_applicable")]


class FakeLaws:
    """Scripted law service: answers[(node, window_end)] is a list of LawResults, or an exception to raise."""

    def __init__(self, answers=None, default=CLEAN, snapshot="G44", symptoms=()):
        self.answers, self.default, self.snapshot, self.symptoms = answers or {}, default, snapshot, list(symptoms)
        self.requests: list[c.LawRequest] = []
        self.fail = False

    def evaluate_laws(self, req: c.LawRequest) -> c.LawReport:
        self.requests.append(req)
        if self.fail:
            raise ConnectionError("physics service down")
        ans = self.answers.get((req.asset_id, req.end), self.default)
        if isinstance(ans, Exception):
            raise ans
        return c.LawReport(evidence_id=f"E-L-{req.asset_id}-{int(req.end.timestamp())}", asset_id=req.asset_id,
                           results=ans, source_lineage=[f"meter:{req.asset_id}"], duration_ms=5,
                           topology_snapshot_id=self.snapshot, symptoms=self.symptoms)


class FakeContexts:
    def __init__(self, snapshot="G44", fail=False):
        self.calls: list[tuple[str, str]] = []
        self.snapshot, self.fail = snapshot, fail

    def get_node_context(self, asset_id, scope_token, snapshot=None):
        self.calls.append((asset_id, scope_token))
        if self.fail:
            raise TimeoutError("graph service timed out")
        asset = {**FULL["asset"], "asset_id": asset_id}
        return {"asset": asset, "topology_snapshot_id": self.snapshot, "snapshot_hash": c.sha256_of({"s": self.snapshot})}


def build(tmp_path, *, laws=None, ctxs=None, nodes=("H12",), min_consecutive=1, keep_windows=8, window_s=900):
    clock = FakeClock(T0)
    store = Store(tmp_path / "w.db")
    scope = HmacScope(b"k", clock)
    cfg = RuntimeConfig.load().with_values(watch={"enabled": True, "nodes": list(nodes), "window_s": window_s,
                                                  "min_consecutive": min_consecutive, "keep_windows": keep_windows})
    coord = LocalIncidentCoordinator(store, clock, scope, load_policy(POLICY_PATH), config=cfg,
                                     grid=FakeGrid(feeder="F1"))
    audit = JsonlAudit(tmp_path / "audit.jsonl", clock)
    requests: list[c.InvestigationRequest] = []
    laws = laws or FakeLaws()
    ctxs = ctxs or FakeContexts()
    watch = PhysicsWatch(laws=laws, node_context=ctxs, coordinator=coord, store=store, scope=scope, clock=clock,
                         audit=audit, config=cfg, on_request=requests.append)
    return SimpleNamespace(watch=watch, laws=laws, ctxs=ctxs, coord=coord, store=store, audit=audit, clock=clock,
                           scope=scope, requests=requests, cfg=cfg)


def entries(env, kind):
    return [e for e in env.audit.read() if e["type"] == kind]


def test_config_defaults():
    w = Watch()
    assert (w.enabled, w.window_s, w.min_consecutive, w.keep_windows, w.nodes) == (False, 900, 1, 8, [])
    cfg = RuntimeConfig.load()
    assert cfg.name == "agent-config-2" and cfg.watch == w


@pytest.mark.parametrize("bad", [{"window_s": 59}, {"min_consecutive": 0}, {"keep_windows": 0},
                                 {"min_consecutive": 3, "keep_windows": 2}])
def test_config_validation(bad):
    with pytest.raises(ValueError):
        Watch(**bad)


def test_enabled_watch_without_nodes_refuses_to_start(tmp_path):
    with pytest.raises(ValueError, match="watch.nodes is empty"):
        build(tmp_path, nodes=())


def test_violated_law_emits_physics_lead(tmp_path):
    env = build(tmp_path, laws=FakeLaws({("H12", end_of(0)): VIOLATED}))
    leads = env.watch.tick(end_of(0))
    assert len(leads) == 1
    lead = leads[0]
    rep = env.watch.last_report("H12", T0, end_of(0))
    assert (lead.node_id, lead.origin, lead.verdict) == ("H12", "physics", None)
    assert (lead.start, lead.end) == (T0, end_of(0))                      # exactly the evaluated window
    assert lead.violated_laws == ["L7_voltage_sensitivity"]
    assert lead.law_evidence_id == rep.evidence_id
    assert lead.channels == ["v"]                                          # L7's violated effect is about voltage
    assert env.store.evidence_get(rep.evidence_id)["evidence_id"] == rep.evidence_id   # the ledger holds the report
    assert len(env.requests) == 1 and env.requests[0].incident.origin == "physics"
    assert env.requests[0].incident.leads[0].law_evidence_id == rep.evidence_id
    [a] = entries(env, "watch_lead")
    assert (a["node_id"], a["violated_laws"], a["evidence_id"]) == ("H12", ["L7_voltage_sensitivity"], rep.evidence_id)
    assert a["window_id"] == env.laws.requests[0].window_id


def test_a_clean_window_opens_nothing(tmp_path):
    env = build(tmp_path)
    assert env.watch.tick(end_of(0)) == [] and env.requests == [] and entries(env, "watch_lead") == []


def test_all_not_applicable_never_triggers(tmp_path):
    env = build(tmp_path, laws=FakeLaws(default=ALL_NA), min_consecutive=2)
    for k in range(5):
        assert env.watch.tick(end_of(k)) == []
    assert env.requests == []


def test_symptoms_alone_never_trigger(tmp_path):
    sym = [c.SymptomFinding(channel="v", phase="L1", finding="zero", observed=0.0, baseline=230.0, score=3.0)]
    env = build(tmp_path, laws=FakeLaws(default=CLEAN, symptoms=sym))
    assert env.watch.tick(end_of(0)) == [] and env.requests == []


def test_min_consecutive_two_needs_two_windows(tmp_path):
    env = build(tmp_path, min_consecutive=2,
                laws=FakeLaws({("H12", end_of(0)): VIOLATED, ("H12", end_of(1)): VIOLATED,
                               ("H12", end_of(3)): VIOLATED, ("H12", end_of(5)): VIOLATED}))
    assert env.watch.tick(end_of(0)) == []                                 # one window is not enough
    [lead] = env.watch.tick(end_of(1))
    assert (lead.start, lead.end) == (end_of(0), end_of(1))                # the LAST window, the one it cites
    assert lead.law_evidence_id == env.watch.last_report("H12", end_of(0), end_of(1)).evidence_id
    assert env.watch.tick(end_of(2)) == []                                 # clean window breaks the run
    assert env.watch.tick(end_of(3)) == []                                 # one violated window again
    assert env.watch.tick(end_of(4)) == []
    assert env.watch.tick(end_of(5)) == []                                 # violated, but the window before was clean


def test_law_service_down_records_gap_and_opens_nothing(tmp_path):
    laws = FakeLaws({("H12", end_of(1)): VIOLATED})
    laws.fail = True
    env = build(tmp_path, laws=laws, nodes=("H12", "H13"))
    assert env.watch.tick(end_of(0)) == []
    gaps = entries(env, "watch_gap")
    assert [g["node_id"] for g in gaps] == ["H12", "H13"]                  # the next node still ran
    assert gaps[0]["window_end"] == end_of(0).isoformat() and "ConnectionError" in gaps[0]["error"]
    assert env.requests == [] and env.store.evidence_get("E-L-H12-%d" % end_of(0).timestamp()) is None
    laws.fail = False
    [lead] = env.watch.tick(end_of(1))                                     # the next tick still runs
    assert lead.node_id == "H12" and len(env.requests) == 1


def test_context_service_down_records_gap_too(tmp_path):
    env = build(tmp_path, ctxs=FakeContexts(fail=True))
    assert env.watch.tick(end_of(0)) == []
    [g] = entries(env, "watch_gap")
    assert g["node_id"] == "H12" and "TimeoutError" in g["error"] and env.laws.requests == []


def test_a_gap_breaks_the_run_of_consecutive_windows(tmp_path):
    laws = FakeLaws({("H12", end_of(0)): VIOLATED, ("H12", end_of(1)): ConnectionError("blip"),
                     ("H12", end_of(2)): VIOLATED})
    env = build(tmp_path, laws=laws, min_consecutive=2)
    assert env.watch.tick(end_of(0)) == [] and env.watch.tick(end_of(1)) == []
    assert env.watch.tick(end_of(2)) == []                                 # windows 0 and 2 are not consecutive


def test_a_failing_grid_is_a_gap_not_a_crash(tmp_path):
    env = build(tmp_path, laws=FakeLaws({("H12", end_of(0)): VIOLATED, ("H13", end_of(0)): VIOLATED}),
                nodes=("H12", "H13"))

    class Down:
        def get_grid(self, *a, **k):
            raise ValueError("grid service unreachable and no feeder given")

    env.coord.grid = Down()
    assert env.watch.tick(end_of(0)) == []
    assert [g["node_id"] for g in entries(env, "watch_gap")] == ["H12", "H13"] and env.requests == []


def test_idempotency_key_is_per_node_and_window(tmp_path):
    env = build(tmp_path, nodes=("H12", "H13"))
    env.watch.tick(end_of(0))
    env.watch.tick(end_of(1))
    keys = [r.idempotency_key for r in env.laws.requests]
    assert len(keys) == len(set(keys)) == 4
    for r in env.laws.requests:
        wid = window_ref(SimpleNamespace(window_id=None, node_id=r.asset_id, start=r.start, end=r.end))
        assert r.window_id == wid and wid.startswith("W-") and len(wid) == 14
        assert r.idempotency_key == f"watch:{r.asset_id}:{wid}"
        assert (r.end - r.start) == W


def test_same_window_twice_is_absorbed_not_a_second_version(tmp_path):
    env = build(tmp_path, laws=FakeLaws({("H12", end_of(0)): VIOLATED}))
    env.watch.tick(end_of(0))
    leads = env.watch.tick(end_of(0))                                      # a restart evaluates the window again
    assert len(leads) == 1 and len(env.requests) == 1                      # the lead exists; no new incident version


def test_ring_keeps_last_keep_windows(tmp_path):
    env = build(tmp_path, keep_windows=3)
    for k in range(5):
        env.watch.tick(end_of(k))
    assert env.watch.last_report("H12", T0, end_of(0)) is None             # windows 0 and 1 fell out of the ring
    assert env.watch.last_report("H12", end_of(0), end_of(1)) is None
    for k in (2, 3, 4):
        assert env.watch.last_report("H12", end_of(k - 1), end_of(k)) is not None
    assert env.watch.last_report("H99", end_of(3), end_of(4)) is None


def test_the_context_is_fetched_every_window_so_a_remount_is_seen(tmp_path):
    # the real law service echoes the context it was sent, so no report can ever name "another snapshot": the watch
    # fetches the node context once per house per window (the spec's budget) and always evaluates the newest one
    laws, ctxs = FakeLaws(), FakeContexts()
    env = build(tmp_path, laws=laws, ctxs=ctxs)
    env.watch.tick(end_of(0))
    env.watch.tick(end_of(1))
    assert len(ctxs.calls) == 2                                            # one context call per window
    ctxs.snapshot = "G45"                                                  # the grid service was remounted
    env.watch.tick(end_of(2))
    assert len(ctxs.calls) == 3
    assert [r.context.topology_snapshot_id for r in laws.requests] == ["G44", "G44", "G45"]


def test_the_watch_scope_token_covers_the_node_and_expires(tmp_path):
    env = build(tmp_path)
    env.watch.tick(end_of(0))
    tok = env.laws.requests[0].scope_token
    assert env.scope.check(tok, "H12") and not env.scope.check(tok, "H13")
    assert env.scope.check(env.ctxs.calls[0][1], "H12")
    env.clock.advance(env.cfg.coordination.scope_ttl_extra_s + 1)
    assert not env.scope.check(tok, "H12")


def test_a_lead_for_a_law_without_channel_info_gets_the_default_channels(tmp_path):
    answer = [_law("L18_data_completeness", "violated")]
    env = build(tmp_path, laws=FakeLaws(default=answer))
    [lead] = env.watch.tick(end_of(0))
    assert lead.channels == ["i", "p", "q", "s", "v"]                      # reasoning.yaml investigate_when_unnamed
    assert lead.violated_laws == ["L18_data_completeness"]


def test_run_forever_ticks_at_window_boundaries_and_stops(tmp_path):
    env = build(tmp_path, laws=FakeLaws({("H12", T0 + 2 * W): VIOLATED}))
    env.clock._now = T0 + timedelta(seconds=100)

    class Stop(threading.Event):
        def __init__(self):
            super().__init__()
            self.waits: list[float] = []

        def wait(self, timeout=None):
            self.waits.append(timeout)
            if len(self.waits) > 3:
                self.set()
                return True
            env.clock.advance(timeout)
            return False

    stop = Stop()
    env.watch.run_forever(stop)
    assert stop.waits[0] == 800 and stop.waits[1:3] == [900, 900]          # sleeps to the next boundary, then a window
    assert [r.end for r in env.laws.requests] == [T0 + W, T0 + 2 * W, T0 + 3 * W]
    assert len(env.requests) == 1                                          # the violated window opened a case


def test_a_gap_is_counted_in_the_metrics(tmp_path):
    from energymind_agent.service.metrics import Metrics, MeteredAudit
    laws = FakeLaws()
    laws.fail = True
    env = build(tmp_path, laws=laws)
    metrics = Metrics(env.store)
    env.watch.audit = MeteredAudit(env.audit, metrics)
    env.watch.tick(end_of(0))
    assert "em_watch_gaps_total 1.0" in metrics.render().decode()


class BrokenAudit:
    """An audit log that cannot be written (disk full, file locked)."""

    def append(self, entry):
        from energymind_agent.infra.audit import AuditUnavailable
        raise AuditUnavailable("disk full")

    def read(self):
        return []


def test_a_broken_audit_never_loses_an_opened_case_or_stops_the_window(tmp_path):
    env = build(tmp_path, nodes=("H12", "H13"),
                laws=FakeLaws({("H12", end_of(0)): VIOLATED, ("H13", end_of(0)): VIOLATED}))
    env.watch.audit = BrokenAudit()
    leads = env.watch.tick(end_of(0))
    assert [x.node_id for x in leads] == ["H12", "H13"]                   # both houses evaluated, both leads returned
    assert len(env.requests) >= 1 and env.requests[0].incident.leads[0].node_id == "H12"   # the case was delivered
    assert {x.node_id for r in env.requests for x in r.incident.leads} == {"H12", "H13"}


def test_a_broken_audit_does_not_hide_a_gap_from_the_next_house(tmp_path):
    laws = FakeLaws({("H13", end_of(0)): VIOLATED})
    env = build(tmp_path, nodes=("H12", "H13"), laws=laws)
    laws.answers[("H12", end_of(0))] = ConnectionError("down")
    env.watch.audit = BrokenAudit()
    assert [x.node_id for x in env.watch.tick(end_of(0))] == ["H13"]


def test_a_failing_on_request_still_returns_the_lead_and_continues(tmp_path):
    env = build(tmp_path, nodes=("H12", "H13"),
                laws=FakeLaws({("H12", end_of(0)): VIOLATED, ("H13", end_of(0)): VIOLATED}))
    delivered = []

    def flaky(req):
        delivered.append(req)
        if len(delivered) == 1:
            raise RuntimeError("queue full")

    env.watch.on_request = flaky
    leads = env.watch.tick(end_of(0))
    assert [x.node_id for x in leads] == ["H12", "H13"] and len(delivered) == 2
    [g] = entries(env, "watch_gap")
    assert g["node_id"] == "H12" and g["error"].startswith("deliver: RuntimeError")
    assert len(entries(env, "watch_lead")) == 2


def test_a_context_that_fails_to_parse_is_never_used(tmp_path):
    class Contexts(FakeContexts):
        def get_node_context(self, asset_id, scope_token, snapshot=None):
            ctx = super().get_node_context(asset_id, scope_token, snapshot)
            return ["not", "an", "object"] if len(self.calls) == 1 else ctx

    ctxs = Contexts()
    env = build(tmp_path, ctxs=ctxs, laws=FakeLaws({("H12", end_of(1)): VIOLATED}))
    assert env.watch.tick(end_of(0)) == []
    [g] = entries(env, "watch_gap")
    assert "node context" in g["error"] and env.laws.requests == []
    [lead] = env.watch.tick(end_of(1))                                     # re-fetched, parsed, evaluated
    assert lead.node_id == "H12" and len(ctxs.calls) == 2


def test_a_partly_broken_context_is_still_used(tmp_path):
    class Contexts(FakeContexts):
        def get_node_context(self, asset_id, scope_token, snapshot=None):
            ctx = super().get_node_context(asset_id, scope_token, snapshot)
            return {**ctx, "meters": [{"meter_id": "m1"}]}                 # a meter without its location: dropped

    env = build(tmp_path, ctxs=Contexts(), laws=FakeLaws({("H12", end_of(0)): VIOLATED}))
    assert [x.node_id for x in env.watch.tick(end_of(0))] == ["H12"]
    assert env.laws.requests[0].context.meters == []


def test_run_forever_survives_a_failing_tick(tmp_path):
    env = build(tmp_path, laws=FakeLaws({("H12", T0 + 2 * W): VIOLATED}))
    env.clock._now = T0 + timedelta(seconds=100)
    real, calls = env.watch.tick, []

    def tick(window_end):
        calls.append(window_end)
        if len(calls) == 1:
            raise RuntimeError("tick blew up")
        return real(window_end)

    env.watch.tick = tick

    class Stop(threading.Event):
        n = 0

        def wait(self, timeout=None):
            self.n += 1
            if self.n > 2:
                self.set()
                return True
            env.clock.advance(timeout)
            return False

    env.watch.run_forever(Stop())
    assert calls == [T0 + W, T0 + 2 * W]                                   # the loop went on to the next boundary
    assert len(env.requests) == 1


def test_readyz_gap_count_is_safe_while_the_watch_thread_appends(tmp_path):
    import threading
    from energymind_agent.service.metrics import Metrics
    env = build(tmp_path)
    metrics = Metrics(env.store)
    for _ in range(9000):
        metrics.observe({"type": "watch_gap"})
    stop, errors = threading.Event(), []

    def writer():                                                          # a law-service outage: gaps in a burst
        while not stop.is_set():
            metrics.observe({"type": "watch_gap"})

    t = threading.Thread(target=writer)
    t.start()
    try:
        for _ in range(300):
            try:
                metrics.gaps_last_hour()                                   # the HTTP thread, on /readyz
            except RuntimeError as exc:                                    # deque mutated during iteration
                errors.append(exc)
    finally:
        stop.set()
        t.join()
    assert errors == []
