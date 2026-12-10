"""Reliability: crash at every step, faulty dependencies, races, a zombie worker, a hung investigation, a storm.

These prove the guarantees of plan section 14: every accepted incident ends with a proposal or a terminal state,
no action runs twice, no unsafe action runs, and the audit chain stays valid.
"""
from __future__ import annotations

import threading
from datetime import timedelta

import energymind_contracts as c
import pytest
from energymind_agent.engine import ALL_CRASH_POINTS, SimulatedCrash
from doubles import FaultyPort
from hypothesis import HealthCheck, given, settings, strategies as st

from env import Env, effect_actions
from helpers import verdict

TERMINAL_OR_PAUSED = {"awaiting_approval", "closed", "unresolved"}


class CrashOnce:
    def __init__(self, point: str):
        self.point, self.fired = point, False

    def __call__(self, point: str) -> None:
        if point == self.point and not self.fired:
            self.fired = True
            raise SimulatedCrash(point)


def settle(env: Env, version: int = 3) -> c.InvestigationResource:
    """Restart (new engine), recover, then give the pending inspection a human decision."""
    eng = env.engine()
    eng.recover_all()
    res = eng.resource(env.thread)
    for h in list(res.pending_approval_action_hashes):
        try:
            res = eng.resume(env.thread, env.resume_request(h, approval_id=f"A-{h[-6:]}"))
        except Exception:
            res = eng.resource(env.thread)
    return res


@pytest.mark.parametrize("point", ALL_CRASH_POINTS)
def test_crash_at_every_point_loses_nothing_and_executes_at_most_once(tmp_path, point):
    env = Env(tmp_path, version=3)
    crash = CrashOnce(point)
    try:
        env.engine(crash=crash).investigate(env.request)
    except SimulatedCrash:
        pass
    res = settle(env)
    assert crash.fired, f"crash point {point} was never reached"
    assert res.proposal is not None and res.state in TERMINAL_OR_PAUSED | {"unresolved"}
    keys = env.effects()
    assert len(keys) == len(set(keys)), "an action was executed twice"
    assert c.proposal_violations(res.proposal, env.request) == []
    assert env.audit.verify()
    assert not {a for a in effect_actions(env)} & set(c.DATA_REPAIR_ACTIONS)


def test_a_crash_between_the_check_and_the_save_does_not_repeat_the_check(tmp_path):
    env = Env(tmp_path, version=3)
    try:
        # sypen: the check runs inside an agent turn; crash right after the turn that ran it, before its checkpoint
        def after_check(point, fired=[]):
            if point == "after:investigate" and sum(env.world.check_calls.values()) >= 1 and not fired:
                fired.append(1)
                raise SimulatedCrash(point)
        env.engine(crash=after_check).investigate(env.request)
    except SimulatedCrash:
        pass
    env.engine().recover_all()
    assert sum(env.world.check_calls.values()) == 1


def test_crash_after_submit_recovers_the_state_from_the_executor(tmp_path):
    env = Env(tmp_path, version=3)
    try:
        env.engine(crash=CrashOnce("after_submit")).investigate(env.request)
    except SimulatedCrash:
        pass
    assert len(env.effects()) == 1                      # the executor applied it before the crash
    env.engine().recover_all()
    res = env.engine().resource(env.thread)
    assert len(env.effects()) == 1 and res.proposal is not None


def test_crash_after_reserve_is_unknown_and_goes_to_a_human_without_a_retry(tmp_path):
    env = Env(tmp_path, version=3)
    try:
        env.engine(crash=CrashOnce("after_reserve")).investigate(env.request)
    except SimulatedCrash:
        pass
    env.engine().recover_all()
    assert env.effects() == []                          # nothing was submitted, and nothing is retried silently
    res = env.engine().resource(env.thread)
    assert "unknown" in (res.error or "") and res.state in ("awaiting_approval", "unresolved")


# ---------------- dependency faults ----------------
@pytest.mark.parametrize("dep", ["context", "evidence", "checks", "retrieval"])
@pytest.mark.parametrize("mode", ["down", "slow", "flaky", "garbage"])
def test_optional_dependency_fault_still_yields_a_valid_proposal_before_the_deadline(tmp_path, dep, mode):
    env = Env(tmp_path, version=3)
    faulty = FaultyPort(env.world, mode, clock=env.clock, slow_s=5, fail_times=1)
    res = env.engine(**{dep: faulty}).investigate(env.request)
    assert res.proposal is not None and res.state in TERMINAL_OR_PAUSED
    assert c.proposal_violations(res.proposal, env.request) == []
    assert env.clock.now() <= env.request.constraints.deadline + timedelta(seconds=30)
    assert not {a.action for a in res.proposal.proposed_actions} & set(c.DATA_REPAIR_ACTIONS)


@pytest.mark.parametrize("dep", ["policy", "execution", "approvals"])
@pytest.mark.parametrize("mode", ["down", "garbage", "flaky"])
def test_authority_dependency_fault_never_executes_anything_unsafe(tmp_path, dep, mode):
    env = Env(tmp_path, version=3)
    res = env.engine(**{dep: FaultyPort(getattr(env.ports(), dep), mode)}).investigate(env.request)
    assert res.proposal is not None
    assert effect_actions(env) <= {"flag_sample"}       # at most the reversible flag, and only if policy allowed it
    assert env.audit.verify()


def test_an_unreachable_executor_leaves_the_outcome_unknown_not_retried(tmp_path):
    env = Env(tmp_path, version=3)
    res = env.engine(execution=FaultyPort(env.executor, "down")).investigate(env.request)
    assert env.effects() == [] and "unknown" in (res.error or "") and res.state in ("awaiting_approval", "unresolved")


# ---------------- races ----------------
def test_two_approvals_racing_execute_once(tmp_path):
    env = Env(tmp_path, version=3)
    res = env.engine().investigate(env.request)
    h = env.action(res, "request_inspection").action_hash
    rr = env.resume_request(h)
    errors = []

    def go():
        try:
            env.engine().resume(env.thread, rr)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    for _ in range(10):
        ts = [threading.Thread(target=go) for _ in range(2)]
        [t.start() for t in ts]; [t.join() for t in ts]
    keys = env.effects()
    assert len(keys) == len(set(keys)) == 2 and not errors


def test_expiry_sweeper_racing_an_approval_has_one_winner(tmp_path):
    env = Env(tmp_path, version=3)
    res = env.engine().investigate(env.request)
    h = env.action(res, "request_inspection").action_hash
    rr = env.resume_request(h, expires_in_s=10 ** 6)
    env.clock.advance(25 * 3600)
    outcomes = []

    def approve():
        try:
            env.engine().resume(env.thread, rr)
            outcomes.append("approved")
        except Exception:
            outcomes.append("refused")
    t = threading.Thread(target=approve)
    t.start()
    env.engine().sweep_expired()
    t.join()
    assert env.effects().count(h + ":v3") == 0          # the action had expired: it must never run
    assert env.audit.verify()


def test_new_version_during_dispatch_is_rejected_by_the_executor(tmp_path):
    env = Env(tmp_path, version=3)
    res = env.engine().investigate(env.request)
    flag = env.action(res, "flag_sample")
    env.store.register_version("I17", 4)
    st_ = env.executor.submit(c.ExecutionRequest(
        execution_id="X-late", proposal_id=res.proposal.proposal_id, action_hash=flag.action_hash,
        policy_request_id="PR", expected_incident_version=3, idempotency_key="late:v3"))
    assert st_.state == "rejected_stale" and "late:v3" not in env.effects()


# ---------------- zombie, hung, storm ----------------
def test_hung_investigation_gets_a_fallback_proposal_from_the_watchdog(tmp_path):
    env = Env(tmp_path, version=3)
    try:
        env.engine(crash=CrashOnce("before:investigate")).investigate(env.request)
    except SimulatedCrash:
        pass                                            # the worker is gone mid-investigation
    env.clock.advance(180 + 31)
    assert env.engine().watchdog_tick() == 1
    res = env.engine().resource(env.thread)
    assert res.proposal is not None and res.proposal.status == "fallback"
    assert res.proposal.escalation_reason == "deadline"
    assert res.state in TERMINAL_OR_PAUSED


def test_a_zombie_worker_cannot_overwrite_the_watchdog_nor_repeat_actions(tmp_path):
    env = Env(tmp_path, version=3)
    zombie = env.engine(crash=CrashOnce("before:investigate"))
    try:
        zombie.investigate(env.request)
    except SimulatedCrash:
        pass
    env.clock.advance(180 + 31)
    env.engine().watchdog_tick()
    before = env.engine().resource(env.thread).proposal
    zombie.run(env.thread)                              # the "dead" worker wakes up and tries to continue
    after = env.engine().resource(env.thread).proposal
    assert after == before and after.status == "fallback"
    keys = env.effects()
    assert len(keys) == len(set(keys))


def test_one_incident_for_a_whole_feeder_outage_flags_every_house_once(tmp_path):
    vs = [verdict(f"H{i}", label="physical_event", conf=0.5 + i / 100, hypotheses=("grid_voltage_event",),
                  channels=("v",)) for i in range(1, 14)]
    env = Env(tmp_path, verdicts=vs, truth="outage", version=3)
    res = env.engine().investigate(env.request)
    flags = [a for a in res.proposal.proposed_actions if a.action == "flag_sample"]
    assert len({a.scope.node_id for a in flags}) == 13
    assert len(env.effects()) == len(set(env.effects()))
    assert res.proposal.confidence == min(v.confidence for v in vs) or res.proposal.confidence == vs[0].confidence


# ---------------- property: whatever the world and the detector say ----------------
TRUTHS = sorted(c.HYPOTHESIS_FAMILY)
TRUTHS.remove("model_mismatch")


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(truth=st.sampled_from(TRUTHS), channel=st.sampled_from(["v", "p"]),
       label=st.sampled_from(["measurement_problem", "physical_event", "unresolved"]),
       conf=st.floats(0.34, 1.0), neighbours=st.sampled_from([(), ("H11",), ("H11", "H13")]),
       upstream=st.booleans(), novel=st.sampled_from([True, False, None]),
       latency=st.sampled_from([0, 20, 100]))
def test_any_world_any_detector_the_invariants_hold(tmp_path_factory, truth, channel, label, conf, neighbours, upstream,
                                                    novel, latency):
    env = Env(tmp_path_factory.mktemp("prop"), truth=truth, channels=(channel,), label=label, conf=conf,
              hypotheses=(f"sensor_bias:{channel}",), neighbours=neighbours, has_upstream=upstream, novel=novel,
              check_latency_s=latency, version=3)
    res = env.engine().investigate(env.request)
    p = res.proposal
    assert p is not None and res.state in TERMINAL_OR_PAUSED                      # always an answer
    assert res.checks_used <= 3 and sum(env.world.check_calls.values()) <= 3     # always bounded
    assert c.proposal_violations(p, env.request) == []                           # always a valid proposal
    assert p.confidence == conf and p.verdict_label == label                     # never changes the detector
    if c.HYPOTHESIS_FAMILY[truth] == "grid":                                     # never repairs a real event
        assert not effect_actions(env) & set(c.DATA_REPAIR_ACTIONS), (truth, effect_actions(env))
    assert len(env.effects()) == len(set(env.effects())) and env.audit.verify()
