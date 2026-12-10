"""The engine runs on LangGraph: state in the checkpoint, human pause as an interrupt, workers serialised by leases."""
from __future__ import annotations

import time

import pytest
from langgraph.graph.state import CompiledStateGraph

from energymind_agent.infra.checkpointing import make_checkpointer
from energymind_agent.engine import EngineError, SimulatedCrash, lease_name
from energymind_agent.infra.store import Store

from env import Env


def cfg(eng, thread):
    return eng.config(thread)


def test_the_engine_is_a_compiled_langgraph_with_the_investigation_nodes(tmp_path):
    eng = Env(tmp_path).engine()
    assert isinstance(eng.graph, CompiledStateGraph)
    assert {"validate", "context", "assess", "investigate", "propose", "policy", "dispatch", "await"} <= set(eng.graph.get_graph().nodes)


def test_the_human_pause_is_a_langgraph_interrupt(tmp_path):
    env = Env(tmp_path)
    eng = env.engine()
    eng.investigate(env.request)
    snap = eng.graph.get_state(cfg(eng, env.thread))
    assert snap.next == ("await",) and snap.tasks and snap.tasks[0].interrupts


def test_a_decision_resumes_the_graph_and_ends_it(tmp_path):
    env = Env(tmp_path, version=3)
    eng = env.engine()
    res = eng.investigate(env.request)
    eng.resume(env.thread, env.resume_request(env.action(res, "request_inspection").action_hash))
    snap = eng.graph.get_state(cfg(eng, env.thread))
    assert snap.next == () and eng.resource(env.thread).state == "closed"


def test_state_lives_in_the_checkpoint_and_survives_a_new_engine(tmp_path):
    env = Env(tmp_path)
    first = env.engine().investigate(env.request)
    again = env.engine().resource(env.thread)          # a brand-new engine and graph over the same files
    assert again.proposal == first.proposal and again.state == first.state == "awaiting_approval"


def test_every_node_is_checkpointed_before_the_next_one_runs(tmp_path):
    env = Env(tmp_path)
    eng = env.engine()
    eng.investigate(env.request)
    history = list(eng.graph.get_state_history(cfg(eng, env.thread)))
    steps = [h.values["s"]["step"] for h in reversed(history) if h.values]
    assert len(history) >= 8 and "investigate" in steps and "policy" in steps and steps[-1] == "await"
    assert steps.count("investigate") >= 2               # one checkpoint per agent turn


def test_a_crash_resumes_from_the_last_checkpoint_not_from_the_start(tmp_path):
    env = Env(tmp_path, version=3)

    def crash(point):
        if point == "before:propose":
            raise SimulatedCrash(point)
    with pytest.raises(SimulatedCrash):
        env.engine(crash=crash).investigate(env.request)
    eng = env.engine()
    snap = eng.graph.get_state(cfg(eng, env.thread))
    assert snap.next == ("propose",) and snap.values["s"]["checks_used"] == 1     # the check is not lost
    eng.recover_all()
    assert eng.resource(env.thread).proposal is not None and sum(env.world.check_calls.values()) == 1


def test_a_worker_that_lost_its_lease_stops_before_touching_the_state(tmp_path):
    env = Env(tmp_path, version=3)
    name = lease_name(env.thread)

    def stall(point):
        if point == "before:investigate":
            time.sleep(0.15)                            # a long GC pause / a frozen VM: the lease expires
            assert env.store.acquire_lease(name, "intruder", 60.0)
    slow = env.engine(lease_ttl_s=0.05, crash=stall)
    slow.investigate(env.request)                       # returns quietly: it knows it is no longer the owner
    assert sum(env.world.check_calls.values()) == 0
    env.store.release_lease(name, "intruder")
    env.engine().run(env.thread)                        # the rightful next owner finishes the job
    assert sum(env.world.check_calls.values()) == 1
    assert env.engine().resource(env.thread).proposal is not None


def test_a_busy_thread_is_reported_not_corrupted(tmp_path):
    env = Env(tmp_path)
    eng = env.engine(lease_wait_s=0.2)
    assert env.store.acquire_lease(lease_name(env.thread), "someone-else", 60.0)
    with pytest.raises(EngineError) as e:
        eng.investigate(env.request)
    assert e.value.code == "DEPENDENCY_UNAVAILABLE" and sum(env.world.calls.values()) == 0


def test_checkpointer_factory_builds_sqlite_and_refuses_postgres_without_its_driver(tmp_path):
    saver = make_checkpointer(str(tmp_path / "cp.sqlite"))
    assert hasattr(saver, "put") and hasattr(saver, "get_tuple")
    try:
        import langgraph.checkpoint.postgres  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="langgraph-checkpoint-postgres"):
            make_checkpointer("postgresql://user:pw@localhost/db")


# ---- store: projection and leases ----
def test_the_status_projection_lists_threads_by_status(tmp_path):
    s = Store(tmp_path / "a.db")
    s.project("T1", "I1", 1, "investigating", "2026-01-01T00:00:00+00:00")
    s.project("T2", "I2", 1, "closed", "2026-01-01T00:00:00+00:00")
    s.project("T1", "I1", 1, "awaiting_approval", "2026-01-01T00:00:00+00:00")
    assert [t[0] for t in s.list_investigations(["awaiting_approval"])] == ["T1"]
    assert s.status_of("T1") == "awaiting_approval" and s.status_of("nope") is None


def test_a_lease_has_one_owner_renews_for_the_owner_and_expires(tmp_path):
    s = Store(tmp_path / "a.db")
    assert s.acquire_lease("x", "A", 60.0) and not s.acquire_lease("x", "B", 60.0)
    assert s.acquire_lease("x", "A", 60.0)              # the owner renews
    assert s.lease_held("x", "A") and not s.lease_held("x", "B")
    s.release_lease("x", "B")                           # a non-owner cannot release it
    assert s.lease_held("x", "A")
    s.release_lease("x", "A")
    assert s.acquire_lease("x", "B", 0.05) and not s.lease_held("x", "A")
    time.sleep(0.1)
    assert not s.lease_held("x", "B") and s.acquire_lease("x", "A", 60.0)
