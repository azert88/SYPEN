"""Batch 2, D2: checkpoint retention. The SQLite checkpoint file reached 1.2 GB in one benchmark week. Checkpoints of
FINISHED investigations (closed, failed, superseded, rejected) older than `retention.checkpoint_days` are deleted by the
maintenance sweep; an investigation waiting for a person is never touched, whatever its age. The audit log (hash
chain) stays the permanent record; only the step-by-step replay detail expires."""
from __future__ import annotations

from datetime import timedelta

from env import Env


def _age(env, thread, status, days):
    """Test-only: mark an investigation finished long ago (the projection the sweep reads)."""
    old = (env.clock.now() - timedelta(days=days)).isoformat()
    with env.store._tx() as db:
        db.execute("UPDATE investigations SET status=?, updated_at=? WHERE thread_id=?", (status, old, thread))


def test_old_finished_investigations_lose_their_checkpoints_and_waiting_ones_never(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    env = Env(tmp_path / "a")
    eng = env.engine()
    res = eng.investigate(env.request)
    assert res.state == "awaiting_approval"
    keep_days = eng.cfg.retention.checkpoint_days

    _age(env, env.thread, "awaiting_approval", keep_days + 30)       # old but a person still has to decide
    assert eng.prune_checkpoints() == 0 and eng.snapshot(env.thread)

    _age(env, env.thread, "closed", keep_days - 1)                     # finished, but within retention
    assert eng.prune_checkpoints() == 0 and eng.snapshot(env.thread)

    _age(env, env.thread, "closed", keep_days + 1)                     # finished and past retention
    assert eng.prune_checkpoints() == 1
    assert not eng.snapshot(env.thread)
    assert env.audit.verify()                                          # the permanent record is untouched


def test_replay_of_a_pruned_incident_still_verifies_its_chain(tmp_path):
    from energymind_agent.infra.replay import replay
    from helpers import POLICY_PATH
    env = Env(tmp_path, version=3)
    eng = env.engine()
    eng.investigate(env.request)
    _age(env, env.thread, "closed", eng.cfg.retention.checkpoint_days + 1)
    eng.prune_checkpoints()
    r = replay(tmp_path, "I17", policy_path=str(POLICY_PATH), checkpoint_target=env.checkpoint_target)
    assert r["chain_valid"] and r["trace"] == []                       # the chain holds; the step detail expired
