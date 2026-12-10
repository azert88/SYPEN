"""Found by the release check (2026-11-12): PostgreSQL restarted (its container was recreated) and the agent, holding ONE
connection, failed every request afterwards with "the connection is closed". The checkpointer must use a pool that
checks connections and replaces dead ones: a database restart costs a reconnect, never the service.

Opt-in like the other PostgreSQL runs: set EM_TEST_PG_DSN (env.py)."""
from __future__ import annotations

import os

import pytest

from env import Env
from helpers import request, verdict

pytestmark = pytest.mark.skipif(not os.environ.get("EM_TEST_PG_DSN"), reason="EM_TEST_PG_DSN (PostgreSQL)")


def _kill_backends(dsn_of_db: str) -> int:
    """What a PostgreSQL restart does to the agent: every server-side connection to its database is terminated."""
    import psycopg
    db = dsn_of_db.rsplit("/", 1)[1]
    with psycopg.connect(os.environ["EM_TEST_PG_DSN"], autocommit=True) as admin:
        rows = admin.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s "
                             "AND pid <> pg_backend_pid()", (db,)).fetchall()
    return len(rows)


def test_the_agent_survives_a_database_restart(tmp_path):
    env = Env(tmp_path)
    eng = env.engine()
    assert eng.investigate(env.request).proposal is not None
    assert _kill_backends(env.checkpoint_target) >= 1
    second = request([verdict(incident="I18")], incident="I18", scope=env.scope.issue("I18", 1, ["H12"], "F1"))
    res = eng.investigate(second)                         # same engine, same checkpointer: must reconnect
    assert res.proposal is not None
    assert eng.snapshot(env.thread)                       # and earlier checkpoints are still readable
