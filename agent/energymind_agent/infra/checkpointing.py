"""LangGraph checkpointer factory: SQLite for development and tests, PostgreSQL for production.

The PostgreSQL branch is exercised by the whole agent suite (EM_TEST_PG_DSN, tests/env.py) and by
tests/test_postgres_reconnect.py (a database restart under a running engine).
"""
from __future__ import annotations

import sqlite3


def make_checkpointer(target: str, *, pool_max: int | None = None):
    """`target` is a SQLite file path, or a `postgresql://...` DSN.

    PostgreSQL: a POOL whose connections are checked before use, so a database restart or failover costs a reconnect,
    never the service (found 2026-11-12: with one connection, every request failed after PostgreSQL restarted)."""
    if target.startswith(("postgresql://", "postgres://")):
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool
        except ImportError as exc:
            raise RuntimeError("PostgreSQL checkpointing needs: pip install langgraph-checkpoint-postgres "
                               "'psycopg[binary,pool]'") from exc
        if pool_max is None:
            from .config import Settings
            pool_max = Settings().checkpoint_pool_max
        pool = ConnectionPool(target, min_size=1, max_size=pool_max, open=True, check=ConnectionPool.check_connection,
                              kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        saver = PostgresSaver(pool)
        saver.setup()
        return saver
    from langgraph.checkpoint.sqlite import SqliteSaver
    conn = sqlite3.connect(target, check_same_thread=False, isolation_level=None, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    saver = SqliteSaver(conn)
    saver.setup()
    return saver
