"""The jury testbed's PostgreSQL access: which DSN each role uses, and the few queries the services make.

Two service roles (scripts/db/testbed.sql): `em_app` reads the readings (every service but one); `em_inspector` reads the
truth (the inspection service only). A DSN comes from the environment, never from a file in git:

    EMS_PG_APP_DSN / EMS_PG_INSPECTOR_DSN         a ready DSN, or else
    POSTGRES_DSN (host, port, database) + EM_APP_DB_PASSWORD / EM_INSPECTOR_DB_PASSWORD     built for the role

`psycopg` (the driver the agent's checkpoints and the Noosphere vault use) is imported when a connection is opened, so
the services start without it when no PostgreSQL source is configured.
"""
from __future__ import annotations

import os
from typing import Any

import pandas as pd

ROLES = {"em_app": ("EMS_PG_APP_DSN", "EM_APP_DB_PASSWORD"),
         "em_inspector": ("EMS_PG_INSPECTOR_DSN", "EM_INSPECTOR_DB_PASSWORD")}


class DatabaseNotConfigured(RuntimeError):
    """A role's DSN cannot be built: say which environment variable is missing, never guess a credential."""


def _psycopg():
    try:
        import psycopg
    except ImportError as exc:           # pragma: no cover - the extra is declared in services/pyproject.toml
        raise DatabaseNotConfigured("the PostgreSQL source needs psycopg: pip install 'psycopg[binary]>=3.2' "
                                    "(services[postgres])") from exc
    return psycopg


def role_dsn(role: str, env: dict[str, str] | None = None) -> str:
    """The DSN of `em_app` or `em_inspector`: a ready EMS_PG_*_DSN, else POSTGRES_DSN's host, port and database with
    the role's own password. Raises DatabaseNotConfigured naming the missing variable."""
    if role not in ROLES:
        raise DatabaseNotConfigured(f"unknown database role {role!r} (em_app or em_inspector)")
    env = os.environ if env is None else env
    ready, pw_var = ROLES[role]
    if env.get(ready):
        return env[ready]
    base, pw = env.get("POSTGRES_DSN"), env.get(pw_var)
    if not base or not pw:
        raise DatabaseNotConfigured(f"no DSN for {role}: set {ready}, or POSTGRES_DSN and {pw_var} "
                                    "(scripts/up.ps1 | up.sh generate the passwords into .env)")
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    parts = conninfo_to_dict(base)
    parts.update(user=role, password=pw)
    return make_conninfo(**parts)


def serves_testbed(cfg: dict) -> bool:
    """True when the config reads the jury testbed's own schema. A PostgreSQL source on any other schema (an upload,
    scripts/db/load_upload.py) has no manifest, no scenarios and no truth: those queries are the testbed's alone."""
    m = cfg.get("measured") or {}
    return m.get("format") == "postgres" and (m.get("postgres") or {}).get("readings", "testbed.readings").startswith("testbed.")


def connect(dsn: str):
    return _psycopg().connect(dsn, autocommit=True, connect_timeout=10)


def _frame(cur) -> pd.DataFrame:
    names = [d.name for d in cur.description]
    return pd.DataFrame.from_records(cur.fetchall(), columns=names)


def _ident(relation: str):
    from psycopg import sql
    return sql.Identifier(*relation.split("."))


class PgReader:
    """What PostgresSource reads, as queries over three relations (schema-qualified, validated by the source)."""

    def __init__(self, dsn: str, readings: str, boundary: str, houses: str):
        self.dsn, self.readings, self.boundary_rel, self.houses = dsn, readings, boundary, houses

    def _query(self, query, params: tuple = ()) -> pd.DataFrame:
        with connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute(query, params)
            return _frame(cur)

    def nodes(self) -> list[str]:
        from psycopg import sql
        return sorted(self._query(sql.SQL("SELECT house_id FROM {} ORDER BY house_id").format(_ident(self.houses)))
                      ["house_id"])

    def house(self, node: str) -> pd.DataFrame:
        """All of one house's columns, ts as a UTC index (the source converts to the grid's timezone)."""
        from psycopg import sql
        df = self._query(sql.SQL("SELECT * FROM {} WHERE house_id = %s ORDER BY ts").format(_ident(self.readings)),
                         (node,))
        df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("ts"), utc=True))
        return df.drop(columns=["house_id"])

    def boundary(self) -> pd.DataFrame:
        from psycopg import sql
        df = self._query(sql.SQL("SELECT * FROM {} ORDER BY ts").format(_ident(self.boundary_rel)))
        df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("ts"), utc=True))
        return df

    def bounds(self) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        from psycopg import sql
        r = self._query(sql.SQL("SELECT min(ts) AS lo, max(ts) AS hi FROM {}").format(_ident(self.readings)))
        lo, hi = r["lo"].iloc[0], r["hi"].iloc[0]
        return None if pd.isna(lo) else (pd.Timestamp(lo), pd.Timestamp(hi))

    def table(self, relation: str) -> pd.DataFrame:
        """A whole small relation (the maintenance calendar), validated by the source."""
        from psycopg import sql
        return self._query(sql.SQL("SELECT * FROM {}").format(_ident(relation)))

    def off_grid(self, origin: pd.Timestamp, step_seconds: int) -> int:
        from psycopg import sql
        q = sql.SQL("SELECT count(*) AS n FROM {} WHERE (extract(epoch FROM ts - %s::timestamptz))::bigint %% %s <> 0"
                    ).format(_ident(self.readings))
        return int(self._query(q, (origin.isoformat(), step_seconds))["n"].iloc[0])


# ---- the catalogue and the truth: small reads for the replay and inspection services ----------------------
def manifest(dsn: str) -> dict | None:
    with connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT dataset, houses, steps_per_house, row_count, seed, step_minutes, segments, catalogue, "
                    "created_at, content_hash FROM testbed.manifest ORDER BY created_at DESC LIMIT 1")
        row = cur.fetchone()
        if row is None:
            return None
        keys = [d.name for d in cur.description]
        out = dict(zip(keys, row))
        out["created_at"] = out["created_at"].isoformat()
        return out


def catalogue(dsn: str) -> list[dict]:
    """The PUBLIC catalogue stored in the manifest (em_app can read it): id, tier, house, title, description and the
    stream start. Never the window, the expected family or the actions: those are in testbed_truth."""
    m = manifest(dsn)
    return list(m["catalogue"]) if m else []


def houses(dsn: str) -> list[dict]:
    with connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT house_id, type, tier FROM testbed.houses ORDER BY house_id")
        return [{"house_id": h, "type": t, "tier": tier} for h, t, tier in cur.fetchall()]


def segments(dsn: str) -> list[dict]:
    m = manifest(dsn)
    return list(m["segments"]) if m else []


def truth_scenarios(dsn: str) -> list[dict]:
    """The full scenarios with their truth fields. `dsn` must be em_inspector's: any other role is refused by the database."""
    with connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT id, tier, house, houses, title, description, window_start, window_end, stream_start, "
                    "expected_family, expected_cause, expected_action_ids, value_drivers, event_ids, composition "
                    "FROM testbed_truth.scenarios ORDER BY id")
        keys = [d.name for d in cur.description]
        out = []
        for row in cur.fetchall():
            d: dict[str, Any] = dict(zip(keys, row))
            d["window"] = {"start": d.pop("window_start").isoformat(), "end": d.pop("window_end").isoformat()}
            d["stream_start"] = d["stream_start"].isoformat()
            out.append(d)
        return out


def truth_events(dsn: str, kind: str) -> list[dict]:
    """The events of a kind ('fault' | 'hard_negative') in the shape the benchmark's label readers give (one row per
    (event, house); `end` is the last step, inclusive), for the simulated inspector. em_inspector only."""
    step = pd.Timedelta(minutes=15)
    with connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT event_id, house_id, label, mimics, start_ts, end_ts, block FROM testbed_truth.events "
                    "WHERE kind = %s ORDER BY start_ts, event_id, house_id", (kind,))
        rows = cur.fetchall()
    out = []
    for event_id, house, label, mimics, a, b, block in rows:
        d = {"event_id": int(event_id), "house_id": house, "start": pd.Timestamp(a), "end": pd.Timestamp(b) - step,
             "split": "test", "block": int(block)}
        out.append({**d, "type": label} if kind == "fault" else {**d, "kind": label, "mimics": str(mimics or "")})
    return out


__all__ = ["DatabaseNotConfigured", "PgReader", "ROLES", "catalogue", "connect", "houses", "manifest", "role_dsn",
           "segments", "serves_testbed", "truth_events", "truth_scenarios"]
