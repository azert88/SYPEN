"""Where the vault keeps its state: sealed cards, candidates, the hash-chained ledger and the alerts.

`VaultStore` is the interface. `PostgresVaultStore` is the designed backend (the compose `postgres` container, schema
`noosphere`). It connects as the least-privilege role `em_vault` (no ownership, no UPDATE/DELETE/TRUNCATE on the
ledger, nothing on testbed_truth); the schema and that role are installed by the database OWNER through `apply_schema`
(scripts/db/vault_setup.py), never by the service. `MemoryVaultStore` exists ONLY so unit tests need no database; the
service never picks it by itself, and a service without a Postgres DSN has no vault at all.
"""
from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any, Protocol

from .cardvault import GENESIS, chain_hash, lint_body

SCHEMA_FILE = Path(__file__).resolve().parents[2] / "scripts" / "db" / "noosphere.sql"
CARD_FIELDS = {"status", "revoked_reason"}
CANDIDATE_FIELDS = {"status", "reason", "decided_at"}
ALERT_FIELDS = {"count", "acked_at", "acked_by"}


class VaultStore(Protocol):
    def setup(self) -> None: ...
    def card_put(self, row: dict) -> bool: ...
    def card_get(self, card_id: str) -> dict | None: ...
    def card_list(self) -> list[dict]: ...
    def card_update(self, card_id: str, **fields) -> None: ...
    def card_set_sealed(self, card_id: str, sealed: dict) -> None: ...
    def candidate_put(self, row: dict) -> bool: ...
    def candidate_get(self, candidate_id: str) -> dict | None: ...
    def candidate_list(self, status: str | None = None) -> list[dict]: ...
    def candidate_update(self, candidate_id: str, **fields) -> None: ...
    def ledger_append(self, body: dict) -> dict: ...
    def ledger_rows(self) -> list[dict]: ...
    def ledger_tamper(self, index: int) -> None: ...
    def demo_restore(self) -> dict: ...
    def alert_add(self, row: dict) -> dict: ...
    def alert_get(self, alert_id: int) -> dict | None: ...
    def alert_list(self, open_only: bool = False) -> list[dict]: ...
    def alert_update(self, alert_id: int, **fields) -> None: ...


def _check(fields: dict, allowed: set[str]) -> None:
    bad = set(fields) - allowed
    if bad:
        raise ValueError(f"not an updatable field: {sorted(bad)}")


class MemoryVaultStore:
    """TEST-ONLY backend: the interface in plain dicts. Not durable, not shared; never wired by the service."""

    test_only = True

    def __init__(self):
        self._lock = threading.RLock()
        self._cards: dict[str, dict] = {}
        self._cands: dict[str, dict] = {}
        self._ledger: list[dict] = []
        self._alerts: list[dict] = []
        self._demo: list[dict] = []          # what the demo controls changed: {kind, ref, before, status_before, restored}

    def setup(self) -> None:
        return None

    def _demo_record(self, kind: str, ref: str, before, status_before=None) -> None:
        if not any(e["kind"] == kind and e["ref"] == ref and not e["restored"] for e in self._demo):
            self._demo.append({"kind": kind, "ref": ref, "before": copy.deepcopy(before), "status_before": status_before,
                               "restored": False})

    def card_put(self, row):
        with self._lock:
            if row["card_id"] in self._cards:
                return False
            self._cards[row["card_id"]] = copy.deepcopy(row)
            return True

    def card_get(self, card_id):
        with self._lock:
            return copy.deepcopy(self._cards.get(card_id))

    def card_list(self):
        with self._lock:
            return [copy.deepcopy(r) for r in self._cards.values()]

    def card_update(self, card_id, **fields):
        _check(fields, CARD_FIELDS)
        with self._lock:
            self._cards[card_id].update(fields)

    def card_set_sealed(self, card_id, sealed):
        """Demo only (tamper-card): recorded, so `demo_restore` can put the envelope back."""
        with self._lock:
            row = self._cards[card_id]
            self._demo_record("card", card_id, row["sealed"], row["status"])
            row["sealed"] = copy.deepcopy(sealed)

    def candidate_put(self, row):
        with self._lock:
            if row["candidate_id"] in self._cands:
                return False
            self._cands[row["candidate_id"]] = copy.deepcopy(row)
            return True

    def candidate_get(self, candidate_id):
        with self._lock:
            return copy.deepcopy(self._cands.get(candidate_id))

    def candidate_list(self, status=None):
        with self._lock:
            return [copy.deepcopy(r) for r in self._cands.values() if status is None or r["status"] == status]

    def candidate_update(self, candidate_id, **fields):
        _check(fields, CANDIDATE_FIELDS)
        with self._lock:
            self._cands[candidate_id].update(fields)

    def ledger_append(self, body):
        lint_body(body)
        with self._lock:
            prev = self._ledger[-1]["hash"] if self._ledger else GENESIS
            body = {**body, "idx": len(self._ledger)}
            row = {"idx": body["idx"], "body": body, "prev_hash": prev, "hash": chain_hash(prev, body)}
            self._ledger.append(copy.deepcopy(row))
            return row

    def ledger_rows(self):
        with self._lock:
            return copy.deepcopy(self._ledger)

    def ledger_tamper(self, index):
        with self._lock:
            self._demo_record("ledger", str(index), self._ledger[index]["body"])
            self._ledger[index]["body"]["tampered"] = True

    def demo_restore(self):
        with self._lock:
            led, crd = [], []
            for e in reversed(self._demo):
                if e["restored"]:
                    continue
                if e["kind"] == "ledger":
                    self._ledger[int(e["ref"])]["body"] = copy.deepcopy(e["before"])
                    led.append(int(e["ref"]))
                else:
                    row = self._cards[e["ref"]]
                    row["sealed"] = copy.deepcopy(e["before"])
                    if row["status"] == "quarantined":
                        row["status"] = e["status_before"] or "sealed"
                    crd.append(e["ref"])
                e["restored"] = True
            return {"ledger": led, "cards": crd}

    def alert_add(self, row):
        with self._lock:
            row = {"acked_at": None, "acked_by": None, "count": 1, **row, "id": len(self._alerts) + 1}
            self._alerts.append(copy.deepcopy(row))
            return row

    def alert_get(self, alert_id):
        with self._lock:
            return copy.deepcopy(next((a for a in self._alerts if a["id"] == alert_id), None))

    def alert_list(self, open_only=False):
        with self._lock:
            return [copy.deepcopy(a) for a in self._alerts if not open_only or a.get("acked_at") is None]

    def alert_update(self, alert_id, **fields):
        _check(fields, ALERT_FIELDS)
        with self._lock:
            next(a for a in self._alerts if a["id"] == alert_id).update(fields)

    # test helpers that act on the raw rows, the way an intruder with database access would
    def raw_ledger(self) -> list[dict]:
        return self._ledger

    def raw_cards(self) -> dict[str, dict]:
        return self._cards


class VaultUnavailable(RuntimeError):
    """The vault's database cannot be reached: the service says so, it never falls back to something weaker."""


class PostgresVaultStore:
    """The `noosphere` schema in the compose PostgreSQL. One short connection per call (low volume); the ledger append
    is one transaction under an advisory lock, so two writers cannot fork the chain."""

    LEDGER_LOCK = 7_446_003_001      # arbitrary, fixed: the key of the ledger's advisory lock

    def __init__(self, dsn: str, *, connect_timeout_s: int = 5):
        if not dsn.startswith(("postgresql://", "postgres://")):
            raise ValueError("the vault needs a PostgreSQL DSN (postgresql://...)")
        self.dsn, self.timeout = dsn, connect_timeout_s

    def _connect(self):
        import psycopg
        from psycopg.rows import dict_row
        try:
            return psycopg.connect(self.dsn, connect_timeout=self.timeout, row_factory=dict_row)
        except Exception as exc:  # noqa: BLE001
            raise VaultUnavailable(f"the Noosphere database is unreachable ({type(exc).__name__})") from None

    def setup(self) -> None:
        """Check only: this role cannot (and must not) create anything. The owner installs the schema (`apply_schema`)."""
        with self._connect() as conn:
            if conn.execute("SELECT to_regclass('noosphere.ledger') AS t").fetchone()["t"] is None:
                raise VaultUnavailable("the Noosphere schema is not installed: run `python scripts/db/vault_setup.py` "
                                       "(as the database owner)")

    # ---- helpers
    @staticmethod
    def _iso(v: Any) -> Any:
        return v.isoformat() if hasattr(v, "isoformat") else v

    def _card(self, r: dict | None) -> dict | None:
        if r is None:
            return None
        return {**r, "valid_until": self._iso(r.get("valid_until")), "created_at": self._iso(r["created_at"])}

    def _cand(self, r: dict | None) -> dict | None:
        if r is None:
            return None
        return {**r, "created_at": self._iso(r["created_at"]), "decided_at": self._iso(r.get("decided_at"))}

    def _alert(self, r: dict | None) -> dict | None:
        if r is None:
            return None
        return {**r, "created_at": self._iso(r["created_at"]), "acked_at": self._iso(r.get("acked_at"))}

    # ---- cards
    def card_put(self, row):
        from psycopg.types.json import Jsonb
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO noosphere.cards (card_id, version, origin, sealed, status, fingerprint, equipment_class, k,"
                " valid_until, candidate_id, created_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
                " ON CONFLICT (card_id) DO NOTHING",
                (row["card_id"], row["version"], row["origin"], Jsonb(row["sealed"]), row.get("status", "sealed"),
                 row["fingerprint"], row.get("equipment_class"), row.get("k"), row.get("valid_until"),
                 row.get("candidate_id"), row["created_at"]))
            conn.commit()
            return cur.rowcount == 1

    def card_get(self, card_id):
        with self._connect() as conn:
            return self._card(conn.execute("SELECT * FROM noosphere.cards WHERE card_id=%s", (card_id,)).fetchone())

    def card_list(self):
        with self._connect() as conn:
            return [self._card(r) for r in conn.execute("SELECT * FROM noosphere.cards ORDER BY created_at, card_id")]

    def card_update(self, card_id, **fields):
        _check(fields, CARD_FIELDS)
        if not fields:
            return
        sets = ", ".join(f"{k}=%s" for k in fields)
        with self._connect() as conn:
            conn.execute(f"UPDATE noosphere.cards SET {sets} WHERE card_id=%s", (*fields.values(), card_id))
            conn.commit()

    def card_set_sealed(self, card_id, sealed):
        """Demo only (tamper-card): through the owner's recorded function, so `demo_restore` can undo it."""
        from psycopg.types.json import Jsonb
        with self._connect() as conn:
            conn.execute("SELECT noosphere.demo_set_sealed(%s, %s)", (card_id, Jsonb(sealed)))
            conn.commit()

    # ---- candidates
    def candidate_put(self, row):
        from psycopg.types.json import Jsonb
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO noosphere.candidates (candidate_id, status, body, reason, created_at)"
                " VALUES (%s,%s,%s,%s,%s) ON CONFLICT (candidate_id) DO NOTHING",
                (row["candidate_id"], row.get("status", "pending"), Jsonb(row["body"]), row.get("reason", ""),
                 row["created_at"]))
            conn.commit()
            return cur.rowcount == 1

    def candidate_get(self, candidate_id):
        with self._connect() as conn:
            return self._cand(conn.execute("SELECT * FROM noosphere.candidates WHERE candidate_id=%s",
                                           (candidate_id,)).fetchone())

    def candidate_list(self, status=None):
        with self._connect() as conn:
            if status is None:
                rows = conn.execute("SELECT * FROM noosphere.candidates ORDER BY created_at, candidate_id")
            else:
                rows = conn.execute("SELECT * FROM noosphere.candidates WHERE status=%s ORDER BY created_at,"
                                    " candidate_id", (status,))
            return [self._cand(r) for r in rows]

    def candidate_update(self, candidate_id, **fields):
        _check(fields, CANDIDATE_FIELDS)
        if not fields:
            return
        sets = ", ".join(f"{k}=%s" for k in fields)
        with self._connect() as conn:
            conn.execute(f"UPDATE noosphere.candidates SET {sets} WHERE candidate_id=%s",
                         (*fields.values(), candidate_id))
            conn.commit()

    # ---- ledger
    def ledger_append(self, body):
        from psycopg.types.json import Jsonb
        lint_body(body)
        with self._connect() as conn:
            with conn.transaction():
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (self.LEDGER_LOCK,))
                last = conn.execute("SELECT idx, hash FROM noosphere.ledger ORDER BY idx DESC LIMIT 1").fetchone()
                idx, prev = (last["idx"] + 1, last["hash"]) if last else (0, GENESIS)
                body = {**body, "idx": idx}
                h = chain_hash(prev, body)
                conn.execute("INSERT INTO noosphere.ledger (idx, body, prev_hash, hash) VALUES (%s,%s,%s,%s)",
                             (idx, Jsonb(body), prev, h))
        return {"idx": idx, "body": body, "prev_hash": prev, "hash": h}

    def ledger_rows(self):
        with self._connect() as conn:
            return [{"idx": r["idx"], "body": r["body"], "prev_hash": r["prev_hash"], "hash": r["hash"]}
                    for r in conn.execute("SELECT idx, body, prev_hash, hash FROM noosphere.ledger ORDER BY idx")]

    def ledger_tamper(self, index):
        """Demo only: an out-of-band edit of one entry, as an intruder with database access would make."""
        with self._connect() as conn:       # the owner's SECURITY DEFINER function: the only edit the trigger lets through
            conn.execute("SELECT noosphere.demo_tamper_ledger(%s)", (index,))
            conn.commit()

    def demo_restore(self):
        with self._connect() as conn:
            out = conn.execute("SELECT noosphere.demo_restore() AS r").fetchone()["r"]
            conn.commit()
            return out

    # ---- alerts
    def alert_add(self, row):
        with self._connect() as conn:
            r = conn.execute(
                "INSERT INTO noosphere.alerts (kind, severity, card_id, reader_site, reason, outcome, count, created_at)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *",
                (row["kind"], row["severity"], row["card_id"], row["reader_site"], row["reason"], row["outcome"],
                 row.get("count", 1), row["created_at"])).fetchone()
            conn.commit()
            return self._alert(r)

    def alert_get(self, alert_id):
        with self._connect() as conn:
            return self._alert(conn.execute("SELECT * FROM noosphere.alerts WHERE id=%s", (alert_id,)).fetchone())

    def alert_list(self, open_only=False):
        with self._connect() as conn:
            q = "SELECT * FROM noosphere.alerts" + (" WHERE acked_at IS NULL" if open_only else "") + " ORDER BY id"
            return [self._alert(r) for r in conn.execute(q)]

    def alert_update(self, alert_id, **fields):
        _check(fields, ALERT_FIELDS)
        if not fields:
            return
        sets = ", ".join(f"{k}=%s" for k in fields)
        with self._connect() as conn:
            conn.execute(f"UPDATE noosphere.alerts SET {sets} WHERE id=%s", (*fields.values(), alert_id))
            conn.commit()


def apply_schema(owner_dsn: str, vault_role: str, vault_password: str, *, schema_file: str | Path | None = None,
                 demo: bool = True) -> None:
    """Install or refresh the `noosphere` schema AS THE DATABASE OWNER and create/refresh the least-privilege role the
    service connects as. Idempotent. `demo=False` also drops the demo-edit functions (a deployment with no demo controls)."""
    import psycopg
    from psycopg import sql
    text = Path(schema_file or SCHEMA_FILE).read_text(encoding="utf-8")
    with psycopg.connect(owner_dsn, autocommit=True, connect_timeout=15) as conn:
        text = text.replace(':"vault_role"', sql.Identifier(vault_role).as_string(conn))
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (vault_role,)).fetchone():
            conn.execute(sql.SQL("CREATE ROLE {} LOGIN").format(sql.Identifier(vault_role)))
        conn.execute(sql.SQL("ALTER ROLE {} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS "
                             "PASSWORD {}").format(sql.Identifier(vault_role), sql.Literal(vault_password)))
        conn.execute(text)
        if not demo:
            conn.execute("DROP FUNCTION IF EXISTS noosphere.demo_tamper_ledger(bigint), "
                         "noosphere.demo_set_sealed(text, jsonb), noosphere.demo_restore()")


__all__ = ["MemoryVaultStore", "PostgresVaultStore", "VaultStore", "VaultUnavailable", "apply_schema"]
