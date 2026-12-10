"""The VaultStore contract, on the test-only memory backend always and on the real PostgreSQL backend when
EM_TEST_PG_DSN is set (the compose `postgres`; each test gets a fresh database and a throwaway least-privilege role,
both dropped afterwards, so the running stack's `em_vault` and its data are never touched):

    set EM_TEST_PG_DSN=postgresql://energymind:<POSTGRES_PASSWORD>@127.0.0.1:5432/energymind

The store connects as the vault role (what the service does); the schema is installed by the owner (`apply_schema`).
"""
from __future__ import annotations

import os
import uuid

import pytest

from energymind_knowledge.cardvault import GENESIS, verify_chain
from energymind_knowledge.vaultstore import MemoryVaultStore, PostgresVaultStore, VaultUnavailable, apply_schema

PG = os.environ.get("EM_TEST_PG_DSN")


def _dsn(base: str, *, db: str | None = None, user: str | None = None, password: str | None = None) -> str:
    from urllib.parse import quote, urlsplit, urlunsplit
    u = urlsplit(base)
    netloc = f"{quote(user)}:{quote(password)}@{u.hostname}:{u.port or 5432}" if user else u.netloc
    return urlunsplit((u.scheme, netloc, "/" + db if db else u.path, "", ""))


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.skipif(not PG, reason="EM_TEST_PG_DSN not set"))])
def store(request):
    if request.param == "memory":
        s = MemoryVaultStore()
        s.setup()
        yield s
        return
    import psycopg
    tag = uuid.uuid4().hex[:10]
    name, role, pw = "t_vault_" + tag, "em_vault_t_" + tag, "pw" + uuid.uuid4().hex
    with psycopg.connect(PG, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    try:
        owner = _dsn(PG, db=name)
        apply_schema(owner, role, pw)
        apply_schema(owner, role, pw)                      # idempotent
        s = PostgresVaultStore(_dsn(PG, db=name, user=role, password=pw))
        s.setup()
        s.owner_dsn, s.role, s.pw = owner, role, pw         # for the privilege tests below
        yield s
    finally:
        with psycopg.connect(PG, autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            conn.execute(f'DROP ROLE IF EXISTS "{role}"')


def card_row(cid="N-1"):
    return {"card_id": cid, "version": 1, "origin": "tunis-feeder", "sealed": {"ciphertext": "x"}, "status": "sealed",
            "fingerprint": "ab", "equipment_class": "meter_1ph", "k": 3, "valid_until": "2027-06-01",
            "candidate_id": "K-1", "created_at": "2026-12-08T09:30:00+00:00"}


def test_cards_are_stored_once_and_updated_in_place(store):
    assert store.card_put(card_row()) is True and store.card_put(card_row()) is False
    assert store.card_get("N-1")["sealed"] == {"ciphertext": "x"} and store.card_get("nope") is None
    store.card_update("N-1", status="revoked", revoked_reason="why")
    assert store.card_get("N-1")["status"] == "revoked" and [c["card_id"] for c in store.card_list()] == ["N-1"]
    store.card_set_sealed("N-1", {"ciphertext": "y"})
    assert store.card_get("N-1")["sealed"] == {"ciphertext": "y"}
    with pytest.raises(ValueError):
        store.card_update("N-1", sealed={})


def test_candidates(store):
    row = {"candidate_id": "K-1", "status": "pending", "body": {"a": 1}, "reason": "", "created_at": "2026-12-08T09:30:00+00:00"}
    assert store.candidate_put(row) is True and store.candidate_put(row) is False
    store.candidate_update("K-1", status="refused", reason="k")
    assert store.candidate_get("K-1")["status"] == "refused" and store.candidate_list("pending") == []
    assert len(store.candidate_list()) == 1


def test_the_ledger_is_a_chain_and_an_out_of_band_edit_breaks_it(store):
    rows = [store.ledger_append({"event": "read", "card_id": f"N-{i}", "ts": "2026-12-08T09:30:00+00:00"}) for i in range(3)]
    assert [r["idx"] for r in rows] == [0, 1, 2] and rows[0]["prev_hash"] == GENESIS
    assert verify_chain(store.ledger_rows()) is None
    store.ledger_tamper(1)
    assert verify_chain(store.ledger_rows()) == 1


def test_the_ledger_refuses_raw_data(store):
    with pytest.raises(ValueError):
        store.ledger_append({"event": "read", "card_id": "N-1", "samples": [1.0]})


def test_alerts_are_listed_acknowledged_and_counted(store):
    a = store.alert_add({"kind": "integrity", "severity": "critical", "card_id": "N-1", "reader_site": "x",
                         "reason": "r", "outcome": "TAMPERED", "count": 1, "created_at": "2026-12-08T09:30:00+00:00"})
    assert a["id"] and store.alert_get(a["id"])["acked_at"] is None and len(store.alert_list(open_only=True)) == 1
    store.alert_update(a["id"], count=2, acked_at="2026-12-08T10:00:00+00:00", acked_by="tech_manager")
    assert store.alert_get(a["id"])["count"] == 2 and store.alert_list(open_only=True) == []


def test_a_dsn_that_is_not_postgres_is_refused_and_an_unreachable_one_says_so():
    with pytest.raises(ValueError):
        PostgresVaultStore("sqlite:///x.db")
    with pytest.raises(VaultUnavailable):
        PostgresVaultStore("postgresql://nobody:x@127.0.0.1:1/none", connect_timeout_s=1).setup()


def test_a_store_never_installs_the_schema_itself():
    # the service role cannot create anything; an uninstalled schema is reported, with the way to install it
    assert MemoryVaultStore().setup() is None


def test_the_memory_store_restores_what_the_demo_edited():
    s = MemoryVaultStore()
    s.card_put(card_row())
    for i in range(2):
        s.ledger_append({"event": "read", "card_id": f"N-{i}", "ts": "2026-12-08T09:30:00+00:00"})
    s.ledger_tamper(1)
    s.card_set_sealed("N-1", {"ciphertext": "tampered"})
    assert verify_chain(s.ledger_rows()) == 1
    s.card_update("N-1", status="quarantined")
    assert s.demo_restore() == {"ledger": [1], "cards": ["N-1"]}
    assert verify_chain(s.ledger_rows()) is None
    assert s.card_get("N-1")["sealed"] == {"ciphertext": "x"} and s.card_get("N-1")["status"] == "sealed"
    assert s.demo_restore() == {"ledger": [], "cards": []}              # nothing left to undo


def _pg_only(store):
    if isinstance(store, MemoryVaultStore):
        pytest.skip("the roles and the trigger are PostgreSQL's")


def test_postgres_refuses_ledger_edits_outside_the_demo(store):
    """Even the owner cannot UPDATE, DELETE or TRUNCATE the ledger, and setting the demo flag from a session changes nothing."""
    _pg_only(store)
    import psycopg
    store.ledger_append({"event": "read", "card_id": "N-1", "ts": "2026-12-08T09:30:00+00:00"})
    for sql in ("UPDATE noosphere.ledger SET hash = 'x'", "DELETE FROM noosphere.ledger", "TRUNCATE noosphere.ledger"):
        with psycopg.connect(store.owner_dsn) as conn, pytest.raises(psycopg.errors.RaiseException):
            conn.execute("SELECT set_config('noosphere.demo_tamper', 'on', false)")      # the flag alone is not a key
            conn.execute(sql)
    assert verify_chain(store.ledger_rows()) is None and len(store.ledger_rows()) == 1


def test_the_vault_role_can_only_read_and_append_the_ledger(store):
    _pg_only(store)
    import psycopg
    store.ledger_append({"event": "read", "card_id": "N-1", "ts": "2026-12-08T09:30:00+00:00"})
    for sql in ("UPDATE noosphere.ledger SET hash = 'x'", "DELETE FROM noosphere.ledger", "TRUNCATE noosphere.ledger",
                "ALTER TABLE noosphere.ledger DISABLE TRIGGER ledger_append_only",
                "DROP TRIGGER ledger_append_only ON noosphere.ledger", "UPDATE noosphere.cards SET sealed = '{}'",
                "CREATE TABLE noosphere.x (a int)", "SELECT * FROM noosphere.demo_edits"):
        with psycopg.connect(store.dsn) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("SELECT set_config('noosphere.demo_tamper', 'on', false)")
            conn.execute(sql)
    assert verify_chain(store.ledger_rows()) is None and len(store.ledger_rows()) == 1


def test_the_vault_role_owns_nothing_and_is_not_privileged(store):
    _pg_only(store)
    import psycopg
    with psycopg.connect(store.owner_dsn) as conn:
        owners = {r[0] for r in conn.execute("SELECT DISTINCT tableowner FROM pg_tables WHERE schemaname = 'noosphere'")}
        flags = conn.execute("SELECT rolsuper, rolcreatedb, rolcreaterole, rolbypassrls FROM pg_roles WHERE rolname = %s",
                             (store.role,)).fetchone()
    assert store.role not in owners and flags == (False, False, False, False)


def test_the_vault_role_cannot_read_the_truth(store):
    """testbed_truth (the answer key) is refused to the vault role, even after a careless grant: the setup revokes it."""
    _pg_only(store)
    import psycopg
    from psycopg import sql
    with psycopg.connect(store.owner_dsn, autocommit=True) as conn:
        conn.execute("CREATE SCHEMA testbed_truth")
        conn.execute("CREATE TABLE testbed_truth.scenarios (id text, expected_cause text)")
        conn.execute("INSERT INTO testbed_truth.scenarios VALUES ('s1', 'outage')")
        conn.execute("REVOKE ALL ON SCHEMA testbed_truth FROM PUBLIC")
        conn.execute("REVOKE ALL ON ALL TABLES IN SCHEMA testbed_truth FROM PUBLIC")
        who = sql.Identifier(store.role)
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA testbed_truth TO {}").format(who))
        conn.execute(sql.SQL("GRANT SELECT ON testbed_truth.scenarios TO {}").format(who))
        apply_schema(store.owner_dsn, store.role, store.pw)
    with psycopg.connect(store.dsn) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("SELECT * FROM testbed_truth.scenarios")


def test_the_demo_edits_go_through_the_owners_functions_and_can_be_undone(store):
    _pg_only(store)
    store.card_put(card_row())
    for i in range(2):
        store.ledger_append({"event": "read", "card_id": f"N-{i}", "ts": "2026-12-08T09:30:00+00:00"})
    store.ledger_tamper(1)
    store.card_set_sealed("N-1", {"ciphertext": "tampered"})
    store.card_update("N-1", status="quarantined")
    assert verify_chain(store.ledger_rows()) == 1 and store.card_get("N-1")["sealed"] == {"ciphertext": "tampered"}
    assert store.demo_restore() == {"ledger": [1], "cards": ["N-1"]}
    assert verify_chain(store.ledger_rows()) is None
    assert store.card_get("N-1")["sealed"] == {"ciphertext": "x"} and store.card_get("N-1")["status"] == "sealed"
    assert store.demo_restore() == {"ledger": [], "cards": []}


def test_an_uninstalled_schema_is_reported_not_created():
    if not PG:
        pytest.skip("EM_TEST_PG_DSN not set")
    import psycopg
    name = "t_vault_empty_" + uuid.uuid4().hex[:8]
    with psycopg.connect(PG, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    try:
        with pytest.raises(VaultUnavailable, match="vault_setup"):
            PostgresVaultStore(_dsn(PG, db=name)).setup()
    finally:
        with psycopg.connect(PG, autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
