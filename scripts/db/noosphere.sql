-- The Noosphere vault: sealed cards, the hash-chained ledger, security alerts (sypen design: secure Noosphere cards).
-- Applied by the database OWNER only (scripts/db/vault_setup.py, run by scripts/up.* and run_stack.py), never by the
-- agent: the agent connects as the least-privilege role :"vault_role" (em_vault) that this file grants, which owns nothing.
-- Idempotent: every statement is CREATE ... IF NOT EXISTS / OR REPLACE or a GRANT, so running it twice changes nothing.
-- The placeholders :"vault_role" are filled by vaultstore.apply_schema (the role itself is created there).
--
-- cards      sealed envelopes only (ciphertext, signature, wrapped keys, content hash): never the card in the clear
-- candidates reduced candidate cards waiting for a client or STEG-operator decision (no house id, no timestamp)
-- ledger     append-only and hash-chained: hash = sha256(prev_hash + canonical body); events are publish, read,
--            denied, revoke, tamper_detected. A body names an event, a card id and a site, never card content.
-- alerts     what the technical manager is told: integrity and unauthorized_access

CREATE SCHEMA IF NOT EXISTS noosphere;

CREATE TABLE IF NOT EXISTS noosphere.cards (
    card_id        text PRIMARY KEY,
    version        integer NOT NULL,
    origin         text NOT NULL,
    sealed         jsonb NOT NULL,
    status         text NOT NULL DEFAULT 'sealed',      -- sealed | quarantined | revoked
    fingerprint    text NOT NULL,                       -- of the origin's signing key
    equipment_class text,
    k              integer,
    valid_until    date,
    candidate_id   text,
    created_at     timestamptz NOT NULL DEFAULT now(),
    revoked_reason text
);

CREATE TABLE IF NOT EXISTS noosphere.candidates (
    candidate_id text PRIMARY KEY,
    status       text NOT NULL DEFAULT 'pending',       -- pending | approved | declined | refused
    body         jsonb NOT NULL,
    reason       text NOT NULL DEFAULT '',
    created_at   timestamptz NOT NULL DEFAULT now(),
    decided_at   timestamptz
);

CREATE TABLE IF NOT EXISTS noosphere.ledger (
    idx        bigint PRIMARY KEY,
    body       jsonb NOT NULL,
    prev_hash  text NOT NULL,
    hash       text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS noosphere.alerts (
    id          bigserial PRIMARY KEY,
    kind        text NOT NULL,                          -- integrity | unauthorized_access
    severity    text NOT NULL,
    card_id     text NOT NULL,
    reader_site text NOT NULL,
    reason      text NOT NULL,
    outcome     text NOT NULL,
    count       integer NOT NULL DEFAULT 1,
    created_at  timestamptz NOT NULL DEFAULT now(),
    acked_at    timestamptz,
    acked_by    text
);

CREATE INDEX IF NOT EXISTS alerts_open ON noosphere.alerts (acked_at) WHERE acked_at IS NULL;

-- The ledger is append-only in the database too: UPDATE, DELETE and TRUNCATE are refused. The only exception is the audited
-- admin demo "edit a ledger row" (and its restore), which runs inside the SECURITY DEFINER functions below: the bypass
-- needs the flag AND current_user <> session_user, so a session that merely SETs the flag is still refused, and DELETE
-- and TRUNCATE are never let through.
CREATE OR REPLACE FUNCTION noosphere.ledger_append_only() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'UPDATE' AND current_user <> session_user
       AND coalesce(current_setting('noosphere.demo_tamper', true), '') = 'on' THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION 'noosphere.ledger is append-only (% refused)', TG_OP;
END $$;
CREATE OR REPLACE TRIGGER ledger_append_only BEFORE UPDATE OR DELETE ON noosphere.ledger
    FOR EACH ROW EXECUTE FUNCTION noosphere.ledger_append_only();
CREATE OR REPLACE TRIGGER ledger_no_truncate BEFORE TRUNCATE ON noosphere.ledger
    FOR EACH STATEMENT EXECUTE FUNCTION noosphere.ledger_append_only();

-- What the demo controls changed, so they can be undone (scripts/db/reset_demo.py, POST /v1/security/demo/restore):
-- kind ledger (ref = idx, before = the entry's body) or card (ref = card_id, before = the sealed envelope).
CREATE TABLE IF NOT EXISTS noosphere.demo_edits (
    id            bigserial PRIMARY KEY,
    kind          text NOT NULL,
    ref           text NOT NULL,
    before        jsonb NOT NULL,
    status_before text,
    created_at    timestamptz NOT NULL DEFAULT now(),
    restored_at   timestamptz
);

-- The demo edits run as the owner (SECURITY DEFINER) so the vault role needs no UPDATE on the ledger or on a sealed
-- envelope. Residual: the vault role can call them; apply with `vault_setup.py --no-demo` to drop them.
CREATE OR REPLACE FUNCTION noosphere.demo_tamper_ledger(p_idx bigint) RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, noosphere AS $$
BEGIN
    INSERT INTO noosphere.demo_edits (kind, ref, before)
        SELECT 'ledger', p_idx::text, body FROM noosphere.ledger WHERE idx = p_idx
        AND NOT EXISTS (SELECT 1 FROM noosphere.demo_edits WHERE kind = 'ledger' AND ref = p_idx::text AND restored_at IS NULL);
    PERFORM set_config('noosphere.demo_tamper', 'on', true);
    UPDATE noosphere.ledger SET body = jsonb_set(body, '{tampered}', 'true'::jsonb) WHERE idx = p_idx;
    PERFORM set_config('noosphere.demo_tamper', 'off', true);
END $$;

CREATE OR REPLACE FUNCTION noosphere.demo_set_sealed(p_card text, p_sealed jsonb) RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, noosphere AS $$
BEGIN
    INSERT INTO noosphere.demo_edits (kind, ref, before, status_before)
        SELECT 'card', card_id, sealed, status FROM noosphere.cards WHERE card_id = p_card
        AND NOT EXISTS (SELECT 1 FROM noosphere.demo_edits WHERE kind = 'card' AND ref = p_card AND restored_at IS NULL);
    UPDATE noosphere.cards SET sealed = p_sealed WHERE card_id = p_card;
END $$;

-- Undo every open demo edit: a tampered ledger entry gets its body back, a tampered card its envelope (and, if the failed
-- check quarantined it, its status). Returns what was restored; the vault writes the restore to the ledger itself.
CREATE OR REPLACE FUNCTION noosphere.demo_restore() RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, noosphere AS $$
DECLARE e record; led jsonb := '[]'::jsonb; crd jsonb := '[]'::jsonb;
BEGIN
    FOR e IN SELECT * FROM noosphere.demo_edits WHERE restored_at IS NULL ORDER BY id DESC LOOP
        IF e.kind = 'ledger' THEN
            PERFORM set_config('noosphere.demo_tamper', 'on', true);
            UPDATE noosphere.ledger SET body = e.before WHERE idx = e.ref::bigint;
            PERFORM set_config('noosphere.demo_tamper', 'off', true);
            led := led || to_jsonb(e.ref::bigint);
        ELSE
            UPDATE noosphere.cards SET sealed = e.before,
                   status = CASE WHEN status = 'quarantined' THEN coalesce(e.status_before, 'sealed') ELSE status END
                WHERE card_id = e.ref;
            crd := crd || to_jsonb(e.ref);
        END IF;
        UPDATE noosphere.demo_edits SET restored_at = now() WHERE id = e.id;
    END LOOP;
    RETURN jsonb_build_object('ledger', led, 'cards', crd);
END $$;

-- ---------------------------------------------------------------------------------------------- privileges
-- The vault role: read and append, the narrow updates the vault makes, nothing on the ledger but SELECT and INSERT, no
-- ownership, nothing outside this schema (testbed_truth is refused to it by name below).
REVOKE ALL ON SCHEMA noosphere FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA noosphere FROM PUBLIC;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA noosphere FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA noosphere FROM :"vault_role";
GRANT USAGE ON SCHEMA noosphere TO :"vault_role";
GRANT SELECT, INSERT ON noosphere.cards, noosphere.candidates, noosphere.alerts, noosphere.ledger TO :"vault_role";
GRANT UPDATE (status, revoked_reason) ON noosphere.cards TO :"vault_role";
GRANT UPDATE (status, reason, decided_at) ON noosphere.candidates TO :"vault_role";
GRANT UPDATE (count, acked_at, acked_by) ON noosphere.alerts TO :"vault_role";
GRANT USAGE, SELECT ON SEQUENCE noosphere.alerts_id_seq TO :"vault_role";
GRANT EXECUTE ON FUNCTION noosphere.demo_tamper_ledger(bigint), noosphere.demo_set_sealed(text, jsonb),
      noosphere.demo_restore() TO :"vault_role";
DO $$ BEGIN
    IF EXISTS (SELECT FROM pg_namespace WHERE nspname = 'testbed_truth') THEN
        REVOKE ALL ON SCHEMA testbed_truth FROM :"vault_role";
        REVOKE ALL ON ALL TABLES IN SCHEMA testbed_truth FROM :"vault_role";
    END IF;
END $$;
