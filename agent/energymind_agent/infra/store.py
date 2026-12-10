"""SQLite durability: investigation state, idempotent tool responses, execution reservations, first-writer proposals.

Every write is a short IMMEDIATE transaction, so two worker processes on one file cannot interleave. The same
interface is meant to move to PostgreSQL (plan T17) without changing the engine.
"""
from __future__ import annotations

import json
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from datetime import datetime, timezone

_SCHEMA = """
CREATE TABLE IF NOT EXISTS incident_versions (incident_id TEXT PRIMARY KEY, latest INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS investigations (
  thread_id TEXT PRIMARY KEY, incident_id TEXT NOT NULL, incident_version INTEGER NOT NULL,
  status TEXT NOT NULL, deadline TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS leases (name TEXT PRIMARY KEY, owner TEXT NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS inbox (thread_id TEXT PRIMARY KEY, body TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS idempotency (key TEXT PRIMARY KEY, response TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reservations (
  key TEXT PRIMARY KEY, action_hash TEXT NOT NULL, incident_version INTEGER NOT NULL, state TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS proposals (
  incident_id TEXT NOT NULL, incident_version INTEGER NOT NULL, proposal_id TEXT NOT NULL, body TEXT NOT NULL,
  PRIMARY KEY (incident_id, incident_version));
CREATE TABLE IF NOT EXISTS decisions (thread_id TEXT NOT NULL, action_hash TEXT NOT NULL,
  PRIMARY KEY (thread_id, action_hash));
CREATE TABLE IF NOT EXISTS overrides (action_hash TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS incidents (incident_id TEXT PRIMARY KEY, feeder_id TEXT NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS detections (
  id INTEGER PRIMARY KEY AUTOINCREMENT, node_id TEXT NOT NULL, channel TEXT NOT NULL, ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS rejected_inputs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, raw TEXT NOT NULL, reason TEXT NOT NULL, ts TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS inspections (
  ticket_id TEXT PRIMARY KEY, incident_id TEXT NOT NULL, incident_version INTEGER NOT NULL, action_hash TEXT NOT NULL,
  node_id TEXT NOT NULL, reason_code TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS work_orders (
  work_order_id TEXT PRIMARY KEY, investigation_id TEXT, incident_id TEXT NOT NULL, incident_version INTEGER NOT NULL,
  action TEXT NOT NULL, action_hash TEXT NOT NULL UNIQUE, approval_id TEXT, approver_id TEXT NOT NULL,
  node_id TEXT NOT NULL, who TEXT NOT NULL, what TEXT NOT NULL, where_node TEXT NOT NULL, due TEXT NOT NULL,
  checklist TEXT NOT NULL, status TEXT NOT NULL, outcome_note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS quality_effects (
  effect_id TEXT PRIMARY KEY, action_hash TEXT NOT NULL, action TEXT NOT NULL, node_id TEXT NOT NULL,
  channels TEXT NOT NULL, window_start TEXT, window_end TEXT, status TEXT NOT NULL, expires_at TEXT NOT NULL,
  detail TEXT NOT NULL, created_at TEXT NOT NULL, closed_reason TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS outbox (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL UNIQUE, event_type TEXT NOT NULL,
  entity_id TEXT NOT NULL, entity_version INTEGER NOT NULL, body TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evidence_reports (evidence_id TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS customer_replies (
  incident_id TEXT NOT NULL, house TEXT NOT NULL, agree INTEGER NOT NULL, comment TEXT NOT NULL, created_at TEXT NOT NULL,
  PRIMARY KEY (incident_id, house));
CREATE TABLE IF NOT EXISTS customer_requests (
  request_id TEXT PRIMARY KEY, house TEXT NOT NULL, subject TEXT NOT NULL, text TEXT NOT NULL, status TEXT NOT NULL,
  created_at TEXT NOT NULL, reply TEXT NOT NULL DEFAULT '', replied_at TEXT, replied_by TEXT);
CREATE TABLE IF NOT EXISTS request_messages (
  request_id TEXT NOT NULL, seq INTEGER NOT NULL, author TEXT NOT NULL, text TEXT NOT NULL, at TEXT NOT NULL,
  by TEXT NOT NULL DEFAULT '', PRIMARY KEY (request_id, seq));
CREATE TABLE IF NOT EXISTS customer_consent (
  house TEXT PRIMARY KEY, granted INTEGER NOT NULL, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS customer_equipment (
  item_id TEXT PRIMARY KEY, house TEXT NOT NULL, kind TEXT NOT NULL, name TEXT NOT NULL, power_w REAL NOT NULL,
  hours_per_day REAL NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS executions (
  key TEXT PRIMARY KEY, execution_id TEXT NOT NULL, action_hash TEXT NOT NULL, state TEXT NOT NULL,
  detail TEXT NOT NULL, finished_at TEXT NOT NULL);
"""


class Store:
    def __init__(self, path):
        self.path = str(path)
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)  # executescript commits by itself, so it must not run inside _tx()
        finally:
            db.close()

    @contextmanager
    def _tx(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.execute("COMMIT")
        except BaseException:
            try:
                db.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            db.close()

    def _one(self, sql: str, args: Iterable = ()):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            return db.execute(sql, tuple(args)).fetchone()
        finally:
            db.close()

    def _all(self, sql: str, args: Iterable = ()):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            return db.execute(sql, tuple(args)).fetchall()
        finally:
            db.close()

    # ---- incident versions ----
    def register_version(self, incident_id: str, version: int) -> int:
        with self._tx() as db:
            row = db.execute("SELECT latest FROM incident_versions WHERE incident_id=?", (incident_id,)).fetchone()
            latest = max(version, row[0]) if row else version
            db.execute("INSERT INTO incident_versions VALUES (?,?) ON CONFLICT(incident_id) DO UPDATE SET latest=?",
                       (incident_id, latest, latest))
            return latest

    def latest_version(self, incident_id: str) -> int:
        row = self._one("SELECT latest FROM incident_versions WHERE incident_id=?", (incident_id,))
        return row[0] if row else 0

    # ---- status projection: a HINT to find threads (the LangGraph checkpoint is the truth) ----
    def project(self, thread_id: str, incident_id: str, version: int, status: str, deadline_iso: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._tx() as db:
            db.execute("INSERT INTO investigations VALUES (?,?,?,?,?,?) ON CONFLICT(thread_id) DO UPDATE "
                       "SET status=?, updated_at=?", (thread_id, incident_id, version, status, deadline_iso, now,
                                                      status, now))

    def status_of(self, thread_id: str) -> str | None:
        row = self._one("SELECT status FROM investigations WHERE thread_id=?", (thread_id,))
        return row[0] if row else None

    def list_investigations(self, statuses: Iterable[str]) -> list[tuple[str, str, str]]:
        """(thread_id, status, deadline_iso) of investigations whose projected status is in the given statuses."""
        statuses = list(statuses)
        marks = ",".join("?" for _ in statuses)
        return self._all(f"SELECT thread_id, status, deadline FROM investigations WHERE status IN ({marks})", statuses)

    def investigation_stamps(self, statuses: Iterable[str]) -> list[tuple[str, str, str]]:
        """(thread_id, status, updated_at) of investigations whose projected status is in the given statuses."""
        statuses = list(statuses)
        marks = ",".join("?" for _ in statuses)
        return self._all(f"SELECT thread_id, status, updated_at FROM investigations WHERE status IN ({marks})", statuses)

    def finished_before(self, statuses: Iterable[str], before_iso: str) -> list[str]:
        """Threads whose projected status is one of `statuses` and that last changed before `before_iso`."""
        statuses = list(statuses)
        marks = ",".join("?" for _ in statuses)
        return [r[0] for r in self._all(f"SELECT thread_id FROM investigations WHERE status IN ({marks}) AND updated_at < ?",
                                        [*statuses, before_iso])]

    def threads_of(self, incident_id: str) -> list[str]:
        return [r[0] for r in self._all("SELECT thread_id FROM investigations WHERE incident_id=? "
                                        "ORDER BY incident_version", (incident_id,))]

    def count_by_status(self) -> dict[str, int]:
        return {r[0]: r[1] for r in self._all("SELECT status, COUNT(*) FROM investigations GROUP BY status")}

    # ---- inbox: an accepted request is investigated even if the process dies before starting it (plan D6) ----
    def inbox_put(self, thread_id: str, body: str) -> None:
        with self._tx() as db:
            db.execute("INSERT OR IGNORE INTO inbox (thread_id, body) VALUES (?,?)", (thread_id, body))

    def inbox_done(self, thread_id: str) -> None:
        with self._tx() as db:
            db.execute("UPDATE inbox SET done=1 WHERE thread_id=?", (thread_id,))

    def inbox_get(self, thread_id: str) -> str | None:
        row = self._one("SELECT body FROM inbox WHERE thread_id=?", (thread_id,))
        return row[0] if row else None

    def inbox_pending(self) -> list[tuple[str, str]]:
        return [(r[0], r[1]) for r in self._all("SELECT thread_id, body FROM inbox WHERE done=0")]

    # ---- leases: one worker per investigation thread (wall-clock TTL, so a dead worker's lease expires) ----
    def acquire_lease(self, name: str, owner: str, ttl_s: float) -> bool:
        now = time.time()
        with self._tx() as db:
            row = db.execute("SELECT owner, expires FROM leases WHERE name=?", (name,)).fetchone()
            if row is None:
                db.execute("INSERT INTO leases VALUES (?,?,?)", (name, owner, now + ttl_s))
                return True
            if row[0] == owner or row[1] <= now:
                db.execute("UPDATE leases SET owner=?, expires=? WHERE name=?", (owner, now + ttl_s, name))
                return True
            return False

    def lease_held(self, name: str, owner: str) -> bool:
        row = self._one("SELECT owner, expires FROM leases WHERE name=?", (name,))
        return bool(row and row[0] == owner and row[1] > time.time())

    def release_lease(self, name: str, owner: str) -> None:
        with self._tx() as db:
            db.execute("DELETE FROM leases WHERE name=? AND owner=?", (name, owner))

    # ---- idempotent tool responses ----
    def get_or_run(self, key: str, fn: Callable[[], str]) -> str:
        row = self._one("SELECT response FROM idempotency WHERE key=?", (key,))
        if row:
            return row[0]
        value = fn()
        with self._tx() as db:
            db.execute("INSERT OR IGNORE INTO idempotency VALUES (?,?)", (key, value))
            return db.execute("SELECT response FROM idempotency WHERE key=?", (key,)).fetchone()[0]

    # ---- proposals: the first writer for an incident version wins ----
    def insert_proposal(self, incident_id: str, version: int, proposal_id: str, body: str, *,
                        event: dict | None = None) -> bool:
        with self._tx() as db:
            first = db.execute("INSERT OR IGNORE INTO proposals VALUES (?,?,?,?)",
                               (incident_id, version, proposal_id, body)).rowcount == 1
            if first and event:
                self._outbox(db, event)
            return first

    def get_proposal(self, incident_id: str, version: int) -> str | None:
        row = self._one("SELECT body FROM proposals WHERE incident_id=? AND incident_version=?", (incident_id, version))
        return row[0] if row else None

    def proposal_by_id(self, proposal_id: str) -> tuple[str, int, str] | None:
        row = self._one("SELECT incident_id, incident_version, body FROM proposals WHERE proposal_id=?", (proposal_id,))
        return tuple(row) if row else None

    # ---- engine-side execution reservations ----
    def reserve_execution(self, key: str, action_hash: str, version: int) -> bool:
        with self._tx() as db:
            return db.execute("INSERT OR IGNORE INTO reservations VALUES (?,?,?,?,?)",
                              (key, action_hash, version, "reserved", "")).rowcount == 1

    def get_reservation(self, key: str) -> dict | None:
        row = self._one("SELECT state, detail FROM reservations WHERE key=?", (key,))
        return {"state": row[0], "detail": row[1]} if row else None

    def set_reservation(self, key: str, state: str, detail: str = "") -> None:
        with self._tx() as db:
            db.execute("UPDATE reservations SET state=?, detail=? WHERE key=?", (state, detail, key))

    def release_reservation(self, key: str) -> None:
        with self._tx() as db:
            db.execute("DELETE FROM reservations WHERE key=? AND state='reserved'", (key,))

    # ---- one decision per (investigation, action): compare-and-set ----
    def claim_decision(self, thread_id: str, action_hash: str) -> bool:
        with self._tx() as db:
            return db.execute("INSERT OR IGNORE INTO decisions VALUES (?,?)", (thread_id, action_hash)).rowcount == 1

    def release_decision(self, thread_id: str, action_hash: str) -> None:
        with self._tx() as db:
            db.execute("DELETE FROM decisions WHERE thread_id=? AND action_hash=?", (thread_id, action_hash))

    # ---- human override actions (not part of the proposal, so the executor needs their body) ----
    def put_override(self, action_hash: str, body: str) -> None:
        with self._tx() as db:
            db.execute("INSERT OR IGNORE INTO overrides VALUES (?,?)", (action_hash, body))

    def get_override(self, action_hash: str) -> str | None:
        row = self._one("SELECT body FROM overrides WHERE action_hash=?", (action_hash,))
        return row[0] if row else None

    # ---- evidence reports: a report produced before the investigation (the physics watch's law report) ----
    def evidence_put(self, evidence_id: str, record: dict) -> None:
        """Keep the record for `evidence_id`. Evidence is immutable: a second put of the same id changes nothing."""
        with self._tx() as db:
            db.execute("INSERT OR IGNORE INTO evidence_reports VALUES (?,?)",
                       (evidence_id, json.dumps(record, sort_keys=True)))

    def evidence_get(self, evidence_id: str) -> dict | None:
        row = self._one("SELECT body FROM evidence_reports WHERE evidence_id=?", (evidence_id,))
        if not row:
            return None
        try:
            return json.loads(row[0])
        except ValueError:        # a corrupt row is as good as none: the caller falls back to the tool
            return None

    # ---- incident coordinator ----
    def next_counter(self, name: str) -> int:
        with self._tx() as db:
            row = db.execute("SELECT value FROM counters WHERE name=?", (name,)).fetchone()
            value = (row[0] if row else 0) + 1
            db.execute("INSERT INTO counters VALUES (?,?) ON CONFLICT(name) DO UPDATE SET value=?", (name, value, value))
            return value

    def incident_put(self, incident_id: str, feeder_id: str, body: dict) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO incidents VALUES (?,?,?) ON CONFLICT(incident_id) DO UPDATE SET body=?",
                       (incident_id, feeder_id, json.dumps(body, sort_keys=True), json.dumps(body, sort_keys=True)))

    def incident_get(self, incident_id: str) -> dict | None:
        row = self._one("SELECT body FROM incidents WHERE incident_id=?", (incident_id,))
        return json.loads(row[0]) if row else None

    def incidents_of_feeder(self, feeder_id: str) -> list[dict]:
        return [json.loads(r[0]) for r in self._all("SELECT body FROM incidents WHERE feeder_id=?", (feeder_id,))]

    def incidents_all(self) -> list[dict]:
        return [json.loads(r[0]) for r in self._all("SELECT body FROM incidents", ())]

    def detection_add(self, node_id: str, channel: str, ts: float) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO detections (node_id, channel, ts) VALUES (?,?,?)", (node_id, channel, ts))

    def detections_since(self, node_id: str, channel: str, since_ts: float) -> int:
        row = self._one("SELECT COUNT(*) FROM detections WHERE node_id=? AND channel=? AND ts>=?",
                        (node_id, channel, since_ts))
        return row[0]

    def rejected_add(self, raw: dict, reason: str) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO rejected_inputs (raw, reason, ts) VALUES (?,?,?)",
                       (json.dumps(raw, default=str), reason, datetime.now(timezone.utc).isoformat()))

    def rejected_list(self) -> list[dict]:
        return [{"id": r[0], "raw": json.loads(r[1]), "reason": r[2], "ts": r[3]}
                for r in self._all("SELECT id, raw, reason, ts FROM rejected_inputs ORDER BY id")]

    # ---- executor-side table (the external system's own record) ----
    def exec_get(self, key: str) -> dict | None:
        row = self._one("SELECT execution_id, action_hash, state, detail, finished_at FROM executions WHERE key=?", (key,))
        return dict(zip(("execution_id", "action_hash", "state", "detail", "finished_at"), row)) if row else None

    def exec_put(self, key: str, execution_id: str, action_hash: str, state: str, detail: str, finished_at: str, *,
                 event: dict | None = None) -> bool:
        with self._tx() as db:
            first = db.execute("INSERT OR IGNORE INTO executions VALUES (?,?,?,?,?,?)",
                               (key, execution_id, action_hash, state, detail, finished_at)).rowcount == 1
            if first and event:
                self._outbox(db, event)
            return first

    # ---- outbox (report Table 9): an event exists iff the change it reports was committed ----
    @staticmethod
    def _outbox(db, event: dict) -> None:
        db.execute("INSERT OR IGNORE INTO outbox (event_id, event_type, entity_id, entity_version, body, created_at) "
                   "VALUES (?,?,?,?,?,?)", (event["event_id"], event["event_type"], event["entity_id"],
                                             event["entity_version"], json.dumps(event, sort_keys=True, default=str),
                                             event["produced_at"]))

    def outbox_add(self, event: dict) -> None:
        """For changes whose state lives in the LangGraph checkpoint: the event id is derived from the content, so a
        replayed node re-emits the SAME event (deduplicated here and by consumers)."""
        with self._tx() as db:
            self._outbox(db, event)

    def incident_commit(self, incident_id: str, feeder_id: str, body: dict, version: int, *, event: dict) -> None:
        """Incident body, its version and its incident.updated event in ONE transaction."""
        with self._tx() as db:
            db.execute("INSERT INTO incidents VALUES (?,?,?) ON CONFLICT(incident_id) DO UPDATE SET body=?",
                       (incident_id, feeder_id, json.dumps(body, sort_keys=True), json.dumps(body, sort_keys=True)))
            row = db.execute("SELECT latest FROM incident_versions WHERE incident_id=?", (incident_id,)).fetchone()
            latest = max(version, row[0]) if row else version
            db.execute("INSERT INTO incident_versions VALUES (?,?) ON CONFLICT(incident_id) DO UPDATE SET latest=?",
                       (incident_id, latest, latest))
            self._outbox(db, event)

    def events_after(self, cursor: int, limit: int) -> list[tuple[int, dict]]:
        rows = self._all("SELECT seq, body FROM outbox WHERE seq>? ORDER BY seq LIMIT ?", (cursor, limit))
        return [(seq, json.loads(body)) for seq, body in rows]

    # ---- inspection tickets: the effect of an approved request_inspection (a human goes on site) ----
    def inspection_open(self, ticket_id: str, incident_id: str, incident_version: int, action_hash: str, node_id: str,
                        reason_code: str, created_at: str) -> bool:
        with self._tx() as db:
            cur = db.execute("INSERT OR IGNORE INTO inspections VALUES (?,?,?,?,?,?,?,?)",
                             (ticket_id, incident_id, incident_version, action_hash, node_id, reason_code, "open",
                              created_at))
            return cur.rowcount == 1

    def inspection_report(self, ticket_id: str) -> bool:
        """An open ticket becomes 'reported' (the inspector's finding is in the audit). False if it was not open."""
        with self._tx() as db:
            cur = db.execute("UPDATE inspections SET status='reported' WHERE ticket_id=? AND status='open'", (ticket_id,))
            return cur.rowcount == 1

    def inspections(self, status: str | None = None) -> list[dict]:
        cols = ["ticket_id", "incident_id", "incident_version", "action_hash", "node_id", "reason_code", "status",
                "created_at"]
        rows = self._all("SELECT * FROM inspections" + (" WHERE status=?" if status else "") + " ORDER BY created_at",
                         (status,) if status else ())
        return [dict(zip(cols, r)) for r in rows]

    # ---- work orders: what a person is asked to do once an action is approved (2.7.0). One per approved action. ----
    _WO_COLS = ["work_order_id", "investigation_id", "incident_id", "incident_version", "action", "action_hash",
                "approval_id", "approver_id", "node_id", "who", "what", "where_node", "due", "checklist", "status",
                "outcome_note", "created_at", "updated_at"]

    def _wo(self, row) -> dict | None:
        if row is None:
            return None
        d = dict(zip(self._WO_COLS, row))
        d["checklist"], d["where"] = json.loads(d["checklist"]), d.pop("where_node")
        return d

    def workorder_open(self, wo: dict) -> bool:
        """Open the work order of an approved action. False if that action already has one (first writer wins)."""
        with self._tx() as db:
            cur = db.execute(f"INSERT OR IGNORE INTO work_orders ({', '.join(self._WO_COLS)}) VALUES "
                             f"({', '.join('?' for _ in self._WO_COLS)})",
                             (wo["work_order_id"], wo.get("investigation_id"), wo["incident_id"], wo["incident_version"],
                              wo["action"], wo["action_hash"], wo.get("approval_id"), wo["approver_id"], wo["node_id"],
                              wo["who"], wo["what"], wo["where"], wo["due"], json.dumps(wo["checklist"]), "open", "",
                              wo["created_at"], wo["created_at"]))
            return cur.rowcount == 1

    def workorder_get(self, work_order_id: str) -> dict | None:
        return self._wo(self._one(f"SELECT {', '.join(self._WO_COLS)} FROM work_orders WHERE work_order_id=?",
                                  (work_order_id,)))

    def workorder_by_action(self, action_hash: str) -> dict | None:
        return self._wo(self._one(f"SELECT {', '.join(self._WO_COLS)} FROM work_orders WHERE action_hash=?",
                                  (action_hash,)))

    def workorders(self, status: str | None = None, incident_id: str | None = None) -> list[dict]:
        where, args = [], []
        for col, v in (("status", status), ("incident_id", incident_id)):
            if v:
                where.append(f"{col}=?")
                args.append(v)
        rows = self._all(f"SELECT {', '.join(self._WO_COLS)} FROM work_orders"
                         + (f" WHERE {' AND '.join(where)}" if where else "") + " ORDER BY created_at, work_order_id", args)
        return [self._wo(r) for r in rows]

    def workorder_set_status(self, work_order_id: str, status: str, note: str, now_iso: str, *,
                             allowed_from: Iterable[str]) -> bool:
        """Move a work order to `status` if it is now in one of `allowed_from`. False: it is not (nothing changes)."""
        allowed_from = list(allowed_from)
        marks = ",".join("?" for _ in allowed_from)
        with self._tx() as db:
            cur = db.execute(f"UPDATE work_orders SET status=?, outcome_note=CASE WHEN ?='' THEN outcome_note ELSE ? END, "
                             f"updated_at=? WHERE work_order_id=? AND status IN ({marks})",
                             (status, note, note, now_iso, work_order_id, *allowed_from))
            return cur.rowcount == 1

    # ---- the customer's side: their answer on a case, their requests to STEG and the operator's replies ----
    def customer_reply_set(self, incident_id: str, house: str, agree: bool, comment: str, now_iso: str) -> None:
        """One answer per house and case; a later answer replaces the earlier one (the audit keeps both)."""
        with self._tx() as db:
            db.execute("INSERT INTO customer_replies VALUES (?,?,?,?,?) ON CONFLICT(incident_id, house) "
                       "DO UPDATE SET agree=?, comment=?, created_at=?",
                       (incident_id, house, int(agree), comment, now_iso, int(agree), comment, now_iso))

    def customer_replies(self, incident_id: str, house: str | None = None) -> list[dict]:
        rows = self._all("SELECT house, agree, comment, created_at FROM customer_replies WHERE incident_id=?"
                         + (" AND house=?" if house else "") + " ORDER BY created_at",
                         [incident_id, *([house] if house else [])])
        return [{"house": h, "agree": bool(a), "comment": cm, "at": at} for h, a, cm, at in rows]

    _REQ_COLS = ["request_id", "house", "subject", "text", "status", "created_at", "reply", "replied_at", "replied_by"]

    def request_add(self, req: dict) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO customer_requests (request_id, house, subject, text, status, created_at) "
                       "VALUES (?,?,?,?,?,?)", (req["request_id"], req["house"], req["subject"], req["text"], "open",
                                                req["created_at"]))

    def request_get(self, request_id: str) -> dict | None:
        row = self._one(f"SELECT {', '.join(self._REQ_COLS)} FROM customer_requests WHERE request_id=?", (request_id,))
        return dict(zip(self._REQ_COLS, row)) if row else None

    def requests(self, house: str | None = None, status: str | None = None) -> list[dict]:
        where = [f"{col}=?" for col, v in (("house", house), ("status", status)) if v]
        rows = self._all(f"SELECT {', '.join(self._REQ_COLS)} FROM customer_requests"
                         + (f" WHERE {' AND '.join(where)}" if where else "") + " ORDER BY created_at DESC, request_id",
                         [v for v in (house, status) if v])
        return [dict(zip(self._REQ_COLS, r)) for r in rows]

    # ---- whether a customer lets STEG look at their consumption (the latest answer; the audit keeps every one) ----
    def consent_set(self, house: str, granted: bool, now_iso: str) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO customer_consent VALUES (?,?,?) ON CONFLICT(house) DO UPDATE SET granted=excluded.granted, "
                       "at=excluded.at", (house, int(granted), now_iso))

    def refused_houses(self) -> set[str]:
        return {r[0] for r in self._all("SELECT house FROM customer_consent WHERE granted=0")}

    def consent(self, house: str) -> dict:
        row = self._one("SELECT granted, at FROM customer_consent WHERE house=?", (house,))
        return {"house": house, "status": ("granted" if row[0] else "refused") if row else "unanswered",
                "at": row[1] if row else None}

    # ---- the equipment a customer declares for their own house (their words, used for estimates only) ----
    _EQ_COLS = ["item_id", "house", "kind", "name", "power_w", "hours_per_day", "created_at"]

    def equipment_add(self, item: dict) -> None:
        with self._tx() as db:
            db.execute(f"INSERT INTO customer_equipment ({', '.join(self._EQ_COLS)}) VALUES (?,?,?,?,?,?,?)",
                       [item[k] for k in self._EQ_COLS])

    def equipment(self, house: str) -> list[dict]:
        rows = self._all(f"SELECT {', '.join(self._EQ_COLS)} FROM customer_equipment WHERE house=? "
                         "ORDER BY created_at, item_id", (house,))
        return [dict(zip(self._EQ_COLS, r)) for r in rows]

    def equipment_remove(self, house: str, item_id: str) -> bool:
        with self._tx() as db:
            return db.execute("DELETE FROM customer_equipment WHERE house=? AND item_id=?", (house, item_id)).rowcount == 1

    def request_reply(self, request_id: str, reply: str, by: str, now_iso: str) -> bool:
        """STEG's answer: one more message of the thread (the reply columns keep the latest, for older readers)."""
        if self.request_get(request_id) is None:
            return False
        self.request_message_add(request_id, "steg", reply, now_iso, by)
        return True

    # ---- request threads: client <-> STEG, and the agent -> STEG (internal). status: open = STEG's turn,
    # answered = the client's turn, closed. The opening message is the request's own text. ----
    def request_open(self, house: str, subject: str, text: str, author: str, now_iso: str, by: str = "") -> str:
        rid = f"R-{secrets.token_hex(4)}"
        with self._tx() as db:
            db.execute("INSERT INTO customer_requests (request_id, house, subject, text, status, created_at) "
                       "VALUES (?,?,?,?,?,?)", (rid, house, subject, text, "answered" if author == "steg" else "open", now_iso))
            db.execute("INSERT INTO request_messages VALUES (?,?,?,?,?,?)", (rid, 0, author, text, now_iso, by))
        return rid

    def request_message_add(self, request_id: str, author: str, text: str, now_iso: str, by: str = "") -> None:
        legacy = self._one("SELECT COUNT(*) FROM request_messages WHERE request_id=?", (request_id,))[0] == 0
        with self._tx() as db:
            if legacy:                       # a thread from before messages: its opening text and any reply first
                old = db.execute("SELECT text, created_at, reply, replied_at, replied_by FROM customer_requests "
                                 "WHERE request_id=?", (request_id,)).fetchone()
                db.execute("INSERT INTO request_messages VALUES (?,?,?,?,?,?)", (request_id, 0, "client", old[0], old[1], ""))
                if old[2]:
                    db.execute("INSERT INTO request_messages VALUES (?,?,?,?,?,?)",
                               (request_id, 1, "steg", old[2], old[3] or old[1], old[4] or ""))
            seq = db.execute("SELECT COALESCE(MAX(seq), -1) + 1 FROM request_messages WHERE request_id=?",
                             (request_id,)).fetchone()[0]
            db.execute("INSERT INTO request_messages VALUES (?,?,?,?,?,?)", (request_id, seq, author, text, now_iso, by))
            if author == "steg":
                db.execute("UPDATE customer_requests SET status='answered', reply=?, replied_at=?, replied_by=? "
                           "WHERE request_id=?", (text, now_iso, by, request_id))
            else:
                db.execute("UPDATE customer_requests SET status='open' WHERE request_id=?", (request_id,))

    def request_close(self, request_id: str) -> bool:
        with self._tx() as db:
            return db.execute("UPDATE customer_requests SET status='closed' WHERE request_id=?", (request_id,)).rowcount == 1

    def _thread(self, row: dict) -> dict:
        msgs = [dict(zip(("author", "text", "at", "by"), m)) for m in self._all(
            "SELECT author, text, at, by FROM request_messages WHERE request_id=? ORDER BY seq", (row["request_id"],))]
        if not msgs:                         # a thread from before messages
            msgs = [{"author": "client", "text": row["text"], "at": row["created_at"], "by": ""}]
            if row["reply"]:
                msgs.append({"author": "steg", "text": row["reply"], "at": row["replied_at"], "by": row["replied_by"] or ""})
        return {**row, "origin": msgs[0]["author"], "messages": msgs, "last_at": msgs[-1]["at"]}

    def request_thread(self, request_id: str) -> dict | None:
        row = self.request_get(request_id)
        return self._thread(row) if row else None

    def threads(self, house: str | None = None, status: str | None = None, for_client: bool = False) -> list[dict]:
        """Newest activity first; a client never sees the agent's internal requests to STEG."""
        out = [self._thread(r) for r in self.requests(house, status)]
        out = [t for t in out if not (for_client and t["origin"] == "agent")]
        return sorted(out, key=lambda t: str(t["last_at"]), reverse=True)
