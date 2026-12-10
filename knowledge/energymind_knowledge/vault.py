"""The Noosphere vault: a card is made on approval, shared only sealed, read only verified, and every misstep is told.

    candidate (reduced, pending) --approve by a client or a STEG operator--> k-anonymity check, identity check
        --> sealed (signed by this site, encrypted for the recipients) --> ledger "publish" + index entry
    a reader's `retrieve` finds sealed ids in the index and opens each one through `cardvault.open_card`:
        OK            -> the card is returned with its integrity metadata, a ledger "read" is written
        anything else -> the card is NOT returned; a ledger event and an alert row (for the technical manager) are
                         written; a TAMPERED card is quarantined (retrieval blocked) until someone acts on it. A
                         KEY_MISMATCH (this site's keys are not the ones the card was sealed with) is told at a lower
                         severity and quarantines nothing: the card opens again once the right keys are back

The ledger is a hash chain over events (publish, read, denied, revoke, tamper_detected). It records who (a role id or a
site id), what card and when, never what the card says. Alerts are produced only by those real verification outcomes.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from typing import Callable

from .cardvault import (ALL_SITES, THIS_SITE, Opened, Outcome, PublicKeys, SiteKeys, lint_body, new_site_keys,
                        open_card, seal, verify_chain)
from .kanon import DEFAULT_K, Catalogue, anonymise

APPROVER_ROLES = ("client", "operator")        # the client or the STEG operator: nobody else turns an anomaly into a card
CARD_KEYS = {"card_id", "version", "equipment_class", "verified_cause", "supported_checks", "signature", "scope",
             "valid_until", "origin_kind", "k", "generalisation"}
IDENTITY_WORDS = ("house", "node", "operator", "reviewer", "approver", "feeder", "site", "asset", "meter_id", "owner",
                  "customer", "client", "user", "name", "time", "date_of", "decided", "created", "ts", "series", "raw",
                  "samples", "values", "trace")
SIGNATURE_KEY = re.compile(r"(label|confidence|duration|channel|res|out)_[a-z_]+")
SCOPE = re.compile(r"epoch:\d{4}-Q[1-4]/equipment:[A-Za-z0-9_.-]+")
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
SEVERITY = {Outcome.UNAUTHORIZED: "high", Outcome.TAMPERED: "critical", Outcome.LEDGER_BROKEN: "critical",
            Outcome.KEY_MISMATCH: "medium"}
KIND = {Outcome.UNAUTHORIZED: "unauthorized_access", Outcome.TAMPERED: "integrity", Outcome.LEDGER_BROKEN: "integrity",
        Outcome.KEY_MISMATCH: "key_mismatch"}
EVENT = {Outcome.OK: "read", Outcome.UNAUTHORIZED: "denied", Outcome.TAMPERED: "tamper_detected",
         Outcome.LEDGER_BROKEN: "tamper_detected", Outcome.KEY_MISMATCH: "key_mismatch"}
LEDGER_WIDE = "*ledger*"


class Refused(ValueError):
    """The vault declined: `code` is role | state | kanon | identity | recipients | reason."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def validate_card(card: dict) -> None:
    """A card carries the lesson and nothing that points at a house, a person or a moment. Anything else is refused."""
    extra = sorted(set(card) - CARD_KEYS)
    if extra:
        ident = [k for k in extra if any(w in k.lower() for w in IDENTITY_WORDS)]
        raise Refused("identity", f"a card may not carry {extra}" + (f" (identity or raw-data fields: {ident})" if ident else ""))
    missing = sorted(CARD_KEYS - set(card))
    if missing:
        raise Refused("identity", f"the card lacks {missing}")
    bad = [k for k in card["signature"] if not SIGNATURE_KEY.fullmatch(k)]
    if bad:
        raise Refused("identity", f"signature features {bad} are not allowed reduced features")
    if not SCOPE.fullmatch(str(card["scope"])):
        raise Refused("identity", "the scope must be a quarter of the year and an equipment class, never a date")
    if not DAY.fullmatch(str(card["valid_until"])):
        raise Refused("identity", "the expiry is a day, never a precise timestamp")
    try:
        lint_body(card)
    except ValueError as exc:
        raise Refused("identity", str(exc)) from None


class LedgerSnapshot:
    """The ledger as read once, verified once: what `open_card` asks of it."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self._broken = verify_chain(rows)

    def first_broken(self) -> int | None:
        return self._broken

    def publish_entry(self, card_id: str) -> dict | None:
        for r in self.rows:
            b = r.get("body") or {}
            if b.get("event") == "publish" and b.get("card_id") == card_id:
                return b
        return None


@dataclass
class Read:
    card_id: str
    outcome: Outcome
    reason: str = ""
    card: dict | None = None
    similarity: float | None = None
    integrity: dict | None = None
    alert: dict | None = None


@dataclass
class Retrieval:
    cards: list[Read] = field(default_factory=list)
    quarantined: list[Read] = field(default_factory=list)


class Vault:
    def __init__(self, store, keys, *, site: str = THIS_SITE, k: int = DEFAULT_K, now: Callable[[], datetime] | None = None,
                 index=None, catalogue: Catalogue | None = None, on_alert: Callable[[dict], None] | None = None):
        self.store, self.keys, self.site, self.k = store, keys, site, k
        self.index, self.catalogue = index, catalogue or (lambda: [])
        self._now = now or (lambda: datetime.now(timezone.utc))
        self.on_alert = on_alert
        # the chain head kept outside the database (the service's audit log): deleting trailing rows breaks the match
        self.anchor: Callable[[dict], None] | None = None
        self.last_anchor: Callable[[], dict | None] | None = None
        store.setup()

    # ------------------------------------------------------------ time and ledger helpers
    def _ts(self) -> str:
        return self._now().isoformat()

    def _log(self, event: str, card_id: str, **detail) -> dict:
        row = self.store.ledger_append({"event": event, "card_id": card_id, "ts": self._ts(), **detail})
        if self.anchor:
            self.anchor({"index": row["idx"], "hash": row["hash"]})
        return row

    def snapshot(self) -> LedgerSnapshot:
        return LedgerSnapshot(self.store.ledger_rows())

    # ------------------------------------------------------------ candidates
    def register_candidate(self, candidate: dict) -> dict:
        """A reduced candidate card waits here for a client or an operator. Registering twice changes nothing."""
        row = {"candidate_id": candidate["candidate_id"], "status": "pending", "body": candidate, "reason": "",
               "created_at": self._ts(), "decided_at": None}
        created = self.store.candidate_put(row)
        return {"candidate_id": row["candidate_id"], "status": (self.store.candidate_get(row["candidate_id"]) or row)["status"],
                "created": created}

    def decline(self, candidate_id: str, role: str, reason: str) -> dict:
        self._need_approver(role)
        if not reason.strip():
            raise Refused("reason", "declining a candidate needs a reason")
        cand = self._candidate(candidate_id, pending=True)
        self.store.candidate_update(candidate_id, status="declined", reason=reason.strip()[:300], decided_at=self._ts())
        return {"candidate_id": cand["candidate_id"], "status": "declined"}

    def _candidate(self, candidate_id: str, *, pending: bool = False) -> dict:
        cand = self.store.candidate_get(candidate_id)
        if cand is None:
            raise KeyError(candidate_id)
        if pending and cand["status"] not in ("pending",):
            raise Refused("state", f"candidate {candidate_id} is {cand['status']}")
        return cand

    @staticmethod
    def _need_approver(role: str) -> None:
        if role not in APPROVER_ROLES:
            raise Refused("role", f"role {role!r} may not approve a card: only a client or a STEG operator can")

    def recipients_for(self, requested: list[str] | None) -> list[str]:
        known = set(self.keys.sites())
        chosen = set(requested) if requested else known
        unknown = sorted(chosen - known)
        if unknown:
            raise Refused("recipients", f"no public keys for {unknown}")
        return sorted(chosen | {self.site})        # the origin can always read its own cards

    def approve(self, candidate_id: str, role: str) -> dict:
        """A person agrees the lesson is right. Nothing is sealed or shared yet: that is `publish`, a second decision."""
        self._need_approver(role)
        cand = self._candidate(candidate_id)
        if cand["status"] in ("approved", "published"):
            return {"candidate_id": candidate_id, "status": cand["status"]}
        if cand["status"] != "pending":
            raise Refused("state", f"candidate {candidate_id} is {cand['status']}")
        self.store.candidate_update(candidate_id, status="approved", decided_at=self._ts())
        return {"candidate_id": candidate_id, "status": "approved"}

    def publish(self, candidate_id: str, role: str, *, recipients: list[str] | None = None) -> dict:
        """The one door from an approved lesson to a shared card. Raises Refused (role, kanon, identity, recipients, state)."""
        self._need_approver(role)
        cand = self._candidate(candidate_id)
        card_id = "N-" + hashlib.sha256(candidate_id.encode()).hexdigest()[:10]
        existing = self.store.card_get(card_id)
        if existing is None:
            if cand["status"] != "approved":
                raise Refused("state", f"candidate {candidate_id} is {cand['status']}: approve it before publishing")
            body = cand["body"]
            ka = anonymise(body.get("signature") or {}, self.catalogue, self.k)
            if not ka.ok:
                self.store.candidate_update(candidate_id, status="refused", reason=ka.reason[:300], decided_at=self._ts())
                raise Refused("kanon", ka.reason)
            card = {"card_id": card_id, "version": 1, "equipment_class": body["equipment_class"],
                    "verified_cause": body["verified_cause"], "supported_checks": list(body.get("supported_checks") or []),
                    "signature": ka.signature, "scope": body["proposed_scope"],
                    "valid_until": str(body["expires_at"])[:10], "origin_kind": body.get("origin", "reviewed"),
                    "k": ka.k_found, "generalisation": ka.level}
            try:
                validate_card(card)
            except Refused as exc:
                self.store.candidate_update(candidate_id, status="refused", reason=str(exc)[:300], decided_at=self._ts())
                raise
            names = self.recipients_for(recipients)
            origin_keys = self.keys.private(self.site)
            sealed = seal(card, self.site, {s: self.keys.public(s) for s in names}, origin_keys=origin_keys)
            fp = origin_keys.public.fingerprint
            put = self.store.card_put({
                "card_id": card_id, "version": 1, "origin": self.site, "sealed": sealed, "status": "sealed",
                "fingerprint": fp, "equipment_class": card["equipment_class"], "k": card["k"],
                "valid_until": card["valid_until"], "candidate_id": candidate_id, "created_at": self._ts()})
            if put:                      # a racing approval stored it first: its publish entry is the only one
                self._log("publish", card_id, site=self.site, origin=self.site, recipients=names,
                          recipient_fingerprints=sealed["recipient_fingerprints"], content_hash=sealed["content_hash"],
                          approved_by_role=role, candidate_id=candidate_id, k=card["k"], fingerprint=fp, version=1)
            existing = self.store.card_get(card_id)
        if self.index is not None and existing["status"] == "sealed":
            self.index.upsert(card_id, self._card_signature(existing), equipment_class=existing["equipment_class"] or "",
                              valid_until=datetime.combine(datetime.fromisoformat(existing["valid_until"]).date(),
                                                           time.max, tzinfo=timezone.utc))
        if cand["status"] in ("pending", "approved"):
            self.store.candidate_update(candidate_id, status="published", decided_at=self._ts())
        return self.public_card(existing)

    def _card_signature(self, row: dict) -> dict:
        """The sealed card's own (already generalised) signature, read by this site for its index entry."""
        opened = self._open_row(row, self.site, self.snapshot())
        if not opened.ok:
            raise Refused("state", f"the card just sealed does not open ({opened.outcome.value}: {opened.reason})")
        return opened.card["signature"]

    # ------------------------------------------------------------ opening
    def _keys_of(self, site: str) -> SiteKeys | None:
        try:
            return self.keys.private(site)
        except KeyError:
            return None

    def _open_row(self, row: dict, reader_site: str, snap: LedgerSnapshot, reader_keys: SiteKeys | None = None) -> Opened:
        return open_card(row["sealed"], reader_site, reader_keys or self._keys_of(reader_site), snap, self.keys.public)

    def _record(self, card_id: str, reader_site: str, opened: Opened) -> dict | None:
        """Ledger event for any outcome; an alert row and, for tampering, a quarantine for any non-OK one."""
        out = opened.outcome
        detail = ({"fingerprint": opened.fingerprint, "k": (opened.card or {}).get("k")} if opened.ok
                  else {"reason": opened.reason[:200]})
        self._log(EVENT[out], card_id, site=reader_site, outcome=out.value, **detail)
        if opened.ok:
            return None
        if out is Outcome.TAMPERED:
            self.store.card_update(card_id, status="quarantined")
            if self.index is not None:
                self.index.block(card_id, "quarantined")
        return self._alert(KIND[out], SEVERITY[out], card_id, reader_site, out.value, opened.reason)

    def _alert(self, kind: str, severity: str, card_id: str, reader_site: str, outcome: str, reason: str) -> dict:
        same = next((a for a in self.store.alert_list(open_only=True)
                     if (a["kind"], a["card_id"], a["reader_site"], a["outcome"]) == (kind, card_id, reader_site, outcome)), None)
        if same is not None:
            self.store.alert_update(same["id"], count=same["count"] + 1)
            alert = self.store.alert_get(same["id"])
        else:
            alert = self.store.alert_add({"kind": kind, "severity": severity, "card_id": card_id, "reader_site": reader_site,
                                          "reason": reason[:300], "outcome": outcome, "count": 1,
                                          "created_at": self._ts(), "acked_at": None, "acked_by": None})
        if self.on_alert is not None:
            try:
                self.on_alert(alert)
            except Exception:  # noqa: BLE001 - telling the console never blocks the vault's own verdict
                pass
        return alert

    def integrity_of(self, opened: Opened) -> dict:
        c = opened.card or {}
        return {"status": "verified", "fingerprint": opened.fingerprint, "sealed_by": opened.sealed_by, "k": c.get("k"),
                "expires": c.get("valid_until"), "content_hash": opened.content_hash}

    def read(self, card_id: str, reader_site: str, *, reader_keys: SiteKeys | None = None,
             snap: LedgerSnapshot | None = None, similarity: float | None = None) -> Read:
        """Open one card for `reader_site` through the real verification. Never returns content on a non-OK outcome."""
        row = self.store.card_get(card_id)
        if row is None:
            raise KeyError(card_id)
        if row["status"] == "revoked":
            raise Refused("state", f"card {card_id} was revoked")
        if row["status"] == "quarantined":
            raise Refused("state", f"card {card_id} is quarantined after a failed integrity check")
        opened = self._open_row(row, reader_site, snap or self.snapshot(), reader_keys)
        alert = self._record(card_id, reader_site, opened)
        if not opened.ok:
            return Read(card_id, opened.outcome, opened.reason, alert=alert)
        return Read(card_id, Outcome.OK, card=opened.card, similarity=similarity, integrity=self.integrity_of(opened))

    def retrieve(self, signature: dict, *, equipment_class: str | None, top_k: int, reader_site: str | None = None) -> Retrieval:
        """Sealed ids from the index, each opened for `reader_site` (default: this site). Only OK cards come back."""
        if self.index is None:
            from .cases_index import CasesUnavailable
            raise CasesUnavailable("no card index configured")
        site = reader_site or self.site
        snap = self.snapshot()
        out = Retrieval()
        for card_id, score in self.index.search(signature, equipment_class=equipment_class, k=top_k):
            try:
                r = self.read(card_id, site, snap=snap, similarity=score)
            except (KeyError, Refused):
                continue                                  # revoked or quarantined in the meantime: never returned
            (out.cards if r.outcome is Outcome.OK else out.quarantined).append(r)
        return out

    # ------------------------------------------------------------ revoke
    def revoke(self, card_id: str, role: str, reason: str) -> dict:
        if not reason.strip():
            raise Refused("reason", "revoking a card needs a reason")
        row = self.store.card_get(card_id)
        if row is None:
            raise KeyError(card_id)
        if self.index is not None:
            self.index.block(card_id, "revoked")          # retrieval is blocked first
        self.store.card_update(card_id, status="revoked", revoked_reason=reason.strip()[:300])
        self._log("revoke", card_id, site=self.site, actor_role=role, reason=reason.strip()[:200])
        return {"card_id": card_id, "status": "revoked"}

    # ------------------------------------------------------------ integrity
    def scan(self, *, record: bool = False) -> list[dict]:
        """Integrity of every stored card, opened as its origin (a check, not a read: nothing is logged unless
        `record`, in which case a failure writes its ledger event and alert exactly as a real read would)."""
        snap = self.snapshot()
        out = []
        for row in self.store.card_list():
            status = row["status"]
            info = {"card_id": row["card_id"], "origin": row["origin"], "fingerprint": row["fingerprint"],
                    "k": row.get("k"), "valid_until": row.get("valid_until"), "equipment_class": row.get("equipment_class"),
                    "stored_status": status, "recipients": sorted((row["sealed"].get("wrapped_keys") or {}))}
            if status == "revoked":
                out.append({**info, "integrity": "revoked", "reason": row.get("revoked_reason")})
                continue
            opened = self._open_row(row, row["origin"], snap)
            if opened.ok:
                out.append({**info, "integrity": "verified" if status == "sealed" else status, "reason": ""})
            else:
                if record and status != "quarantined":
                    self._record(row["card_id"], row["origin"], opened)
                out.append({**info, "integrity": {Outcome.TAMPERED: "tampered", Outcome.LEDGER_BROKEN: "ledger_broken",
                                                  Outcome.UNAUTHORIZED: "unreadable",
                                                  Outcome.KEY_MISMATCH: "key_mismatch"}[opened.outcome],
                            "reason": opened.reason})
        return out

    def check_ledger(self, *, record: bool = True) -> dict:
        rows = self.store.ledger_rows()
        broken = verify_chain(rows)
        a = self.last_anchor() if broken is None and self.last_anchor else None
        if a and (a["index"] >= len(rows) or rows[a["index"]]["hash"] != a["hash"]):
            broken = min(a["index"], len(rows))         # rows the anchored head had are gone or rewritten
        if broken is not None and record:
            self._log("tamper_detected", LEDGER_WIDE, site=self.site, outcome=Outcome.LEDGER_BROKEN.value,
                      reason=f"chain breaks at entry {broken}")
            self._alert("integrity", "critical", LEDGER_WIDE, self.site, Outcome.LEDGER_BROKEN.value,
                        f"the ledger chain breaks at entry {broken}")
        return {"ok": broken is None, "first_broken": broken, "entries": len(rows),
                "head": rows[-1]["hash"] if rows else None}

    # ------------------------------------------------------------ alerts and ledger for the console
    def alerts(self, open_only: bool = False) -> list[dict]:
        return list(reversed(self.store.alert_list(open_only)))

    def ack(self, alert_id: int, by_role: str) -> dict:
        a = self.store.alert_get(alert_id)
        if a is None:
            raise KeyError(alert_id)
        if a.get("acked_at") is None:
            self.store.alert_update(alert_id, acked_at=self._ts(), acked_by=by_role)
        return self.store.alert_get(alert_id)

    def ledger_page(self, after: int = 0, limit: int = 50) -> dict:
        rows = self.store.ledger_rows()
        page = rows[max(after, 0):max(after, 0) + max(1, min(limit, 500))]
        return {"entries": [{"index": r["idx"], **{k: v for k, v in r["body"].items() if k != "idx"},
                             "hash": r["hash"], "prev_hash": r["prev_hash"]} for r in page],
                "next": max(after, 0) + len(page), "total": len(rows)}

    # ------------------------------------------------------------ demo controls: tamper for real, detect for real
    def demo_tamper_card(self, card_id: str) -> dict:
        """Flip one byte of the stored ciphertext (what an intruder with database access could do), then verify the
        card through the real path as its origin: the alert, if any, comes from cardvault, not from here."""
        import base64
        row = self.store.card_get(card_id)
        if row is None:
            raise KeyError(card_id)
        sealed = dict(row["sealed"])
        raw = bytearray(base64.urlsafe_b64decode(sealed["ciphertext"]))
        raw[len(raw) // 2] ^= 0x01
        sealed["ciphertext"] = base64.urlsafe_b64encode(bytes(raw)).decode("ascii")
        self.store.card_set_sealed(card_id, sealed)
        opened = self._open_row(self.store.card_get(card_id), row["origin"], self.snapshot())
        alert = self._record(card_id, row["origin"], opened) if not opened.ok else None
        return {"card_id": card_id, "outcome": opened.outcome.value, "reason": opened.reason, "alert": alert}

    def demo_unauthorized_read(self, card_id: str, as_site: str) -> dict:
        """Try to open the card as a site that is not a recipient (an unregistered name gets fresh keys of its own)."""
        row = self.store.card_get(card_id)
        if row is None:
            raise KeyError(card_id)
        entry = self.snapshot().publish_entry(card_id) or {}
        if as_site in (entry.get("recipients") or []):
            raise Refused("recipients", f"{as_site} is a recipient of this card: pick a site that is not")
        keys = self._keys_of(as_site) or new_site_keys(as_site)
        r = self.read(card_id, as_site, reader_keys=keys)
        return {"card_id": card_id, "as_site": as_site, "outcome": r.outcome.value, "reason": r.reason, "alert": r.alert}

    def demo_tamper_ledger(self, index: int) -> dict:
        rows = self.store.ledger_rows()
        if not 0 <= index < len(rows):
            raise KeyError(f"ledger entry {index}")
        self.store.ledger_tamper(index)
        return self.check_ledger(record=True)

    def demo_restore(self) -> dict:
        """Undo the demo tampering (a ledger entry's body, a card's envelope and the quarantine its failed check caused),
        so the demo can be run again without wiping the vault. The restore itself goes on the ledger; the alerts raised
        by the demo stay (they are history) until someone acknowledges them."""
        done = self.store.demo_restore()
        if self.index is not None:
            for card_id in done["cards"]:
                row = self.store.card_get(card_id)
                if row is not None and row["status"] == "sealed":
                    self.index.block(card_id, "sealed")       # retrieval is open again
        if done["ledger"] or done["cards"]:
            self._log("demo_restore", LEDGER_WIDE, site=self.site, ledger=done["ledger"], cards=done["cards"])
        return {**done, "chain": self.check_ledger(record=False)}

    # ------------------------------------------------------------ the Noosphere page
    def public_card(self, row: dict) -> dict:
        """What the console may show of a stored card without opening it: no content, no recipients' keys."""
        return {"card_id": row["card_id"], "status": row["status"], "origin": row["origin"], "fingerprint": row["fingerprint"],
                "equipment_class": row.get("equipment_class"), "k": row.get("k"), "valid_until": row.get("valid_until"),
                "recipients": sorted((row["sealed"].get("wrapped_keys") or {}))}

    def summary(self) -> dict:
        rows = self.store.ledger_rows()
        events: dict[str, list[dict]] = {}
        for r in rows:
            events.setdefault(r["body"].get("card_id", ""), []).append(r["body"])
        cards = {c["card_id"]: c for c in self.store.card_list()}
        lifecycle = []
        for cand in self.store.candidate_list():
            card = next((c for c in cards.values() if c.get("candidate_id") == cand["candidate_id"]), None)
            ev = events.get(card["card_id"], []) if card else []
            pub = next((e for e in ev if e["event"] == "publish"), None)
            reads = sum(1 for e in ev if e["event"] == "read")
            revoked = card is not None and card["status"] == "revoked"
            stage = ("revoked" if revoked else "quarantined" if card and card["status"] == "quarantined" else
                     "retrieved" if reads else "sealed" if card else cand["status"])
            lifecycle.append({
                "candidate_id": cand["candidate_id"], "card_id": card["card_id"] if card else None, "stage": stage,
                "candidate_status": cand["status"], "refusal": cand["reason"] if cand["status"] in ("refused", "declined") else "",
                "approved_by_role": pub.get("approved_by_role") if pub else None,
                "equipment_class": (card or {}).get("equipment_class") or cand["body"].get("equipment_class"),
                # the face of this site's own lesson (the candidate, never a house): the console shows what it shares
                "verified_cause": cand["body"].get("verified_cause"),
                "supported_checks": list(cand["body"].get("supported_checks") or []),
                "content_hash": pub.get("content_hash") if pub else None,
                "recipients": pub.get("recipients") if pub else [], "fingerprint": card["fingerprint"] if card else None,
                "k": card.get("k") if card else None, "valid_until": card.get("valid_until") if card else None,
                "retrieved_count": reads, "denied_count": sum(1 for e in ev if e["event"] == "denied"),
                "tamper_count": sum(1 for e in ev if e["event"] == "tamper_detected"),
                "revoked": revoked, "revoked_reason": card.get("revoked_reason") if revoked else None})
        counts = {s: sum(1 for x in lifecycle if x["stage"] == s) for s in
                  ("pending", "approved", "sealed", "retrieved", "revoked", "quarantined", "refused", "declined")}
        peers = []
        for s in self.keys.sites():
            try:
                fp = self.keys.public(s).fingerprint
            except KeyError:
                fp = None
            peers.append({"site": s, "this_site": s == self.site, "fingerprint": fp})
        return {"site": self.site, "k": self.k, "counts": counts, "cards": lifecycle, "peers": peers,
                "alerts_open": len(self.store.alert_list(open_only=True)), "ledger_entries": len(rows)}


__all__ = ["APPROVER_ROLES", "CARD_KEYS", "LedgerSnapshot", "Read", "Refused", "Retrieval", "Vault", "validate_card"]
