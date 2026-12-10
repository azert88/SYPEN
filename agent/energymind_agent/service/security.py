"""The security API of the Noosphere: approval-gated cards, alerts for the technical manager, the ledger, demo controls.

Roles (API keys, see app.py): `client` and `operator` (the STEG operator) approve a card; `tech_manager` and `ops`
(admin) read alerts, the ledger and the integrity of every card; only `ops` runs the demo controls, which tamper for
real and then verify through the same code a reader uses, so every alert is produced by cardvault, never faked here.

    GET  /v1/security/alerts                         tech_manager, ops
    POST /v1/security/alerts/{id}/ack                tech_manager, ops
    GET  /v1/security/ledger                         tech_manager, ops   (paged)
    GET  /v1/security/ledger/verify                  tech_manager, ops   (re-walks the chain)
    GET  /v1/security/cards                          tech_manager, ops   (integrity per stored card)
    POST /v1/security/scan                           tech_manager, ops   (the same, recording what it finds)
    GET  /v1/security/stream                         tech_manager, ops   (SSE: open alerts, then new ones live)
    GET  /v1/security/noosphere/summary              operator, client, tech_manager, ops
    GET  /v1/security/candidates                     operator, client, tech_manager, ops
    POST /v1/security/candidates/{id}/approve        client, operator    (the lesson is right; nothing is shared yet)
    POST /v1/security/candidates/{id}/publish        client, operator    (approved only: k-anonymity, then sealed and shared)
    POST /v1/security/candidates/{id}/decline        client, operator
    POST /v1/security/cards/{card_id}/revoke         client, operator, tech_manager, ops (reason required)
    POST /v1/security/demo/tamper-card               ops
    POST /v1/security/demo/unauthorized-read         ops
    POST /v1/security/demo/tamper-ledger             ops
    POST /v1/security/demo/restore-ledger            ops   (undoes every open demo edit: ledger entries AND cards)
    POST /v1/security/demo/restore-card              ops   (the same call: the demo is reset as a whole)

New alerts are also written to the audit log as `security_alert` entries, so /v1/platform/stream carries them live.
"""
from __future__ import annotations

import json
import logging
import queue
import time

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

log = logging.getLogger("energymind.security")

MANAGE = ("tech_manager", "ops")
SEE = ("operator", "client", "tech_manager", "ops")
APPROVE = ("client", "operator")
REVOKE = ("client", "operator", "tech_manager", "ops")
DEMO = ("ops",)
CODES = {"role": 403, "state": 409, "kanon": 422, "identity": 422, "recipients": 422, "reason": 422}


class ApproveIn(BaseModel):
    recipients: list[str] | None = None


class ReasonIn(BaseModel):
    reason: str = Field(default="", max_length=300)


class TamperCardIn(BaseModel):
    card_id: str


class UnauthorizedReadIn(BaseModel):
    card_id: str
    as_site: str = Field(min_length=1, max_length=64)


class TamperLedgerIn(BaseModel):
    index: int = Field(ge=0)


def store_catalogue(store):
    """Reference signatures of the houses this site has seen (their detector verdicts), one entry per house: the
    population k-anonymity is counted over."""
    def entries():
        import energymind_contracts as c
        from ..case.inquiry import primary_of
        from ..coordination.signature import build_signature
        from datetime import datetime
        for body in store.incidents_all():
            try:
                # the store keeps the coordinator's own incident dict (version, extra_evidence, ...), not the contract's
                # snapshot: rebuild it the way the coordinator does (coordinator.py, where it commits the incident)
                verdicts = [c.VerdictV1.model_validate(x) for x in body["verdicts"]]
                leads = [c.LeadRef.model_validate(x) for x in body.get("leads") or []]
                nodes = sorted({*(v.node_id for v in verdicts), *(x.node_id for x in leads)})
                # every house with a detector verdict in the incident is a house this site has seen (one entry each, not
                # only the incident's first): a snapshot with that verdict first makes it the primary
                for i in range(len(verdicts)):
                    snap = c.IncidentSnapshot(
                        incident_id=body["incident_id"], incident_version=body["version"],
                        evidence_version=c.sha256_of(sorted(body["extra_evidence"])), node_ids=nodes,
                        feeder_id=body["feeder_id"], opened_at=datetime.fromisoformat(body["opened_at"]),
                        verdicts=[verdicts[i], *verdicts[:i], *verdicts[i + 1:]], leads=leads)
                    p = primary_of(snap)
                    yield p.node_id, build_signature(p, [])
            except Exception:  # noqa: BLE001 - an incident that cannot be read is not a reference
                continue
    return entries


def alert_audit(audit):
    """Each new or repeated alert goes to the audit log, from where the live stream carries it to the console."""
    def push(alert: dict) -> None:
        audit.append({"type": "security_alert", "alert_id": alert["id"], "alert_kind": alert["kind"],
                      "severity": alert["severity"], "card_id": alert["card_id"], "reader_site": alert["reader_site"],
                      "outcome": alert["outcome"], "count": alert["count"]})
    return push


def head_anchor(path):
    """The ledger's newest (index, hash), kept in a file outside the database: a row deleted from the end of the
    ledger no longer matches it (review finding 6a). A fresh vault database needs this file deleted too."""
    import json

    def anchor(head: dict) -> None:
        path.write_text(json.dumps(head), encoding="utf-8")

    def last() -> dict | None:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return anchor, last


def build_vault(settings, *, audit, store, clock):
    """The vault from the settings, or None when no Postgres DSN is set (card sharing is then simply off and the
    security routes say so). A DSN that cannot be reached, or missing site keys, stops the service at start."""
    dsn = settings.noosphere_dsn
    if not dsn:
        return None
    from pathlib import Path

    from energymind_knowledge.cardvault import KeyStore
    from energymind_knowledge.sealed_index import SealedIndex
    from energymind_knowledge.vault import Vault
    from energymind_knowledge.vaultstore import PostgresVaultStore

    from ..infra.paths import REPO_ROOT
    keys = KeyStore(settings.keys_dir or Path(REPO_ROOT) / "agent" / "keys")
    if not keys.has_private(settings.site_id):
        raise RuntimeError(f"no keys for site {settings.site_id!r} in {keys.dir}: run `python scripts/keys.py`")
    index = SealedIndex(url=settings.qdrant_url) if settings.qdrant_url else None
    return Vault(PostgresVaultStore(dsn), keys, site=settings.site_id, k=settings.noosphere_k,
                 now=clock.now, index=index, catalogue=store_catalogue(store), on_alert=alert_audit(audit))


def router(vault, audit, require, settings, *, bus=None, role_of=None) -> APIRouter:
    r = APIRouter()
    stream_keepalive_s = settings.noosphere_keepalive_s

    def V():
        if vault is None:
            raise HTTPException(503, "the Noosphere vault is not configured (set EM_NOOSPHERE_DSN to the PostgreSQL DSN "
                                     "and run scripts/keys.py)")
        return vault

    def handled(fn):
        from energymind_knowledge.cases_index import CasesUnavailable
        from energymind_knowledge.vault import Refused
        from energymind_knowledge.vaultstore import VaultUnavailable
        try:
            return fn()
        except Refused as exc:
            raise HTTPException(CODES.get(exc.code, 422), str(exc)) from None
        except KeyError as exc:
            raise HTTPException(404, f"unknown {exc.args[0]}") from None
        except (CasesUnavailable, VaultUnavailable) as exc:
            raise HTTPException(503, str(exc)[:300]) from None

    # ---------------- alerts and the ledger: the technical manager's view ----------------
    @r.get("/v1/security/alerts", dependencies=[Depends(require(*MANAGE))])
    def alerts(open: bool = False):
        rows = handled(lambda: V().alerts(open_only=open))
        return {"alerts": rows, "open": sum(1 for a in rows if a.get("acked_at") is None)}

    @r.post("/v1/security/alerts/{alert_id}/ack")
    def ack(alert_id: int, role: str = Depends(require(*MANAGE))):
        out = handled(lambda: V().ack(alert_id, role))
        audit.append({"type": "security_alert_acked", "alert_id": alert_id, "role": role})
        return out

    @r.get("/v1/security/ledger", dependencies=[Depends(require(*MANAGE))])
    def ledger(after: int = 0, limit: int | None = None):
        return handled(lambda: V().ledger_page(after, limit or settings.noosphere_ledger_page))

    @r.get("/v1/security/ledger/verify", dependencies=[Depends(require(*MANAGE))])
    def ledger_verify():
        return handled(lambda: V().check_ledger(record=False))

    @r.get("/v1/security/cards", dependencies=[Depends(require(*MANAGE))])
    def cards():
        return {"cards": handled(lambda: V().scan(record=False))}

    @r.post("/v1/security/scan")
    def scan(role: str = Depends(require(*MANAGE))):
        """Verify every stored card and the ledger now; a failure is recorded as an alert like a failed read."""
        out = {"cards": handled(lambda: V().scan(record=True)), "ledger": handled(lambda: V().check_ledger(record=True))}
        audit.append({"type": "security_scan", "role": role, "failed": sum(1 for x in out["cards"]
                                                                          if x["integrity"] not in ("verified", "revoked"))})
        return out

    @r.get("/v1/security/stream")
    def stream(request: Request, key: str | None = None, max_events: int | None = None):
        """Server-sent events for the technical manager's console: the alerts still open, then each new one as it is
        raised. EventSource cannot send headers, so the key may come in the query
        (the access log blanks it: service/logredact.py)."""
        if role_of is None or bus is None:
            raise HTTPException(503, "live stream not available")
        role = role_of(key or request.headers.get("x-api-key"))
        if role not in MANAGE:
            raise HTTPException(403, f"role '{role}' may not read security alerts")
        v = V()
        q = bus.subscribe()

        def msg(alert: dict) -> str:
            return f"event: alert\ndata: {json.dumps(alert, default=str, ensure_ascii=False)}\n\n"

        def gen():
            sent = 0
            try:
                for a in v.alerts(open_only=True):
                    yield msg(a)
                    sent += 1
                    if max_events and sent >= max_events:
                        return
                quiet = time.monotonic()
                while True:
                    try:
                        _, entry = q.get(timeout=min(stream_keepalive_s, 1.0))
                    except queue.Empty:
                        if time.monotonic() - quiet >= stream_keepalive_s:
                            yield ": keep-alive\n\n"
                            quiet = time.monotonic()
                        continue
                    if entry.get("type") != "security_alert":
                        continue
                    a = v.store.alert_get(entry["alert_id"])
                    if a is not None:
                        yield msg(a)
                        sent, quiet = sent + 1, time.monotonic()
                        if max_events and sent >= max_events:
                            return
            finally:
                bus.unsubscribe(q)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ---------------- the Noosphere page: lifecycle of every card ----------------
    @r.get("/v1/security/noosphere/summary", dependencies=[Depends(require(*SEE))])
    def summary():
        out = handled(lambda: V().summary())
        page = 500                                     # ledger_page's own cap
        newest = V().ledger_page(max(0, V().ledger_page(0, 1)["total"] - page), page)["entries"]   # the last rows, not the first
        out["recent_reads"] = [e for e in reversed(newest) if e["event"] == "read"][:20]
        return out

    @r.get("/v1/security/candidates", dependencies=[Depends(require(*SEE))])
    def candidates(status: str | None = None):
        rows = handled(lambda: V().store.candidate_list(status))
        return {"candidates": [{"candidate_id": x["candidate_id"], "status": x["status"], "reason": x["reason"],
                                "equipment_class": x["body"].get("equipment_class"),
                                "verified_cause": x["body"].get("verified_cause"), "origin": x["body"].get("origin"),
                                "scope": x["body"].get("proposed_scope")} for x in rows]}

    # ---------------- approval: the only way an anomaly becomes a shared card ----------------
    @r.post("/v1/security/candidates/{candidate_id}/approve")
    def approve(candidate_id: str, role: str = Depends(require(*APPROVE))):
        out = handled(lambda: V().approve(candidate_id, role))
        audit.append({"type": "card_approved", "candidate_id": candidate_id, "role": role})
        return out

    @r.post("/v1/security/candidates/{candidate_id}/publish")
    def publish(candidate_id: str, body: ApproveIn | None = None, role: str = Depends(require(*APPROVE))):
        v = V()
        try:
            out = handled(lambda: v.publish(candidate_id, role, recipients=(body.recipients if body else None)))
        except HTTPException as exc:
            if exc.status_code in (422, 409):
                audit.append({"type": "card_refused", "candidate_id": candidate_id, "role": role,
                              "reason": str(exc.detail)[:200]})
            raise
        audit.append({"type": "card_published", "candidate_id": candidate_id, "card_id": out["card_id"], "role": role})
        return out

    @r.post("/v1/security/candidates/{candidate_id}/decline")
    def decline(candidate_id: str, body: ReasonIn, role: str = Depends(require(*APPROVE))):
        out = handled(lambda: V().decline(candidate_id, role, body.reason))
        audit.append({"type": "card_declined", "candidate_id": candidate_id, "role": role, "reason": body.reason[:200]})
        return out

    @r.post("/v1/security/cards/{card_id}/revoke")
    def revoke(card_id: str, body: ReasonIn, role: str = Depends(require(*REVOKE))):
        """Retrieval is blocked first (the index), then the card is marked revoked and the ledger says who and why."""
        out = handled(lambda: V().revoke(card_id, role, body.reason))
        audit.append({"type": "card_revoked", "case_id": card_id, "reason": body.reason.strip()[:200], "reviewer": role})
        return out

    # ---------------- demo controls (admin only, audited): tamper for real, detect for real ----------------
    @r.post("/v1/security/demo/tamper-card")
    def demo_tamper_card(body: TamperCardIn, role: str = Depends(require(*DEMO))):
        audit.append({"type": "security_demo", "action": "tamper-card", "card_id": body.card_id, "role": role})
        return handled(lambda: V().demo_tamper_card(body.card_id))

    @r.post("/v1/security/demo/unauthorized-read")
    def demo_unauthorized_read(body: UnauthorizedReadIn, role: str = Depends(require(*DEMO))):
        audit.append({"type": "security_demo", "action": "unauthorized-read", "card_id": body.card_id,
                      "as_site": body.as_site, "role": role})
        return handled(lambda: V().demo_unauthorized_read(body.card_id, body.as_site))

    @r.post("/v1/security/demo/tamper-ledger")
    def demo_tamper_ledger(body: TamperLedgerIn, role: str = Depends(require(*DEMO))):
        audit.append({"type": "security_demo", "action": "tamper-ledger", "index": body.index, "role": role})
        return handled(lambda: V().demo_tamper_ledger(body.index))

    @r.post("/v1/security/demo/restore-ledger")
    @r.post("/v1/security/demo/restore-card")
    def demo_restore(role: str = Depends(require(*DEMO))):
        """Reset the demo without wiping the vault: what the demo controls changed (recorded when they ran) is put back, so
        the ledger chain verifies again and a card the demo tampered is readable again. A real tamper is not restorable."""
        audit.append({"type": "security_demo", "action": "restore", "role": role})
        return handled(lambda: V().demo_restore())

    return r


__all__ = ["alert_audit", "build_vault", "router", "store_catalogue"]
