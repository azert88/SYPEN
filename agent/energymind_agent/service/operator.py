"""Operator interface (report 8.4, Phase 1 Streamlit prototype -> web page): the incident queue, unresolved first, and for
each incident the verdict, the causes, the physical laws, the checks, the explanation, and the four controls (approve,
reject, override with a reason, ask for more evidence).

Reads need the `operator` role key. A DECISION is never taken here: it is forwarded to the approval service under the
operator's own key, so the approval service authenticates the person and records the decision (authority stays there).
"""
from __future__ import annotations

from pathlib import Path

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import energymind_contracts as c

from ..coordination.coordinator import LocalIncidentCoordinator

STATIC = Path(__file__).resolve().parent / "static"
_ORDER = {"awaiting_approval": 0, "unresolved": 1, "fallback": 1}
_ALL = ["evidence_received", "investigating", "retrieving", "proposing", "policy_evaluated", "awaiting_approval",
        "closed", "failed", "superseded", "rejected_input", "executed"]


def _origin(inc: dict) -> str:
    """Who opened the case, as the contract's Incident.origin says it (a computed property, not a stored field)."""
    if not any(x.get("origin") == "physics" for x in inc.get("leads") or []):
        return "model"
    return "both" if inc.get("verdicts") else "physics"


class OperatorDecision(BaseModel):
    investigation_id: str
    action_hash: str
    decision: str                                   # approved | rejected | overridden | more_evidence
    reason: str = ""
    override_action: dict | None = None


def investigation_detail(engine, investigation_id: str) -> dict:
    """Everything a person needs to decide on one investigation (shared with the platform)."""
    res = engine.resource(investigation_id)
    st = engine.snapshot(investigation_id) or {}
    inc = (st.get("request") or {}).get("incident", {})
    resource = res.model_dump(mode="json")
    if not inc.get("verdicts") and resource.get("proposal"):
        # nothing scored this case: the proposal's 0.0 is the policy's floor, not a confidence anyone may show
        resource["proposal"]["confidence"] = None
    return {
        "resource": resource, "origin": _origin(inc),           # who opened the case: physics | both | model
        # a physics-led case has no verdict (contract 2.5.0): the first lead stands for the subject
        "verdict": (inc.get("verdicts") or inc.get("leads") or [{}])[0],
        "verdicts": inc.get("verdicts", []), "leads": inc.get("leads", []),
        "law_report": st.get("law_report"), "law_screen": st.get("law_screen"),
        "laws_not_checkable": {k: v["missing"] for k, v in (st.get("inventory") or {}).get("laws", {}).items()
                               if v.get("missing")},
        "context_source": st.get("context_source"), "context_gaps": st.get("context_gaps", []),
        "input_gaps": st.get("input_gaps", []), "checks_run": st.get("checks_run", []),
        "data_gaps": st.get("data_gaps", []), "footprint": st.get("footprint"),
        "decisions": st.get("decisions", {}), "executed": list((st.get("executed") or {}).keys()),
        "attribution": engine.attribution_of(investigation_id),     # model behaviour, never a cause
    }


def build_router(engine, store, settings, require, cfg) -> APIRouter:
    r = APIRouter()
    who = [Depends(require("operator"))]

    @r.get("/operator", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "operator.html")

    @r.get("/operator/{name}", include_in_schema=False)
    def asset(name: str):
        f = STATIC / name
        if f.parent != STATIC or not f.is_file() or f.suffix not in (".js", ".css"):
            raise HTTPException(404)
        return FileResponse(f)

    @r.get("/v1/operator/queue", dependencies=who)
    def queue(limit: int | None = None):
        rows = []
        for thread, status, deadline in store.list_investigations(_ALL):
            try:
                res = engine.resource(thread)
            except Exception:  # noqa: BLE001 - a broken row never hides the others
                continue
            st = engine.snapshot(thread) or {}
            inc = (st.get("request") or {}).get("incident", {})
            v = (inc.get("verdicts") or [{}])[0]          # a physics-led case has no verdict (contract 2.5.0)
            lead = (inc.get("leads") or [{}])[0]
            p = res.proposal
            rows.append({
                "investigation_id": thread, "incident_id": res.incident_id, "version": res.incident_version,
                "state": res.state, "node": v.get("node_id") or lead.get("node_id"), "label": v.get("label"),
                "confidence": v.get("confidence"),
                "proposal_status": p.status if p else None, "escalation": p.escalation_reason if p else None,
                "pending": len(res.pending_approval_action_hashes), "updated_at": res.updated_at.isoformat(),
                "laws": (st.get("law_screen") or {}), "priority": LocalIncidentCoordinator.priority(inc),
                "origin": _origin(inc)})     # who opened the case: physics | both | model
        # waiting for a person first, then unresolved, then the rest; inside each group a case opened by a broken
        # physical law (nothing scored it) first, then physics + model, then model only; newest first after that
        rows.sort(key=lambda x: x["updated_at"], reverse=True)
        rows.sort(key=lambda x: x["priority"])
        rows.sort(key=lambda x: _ORDER.get(x["state"], _ORDER.get(x["proposal_status"] or "", 2)))
        return rows[:min(limit or cfg.api.operator_queue, cfg.api.operator_queue)]

    @r.get("/v1/operator/investigations/{investigation_id}", dependencies=who)
    def detail(investigation_id: str):
        return investigation_detail(engine, investigation_id)

    @r.post("/v1/operator/decisions")
    def decide(d: OperatorDecision, x_api_key: str | None = Header(default=None),
               _: str = Depends(require("operator"))):
        if d.decision not in ("approved", "rejected", "overridden", "more_evidence"):
            raise HTTPException(400, "decision must be approved, rejected, overridden or more_evidence")
        if d.decision in ("rejected", "overridden") and not d.reason.strip():
            raise HTTPException(400, "a rejection or an override needs a reason")
        if not settings.approvals_url:
            raise HTTPException(503, "no approval service configured (EM_APPROVALS_URL)")
        res = engine.resource(d.investigation_id)
        if d.action_hash not in res.pending_approval_action_hashes:
            raise HTTPException(409, "this action is not waiting for a decision (decided, expired or superseded)")
        override = c.ProposedAction.model_validate(d.override_action).model_dump(mode="json") \
            if d.override_action else None
        body = {"investigation_id": d.investigation_id, "incident_id": res.incident_id,
                "incident_version": res.incident_version, "action_hash": d.action_hash, "decision": d.decision,
                "reason": d.reason, "override_action": override}
        r2 = httpx.post(f"{settings.approvals_url}/v1/approvals", json=body, headers={"X-API-Key": x_api_key or ""},
                        timeout=settings.http_timeout_s)
        if r2.status_code >= 400:
            raise HTTPException(r2.status_code, r2.text[:300])
        return {"status": r2.status_code, "approval": r2.json() if r2.content else {}}

    return r


__all__ = ["ALL_STATES", "build_router", "investigation_detail"]
ALL_STATES = _ALL
