"""The platform's list of cases, shared by the operator's view and the customer's: one row per investigation, and who
the case concerns (`audience`), read from the cause family the agent supports (energymind_contracts.HYPOTHESIS_FAMILY)
through the table in configs/platform.yaml. Nothing here decides anything; it only reads and labels."""
from __future__ import annotations

import weakref

from pydantic import BaseModel, Field

import energymind_contracts as c

from ..case.lead import lead_for
from .operator import ALL_STATES, _origin


class RequestReplyIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class RequestOpenIn(BaseModel):
    house: str = Field(min_length=1, max_length=80)
    subject: str = Field(default="", max_length=120)
    text: str = Field(min_length=1, max_length=2000)


def kind_name(k) -> str:
    return str(getattr(k, "value", k))


def audience_of(kinds, acfg: dict) -> str:
    """steg | customer | both, from the supported causes of a case. One family's table entry wins; a kind may override
    its family (an outage concerns both); causes that concern different audiences concern both; nothing supported
    yet falls to the configured default."""
    found = {acfg["by_kind"].get(k) or acfg["by_family"].get(c.HYPOTHESIS_FAMILY.get(k, ""), acfg["undecided"])
             for k in map(kind_name, kinds)}
    if not found:
        return acfg["undecided"]
    return found.pop() if len(found) == 1 else acfg["mixed"]


def model_check(st: dict) -> dict | None:
    """What the investigation found about the detector's own suspect: the check that tests it confirmed it, contradicted
    it, has not run yet, or no check can test that suspect. Read from the case state (case/lead.py); None = no suspect."""
    suspect = st.get("model_suspect")
    if not suspect:
        return None
    lead = lead_for(suspect)
    result = ("no_check" if lead is None else "confirmed" if st.get("model_confirmed")
              else "contradicted" if st.get("model_disagrees") else "not_tested")
    return {"suspect": suspect, "check": lead.check if lead else None, "result": result}


_WORKING = {"evidence_received", "investigating", "retrieving", "proposing", "policy_evaluated"}
_RESULT = {"grid": "real", "asset": "equipment", "measurement": "data", "benign": "normal", "model": "normal"}


def result_of(state: str, supported: list[str]) -> str:
    """What the investigation concluded, said once for every screen: pending while the agent works; the family of the
    causes it supports (real, data, normal, equipment: the client's own PV, battery or inverter); 'check' when nothing is settled or the causes point two ways (an on-site
    check decides, never a guess)."""
    if state in _WORKING:
        return "pending"
    found = {_RESULT.get(c.HYPOTHESIS_FAMILY.get(k.split(":")[0], ""), "") for k in supported} - {""}
    return found.pop() if len(found) == 1 else "check"


# a finished case never changes: its row is built once per (thread, status, updated_at) and kept, per store
_FINISHED = {"closed", "failed", "superseded", "rejected_input", "executed"}
_ROWS: "weakref.WeakKeyDictionary[object, dict]" = weakref.WeakKeyDictionary()


def incident_rows(engine, store, pcfg: dict) -> list[dict]:
    rows = []
    memo = _ROWS.setdefault(store, {})
    for thread, status, stamp in store.investigation_stamps(ALL_STATES):
        key = (thread, status, stamp)
        if key in memo:
            rows.append(memo[key])
            continue
        try:
            res = engine.resource(thread)
        except Exception:  # noqa: BLE001 - a broken row never hides the others
            continue
        st = engine.snapshot(thread) or {}
        inc = (st.get("request") or {}).get("incident", {})
        v = (inc.get("verdicts") or [{}])[0]
        lead = (inc.get("leads") or [{}])[0]           # a physics-led case has no verdict (contract 2.5.0)
        p = res.proposal
        causes = {s: sorted({kind_name(h.kind) for h in p.hypotheses if h.status == s})
                  for s in ("supported", "open", "eliminated")} if p else {}
        rows.append({
            "investigation_id": thread, "incident_id": res.incident_id, "version": res.incident_version,
            "state": res.state, "step": st.get("step"), "node": v.get("node_id") or lead.get("node_id"),
            "nodes": inc.get("node_ids", []), "origin": _origin(inc),       # who opened it: physics | both | model
            "label": v.get("label"), "confidence": v.get("confidence"), "start": v.get("start") or lead.get("start"),
            "proposal_status": p.status if p else None, "escalation": p.escalation_reason if p else None,
            "actions": [a.action for a in p.proposed_actions] if p else [],
            "generator": p.explanation.generator if p else None,
            "pending": len(res.pending_approval_action_hashes), "checks_used": res.checks_used,
            "llm_calls": res.llm_calls_used, "updated_at": res.updated_at.isoformat(),
            "causes": causes, "result": result_of(res.state, causes.get("supported", [])), "audience": audience_of(causes.get("supported", []), pcfg["audience"]),
            "laws": st.get("law_screen") or {}, "footprint": st.get("footprint"), "model_check": model_check(st)})
        if status in _FINISHED:
            memo[key] = rows[-1]
    rows.sort(key=lambda x: x["updated_at"], reverse=True)
    return rows
