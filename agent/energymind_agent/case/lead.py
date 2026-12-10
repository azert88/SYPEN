"""The model's suspect as a lead (design 2026-11-27, 5.3): the agent is told which fault the detector suspects and which
check tests it. The result of that check is recorded; a confirmation lifts a `model_only` case to `model_confirmed`
(the policy does not cap it), a contradiction is a disagreement a person decides. Hypothesis status is never touched
here: only the check's own measured effects (hypotheses.update_hypotheses) move a cause."""
from __future__ import annotations

from .catalog import REASONING, ModelLead


def lead_for(kind: str | None) -> ModelLead | None:
    return REASONING.model_leads.get(kind) if kind else None


def apply_lead_result(state: dict, check_id: str, outcome: str) -> dict | None:
    """After a check ran: if it is the check that tests the model's suspect, record what it said. Returns the audit
    entry (without incident id) or None."""
    suspect = state.get("model_suspect")
    lead = lead_for(suspect)
    if lead is None or lead.check != check_id or outcome not in (lead.confirms, lead.contradicts):
        return None
    if outcome == lead.confirms:
        state["model_confirmed"] = True
        if state.get("lead_basis") == "model_only":
            state["lead_basis"] = "model_confirmed"
        result = "confirmed"
    else:
        state["model_disagrees"] = True
        result = "contradicted"
    return {"type": "model_lead_tested", "suspect": suspect, "check": check_id, "outcome": outcome, "result": result}


__all__ = ["apply_lead_result", "lead_for"]
