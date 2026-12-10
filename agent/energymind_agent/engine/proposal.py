"""Graph steps that turn evidence into a proposal and ask the policy about each action."""
from __future__ import annotations

import json

import copy
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import energymind_contracts as c

from ..infra.audit import AuditUnavailable
from ..case.catalog import CHECKS, LAWS
from ..infra.checkpointing import make_checkpointer
from ..infra.clock import Clock
from ..infra.gateway import Budget, CallContext, Ports, ToolGateway
from ..case.hypotheses import (apply_physics_evidence, apply_symptoms, count_independent_sources, ensure_rival_families,
                          equipment_causes, from_strings, open_families, update_hypotheses)
from ..case.attribution import pick_attribution
from ..case.inquiry import Inquiry, primary_of, verdict_hash, window_ref
from ..case.context_intake import from_grid_context, from_verdict, parse_node_context
from energymind_contracts.law_catalog import law_requirements
from ..coordination.signature import build_signature
from ..llm.client import LLMUnavailable
from ..llm.explainer import draft_explanation
from ..llm.packet import build_packet
from ..llm.planner import choose_check
from ..case.planner import could_rule_out, candidate_checks, plan_next
from ..coordination.policy import validate_approval
from ..case.catalog import REASONING
from ..infra.events import envelope
from ..case.field_actions import narrow as narrow_actions
from ..case.proposal_builder import NoSafeAction, build_proposal, fallback_proposal
from ..infra.runtime_config import RuntimeConfig, default_config
from ..coordination.scope import HmacScope
from ..infra.store import Store


from .common import (ACTIVE, ALL_CRASH_POINTS, GRAPH_NODES, NODES, STEP_STATUS, _EXEC_LOCKS, _EXEC_LOCKS_GUARD, EngineError,
                     GraphState, LostRace, SimulatedCrash, _lock_for, lease_name)


class ProposalSteps:
    # ---- the agent's draft: claim-checked, then its recommendation applied only towards caution ----
    def _agent_explanation(self, state: dict, inq, draft: dict) -> tuple[c.Explanation | None, list[str]]:
        from ..case.claim_checker import check_draft, extract_numbers
        from ..harness.case_file import CaseFile
        from ..llm.explainer import must_mention
        from ..llm.packet import build_packet
        packet = build_packet(inq)
        case = CaseFile.model_validate(state["case_file"]) if state.get("case_file") else None
        seen: list[float] = []
        evidence = set(inq.evidence_ids)
        if case is not None:
            seen += extract_numbers(json.dumps(case.brief, default=str))
            for t in case.turns:
                seen += extract_numbers(t.result_summary or "")
                if t.evidence_id:
                    evidence.add(t.evidence_id)
        text = (draft['summary'].strip() + "\n\n" + draft['explanation'].strip())[:2000]
        law_refs = {law.split("_", 1)[0] for law in LAWS}            # "L6" for L6_branch_kvl
        failures = check_draft(text, [], allowed_numbers=[*packet.numbers, *seen], evidence_ids=evidence,
                               evidence_values=packet.evidence_values, aliases=set(packet.aliases) | law_refs,
                               case_ids=packet.case_ids, must_mention=must_mention(inq), rel_tol=self.cfg.claims.rel_tol)
        if failures:
            return None, failures
        model = self.agent.spec.model if self.agent else None
        return c.Explanation(text=text, language=self.language, claims=[], generator="llm", claim_check="passed",
                             llm_model=model, prompt_version=self.agent.spec.prompt_file if self.agent else None), []

    def _apply_agent_recommendation(self, state: dict, req: c.InvestigationRequest, proposal: c.Proposal,
                                    draft: dict) -> c.Proposal:
        """The agent's action is kept when the evidence allows it; when it is MORE cautious than the evidence-based set
        (no data repair), the repairs are dropped; anything the evidence does not allow is refused and said so."""
        want = draft.get("proposed_action")
        names = [a.action for a in proposal.proposed_actions]
        out, outcome, why = proposal, "accepted", "the evidence allows it"
        if want not in names:
            repairs = [a for a in proposal.proposed_actions if a.action in c.DATA_REPAIR_ACTIONS]
            if want not in c.DATA_REPAIR_ACTIONS and repairs:
                kept = [a for a in proposal.proposed_actions if a.action not in c.DATA_REPAIR_ACTIONS]
                candidate = narrow_actions(proposal, kept)
                if kept and not c.proposal_violations(candidate, req):
                    out, outcome, why = candidate, "narrowed", "the agent is more cautious: data repairs dropped"
                else:
                    outcome, why = "refused", "dropping the repairs would leave no valid action"
            else:
                outcome, why = "refused", f"the evidence allows only {', '.join(names) or 'no action'}"
        state["agent_recommendation"] = {"proposed": want, "outcome": outcome, "reason": why,
                                         "recommended_check": draft.get("recommended_check"),
                                         "escalation_reason": draft.get("escalation_reason")}
        self._trace({"type": "agent_recommendation", "incident_id": req.incident.incident_id, "proposed": want,
                     "outcome": outcome, "reason": why})
        return out

    def _n_propose(self, state: dict) -> None:
        req = self._req(state)
        inc = req.incident
        inq = self._inquiry(state)
        if inq.stop_reason is None and (state["failed_checks"] or state["degraded"]):
            inq.stop_reason = "tool_failure"
        pid, trace = f"P-{inc.incident_id}-{inc.incident_version}-a", f"T-{inc.incident_id}-{inc.incident_version}"
        draft = state.get("agent_draft") or state.get("agent_draft_rejected")
        if draft is None:
            # the agent could not conclude: the always-safe minimum (flag + inspection), and the reason is visible
            reason = state.get("agent_unavailable") or "the agent did not submit a proposal"
            try:
                proposal = fallback_proposal(req, "tool_failure", self.policy, self.clock.now(), trace_id=trace,
                                             proposal_id=pid, language=self.language, config=self.cfg,
                                             lead_basis=state.get("lead_basis", "scored"),
                                             hyps=self._hyps(state) or None, evidence_ids=list(state["evidence_ids"]),
                                             done=inq)
            except NoSafeAction as exc:
                state.update(final="rejected_input", step="done", error=str(exc))
                return
            state["error"] = state.get("error") or f"agent unavailable: {reason}"[:300]
        else:
            try:
                proposal = build_proposal(inq, self.policy, self.clock.now(), trace_id=trace, proposal_id=pid,
                                          language=self.language, config=self.cfg)
            except NoSafeAction as exc:
                state.update(final="rejected_input", step="done", error=str(exc))
                return
            if proposal.status != "fallback":
                wording, failures = self._agent_explanation(state, inq, draft) if state.get("agent_draft") else (None, [])
                if state.get("agent_draft"):
                    state.setdefault("claim_checks", []).append({"passed": not failures, "failures": failures[:8]})
                if failures:
                    self._trace({"type": "claim_check", "incident_id": inc.incident_id, "passed": False,
                                 "failures": failures[:8], "repair": not state.get("agent_repair_used")})
                if failures and not state.get("agent_repair_used") and self.agent is not None:
                    from ..harness.case_file import CaseFile
                    case = CaseFile.model_validate(state["case_file"])
                    case.nudge = ("The claim checker rejected your proposal: " + "; ".join(failures[:8]) +
                                  ". Call submit_proposal again: cite only numbers and evidence ids from the tool "
                                  "results and name every cause still open and every violated law.")
                    state["case_file"] = case.model_dump(mode="json")
                    state["agent_repair_used"] = True
                    state["agent_draft_rejected"] = state.pop("agent_draft")
                    state["step"] = "investigate"
                    return
                if wording is not None:
                    proposal = build_proposal(inq, self.policy, self.clock.now(), trace_id=trace, proposal_id=pid,
                                              language=self.language, explanation=wording, config=self.cfg)
                proposal = self._apply_agent_recommendation(state, req, proposal, draft)
        resource = c.InvestigationResource(
            investigation_id=state["thread"], incident_id=inc.incident_id, incident_version=inc.incident_version,
            state="proposing", checks_used=state["checks_used"], llm_calls_used=state["llm_calls"], proposal=proposal,
            trace_id=trace, updated_at=self.clock.now())
        event = envelope("investigation.updated.v1", resource, entity_id=state["thread"],
                         entity_version=inc.incident_version, correlation_id=inc.incident_id,
                         event_time=self.clock.now(), now=self.clock.now(), asset_id=inc.feeder_id)
        if not self.store.insert_proposal(inc.incident_id, inc.incident_version, pid, proposal.model_dump_json(),
                                          event=event):
            proposal = c.Proposal.model_validate_json(self.store.get_proposal(inc.incident_id, inc.incident_version))
        state["proposal"] = proposal.model_dump(mode="json")
        self._trace({"type": "proposal", "incident_id": inc.incident_id, "incident_version": inc.incident_version,
                     "proposal_id": proposal.proposal_id, "status": proposal.status,
                     "escalation_reason": proposal.escalation_reason, "checks_used": state["checks_used"],
                     "actions": [a.action for a in proposal.proposed_actions]})
        self._trace_values(proposal)
        state["step"] = "policy"

    def _trace_values(self, proposal: c.Proposal) -> None:
        """The value of each ranked action (and of the case) goes to the audit: the scorecard's value_delivered is computed
        from these entries and the decisions, never from anything else. Numbers and ids only, no series."""
        from ..case.field_actions import ACTIONS
        entries = [(r.action, r.action_hash, r.rank, r.authority, r.value) for r in proposal.ranked_actions]
        if proposal.case_value is not None:
            entries.append(("case", None, None, None, proposal.case_value))
        for action, h, rank, authority, v in entries:
            self._trace({"type": "value_computed", "incident_id": proposal.incident_id,
                         "incident_version": proposal.incident_version, "action": action, "action_hash": h, "rank": rank,
                         "authority": authority, "value_model": v.value_model, "value_key": ACTIONS.value_key(v.value_model),
                         "computable": v.computable,
                         "unit": v.unit, "amount": v.amount, "tnd_equivalent": v.tnd_equivalent,
                         "assumptions": list(v.assumptions), "evidence_ids": list(v.evidence_ids),
                         "claim_check": v.claim_check, "reason": None if v.computable else v.reason})
            if v.claim_check == "failed":
                self._trace({"type": "value_claim_check", "incident_id": proposal.incident_id, "action": action,
                             "passed": False, "failures": [v.reason]})

    # ---- policy ----
    def _policy_request(self, state: dict, req: c.InvestigationRequest, proposal: c.Proposal, action: c.ProposedAction,
                        n: int) -> c.PolicyRequest:
        inc = req.incident
        head = primary_of(inc)
        other = next((x for x in inc.verdicts if x.node_id == action.scope.node_id), None)
        if other is None:                      # the action is on the primary (a physics-only case has no verdict)
            v, confidence, novel_regime = head, head.confidence, head.verdict.novel_regime if head.verdict else None
        else:
            v, confidence, novel_regime = other, other.confidence, other.novel_regime
        primary = v.node_id == head.node_id
        age = max(0, int((self.clock.now() - v.end).total_seconds()))
        return c.PolicyRequest(
            request_id=f"PR-{inc.incident_id}-{inc.incident_version}-{n}", incident_id=inc.incident_id,
            incident_version=inc.incident_version, evidence_version=inc.evidence_version,
            proposal_id=proposal.proposal_id, action=action.action, action_hash=action.action_hash,
            node_id=action.scope.node_id, channels=action.scope.channels, verdict_label=v.label,
            # the 0.0 is a policy floor for an unscored (physics-only) case, never displayed
            confidence=confidence if confidence is not None else 0.0,
            independent_evidence_sources=state["sources"] if primary else 0,
            novel_regime=novel_regime, repeat_count=state["repeat_count"] if primary else 0,
            evidence_age_s=age, consequence_grade=state.get("consequence_grade"), expires_at=action.expires_at,
            lead_basis="physics_unscored" if not head.scored else state.get("lead_basis", "scored"))

    def _decide(self, state: dict, preq: c.PolicyRequest, expected_version: str) -> c.PolicyDecision:
        try:
            dec = c.PolicyDecision.model_validate(self.ports.policy.evaluate(preq))
            if dec.policy_version != expected_version or dec.action_hash != preq.action_hash:
                raise ValueError(f"policy answered for {dec.policy_version}, expected {expected_version}")
            return dec
        except Exception as exc:  # noqa: BLE001 - authority fails closed whatever went wrong
            state["error"] = f"policy unavailable or inconsistent ({type(exc).__name__}); actions denied"
            return c.PolicyDecision(request_id=preq.request_id, action_hash=preq.action_hash, outcome="deny",
                                    authority="none", reason=f"policy unavailable: {type(exc).__name__}",
                                    policy_version=expected_version, expires_at=self.clock.now())

    def _n_policy(self, state: dict) -> None:
        req = self._req(state)
        proposal = c.Proposal.model_validate(state["proposal"])
        for n, a in enumerate(proposal.proposed_actions, 1):
            if a.action_hash in state["decisions"]:
                continue
            dec = self._decide(state, self._policy_request(state, req, proposal, a, n), req.constraints.policy_version)
            state["decisions"][a.action_hash] = dec.model_dump(mode="json")
            if dec.outcome == "deny":
                state["resolved"][a.action_hash] = "denied"
            self._trace({"type": "policy_decision", "incident_id": req.incident.incident_id, "action": a.action,
                         "action_hash": a.action_hash, "outcome": dec.outcome, "reason": dec.reason})
            self.store.outbox_add(envelope(
                "decision.recorded.v1", dec, entity_id=f"{req.incident.incident_id}:{a.action_hash[7:19]}",
                entity_version=req.incident.incident_version, correlation_id=req.incident.incident_id,
                event_time=self.clock.now(), now=self.clock.now(), asset_id=a.scope.node_id))
        denied = [d for d in state["decisions"].values() if d["outcome"] == "deny"]
        if proposal.proposed_actions and len(denied) == len(proposal.proposed_actions) and not state["error"]:
            # nothing can run and nobody would be asked: say so instead of closing silently
            state["error"] = f"policy denied every proposed action ({denied[0]['reason']})"
        state["step"] = "dispatch"

    # ---- dispatch ----
