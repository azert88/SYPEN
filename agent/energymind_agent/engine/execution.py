"""Dispatch, the human pause, resume, execution and the maintenance sweeps."""
from __future__ import annotations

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
from ..case.inquiry import Inquiry, verdict_hash, window_ref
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
from ..case.proposal_builder import NoSafeAction, build_proposal, fallback_proposal
from ..infra.runtime_config import RuntimeConfig, default_config
from ..coordination.scope import HmacScope
from ..infra.store import Store


from .common import (ACTIVE, ALL_CRASH_POINTS, GRAPH_NODES, NODES, STEP_STATUS, _EXEC_LOCKS, _EXEC_LOCKS_GUARD, EngineError,
                     GraphState, LostRace, SimulatedCrash, _lock_for, lease_name)


class ExecutionSteps:
    def _pending(self, state: dict) -> list[str]:
        """Actions that still wait: a human's decision, or an execution deferred by an audit outage."""
        if not state["proposal"]:
            return []
        out = []
        for a in state["proposal"]["proposed_actions"]:
            h = a["action_hash"]
            d = state["decisions"].get(h)
            if d is None or h in state["resolved"] or h in state["executed"]:
                continue
            if d["outcome"] in ("review", "allow"):
                out.append(h)
        return out

    def _finish_or_pause(self, state: dict) -> None:
        if self._pending(state):
            state["step"] = "await"
        else:
            state["step"] = "done"
            state["final"] = "unresolved" if state["error"] else "closed"

    def _n_dispatch(self, state: dict) -> None:
        req = self._req(state)
        proposal = c.Proposal.model_validate(state["proposal"])
        for a in proposal.proposed_actions:
            d = state["decisions"].get(a.action_hash)
            if d and d["outcome"] == "allow" and a.action_hash not in state["executed"]:
                self._execute(state, req, proposal, a, c.PolicyDecision.model_validate(d), approval_id=None)
        self._finish_or_pause(state)

    def _n_await(self, s: dict) -> None:
        """Human pause. Nothing may have side effects before `interrupt()`: on resume this node runs again from the top."""
        payload = interrupt({"pending": self._pending(s)})
        self._apply_resume(s, payload)
        self._finish_or_pause(s)

    def _apply_resume(self, s: dict, p: dict) -> None:
        req = self._req(s)
        proposal = c.Proposal.model_validate(s["proposal"])
        kind = p["kind"]
        if kind == "execute":
            action = c.ProposedAction.model_validate(p["action"])
            dec = c.PolicyDecision.model_validate(p["decision"])
            if self._execute(s, req, proposal, action, dec, approval_id=p["approval_id"]) != "deferred":
                # who decided what, for the audit (the scorecard counts approved / overridden from these entries)
                self._trace({"type": "action_approved" if p["resolution"] == "approved" else "action_overridden",
                             "incident_id": req.incident.incident_id, "incident_version": req.incident.incident_version,
                             "action": action.action, "action_hash": p["hash"], "executed_hash": p["exec_hash"],
                             "operator_id": p.get("operator_id"), "approval_id": p["approval_id"]})
                s["decisions"].setdefault(p["exec_hash"], p["decision"])
                if p["exec_hash"] != p["hash"]:
                    s["resolved"][p["hash"]] = p["resolution"]
        elif kind == "resolve":
            s["resolved"][p["hash"]] = p["how"]
        elif kind == "retry":       # actions deferred by an audit outage
            for a in proposal.proposed_actions:
                d = s["decisions"].get(a.action_hash)
                if d and d["outcome"] == "allow" and a.action_hash not in s["executed"] \
                        and a.action_hash not in s["resolved"]:
                    self._execute(s, req, proposal, a, c.PolicyDecision.model_validate(d), approval_id=None)
        else:
            raise ValueError(f"unknown resume payload {kind!r}")

    def _execute(self, state: dict, req: c.InvestigationRequest, proposal: c.Proposal, action: c.ProposedAction,
                 decision: c.PolicyDecision, approval_id: str | None) -> str:
        """Run one action at most once. Order: reserve -> trace the intent -> submit -> record. Re-entrant: after a
        crash it reads the reservation and the executor's own record instead of submitting again."""
        h, version = action.action_hash, req.incident.incident_version
        key = f"{h}:v{version}"
        if self.execution_mode == "shadow":
            state["resolved"][h] = "shadow"
            self._trace({"type": "shadow_not_executed", "incident_id": req.incident.incident_id,
                         "action": action.action, "action_hash": h, "authority": decision.authority})
            return "done"
        with _lock_for(key):
            if h in state["executed"]:
                return "done"
            fresh = self.store.reserve_execution(key, h, version)
            if fresh:
                self.crash("after_reserve")
                try:
                    self.audit.append({"type": "execution_intent", "incident_id": req.incident.incident_id,
                                       "action": action.action, "action_hash": h, "key": key,
                                       "authority": decision.authority, "approval_id": approval_id})
                except AuditUnavailable:
                    self.store.release_reservation(key)    # no trace, no action: stays pending
                    return "deferred"
                self.crash("after_intent")
                st = self._submit(req, proposal, action, decision, approval_id, key)
                self.crash("after_submit")
            else:
                row = self.store.get_reservation(key)
                if row["state"] == "done":
                    st = c.ExecutionState.model_validate_json(row["detail"])
                elif row["state"] == "unknown":
                    st = None
                else:      # a previous attempt died between reserving and recording: ask the executor, never resubmit
                    st = self._status(key)
            if st is None:
                self.store.set_reservation(key, "unknown", "no executor record")
                state["executed"][h] = {"state": "unknown", "detail": "no executor record"}
                state["error"] = f"execution outcome unknown for {action.action}: manual check required"
                return "unknown"
            self.store.set_reservation(key, "done", st.model_dump_json())
            state["executed"][h] = st.model_dump(mode="json")
            self._trace({"type": "execution_result", "incident_id": req.incident.incident_id, "action": action.action,
                         "action_hash": h, "state": st.state, "detail": st.detail})
            wo = self.store.workorder_by_action(h) if st.state == "succeeded" else None
            if wo is not None:
                self._trace({"type": "workorder_opened", "incident_id": req.incident.incident_id,
                             "work_order_id": wo["work_order_id"], "action": action.action, "action_hash": h,
                             "node_id": wo["node_id"], "approver_id": wo["approver_id"],
                             "approval_id": wo["approval_id"], "due": wo["due"]})
            return "done"

    def _status(self, key: str) -> c.ExecutionState | None:
        try:
            raw = self.ports.execution.status(key)
            return None if raw is None else c.ExecutionState.model_validate(raw)
        except Exception:  # noqa: BLE001
            return None

    def _submit(self, req, proposal, action, decision, approval_id, key) -> c.ExecutionState | None:
        inc = req.incident
        try:
            return c.ExecutionState.model_validate(self.ports.execution.submit(c.ExecutionRequest(
                execution_id=f"X-{action.action_hash[7:19]}-v{inc.incident_version}", proposal_id=proposal.proposal_id,
                action_hash=action.action_hash, policy_request_id=decision.request_id, approval_id=approval_id,
                expected_incident_version=inc.incident_version, idempotency_key=key)))
        except Exception:  # noqa: BLE001 - we cannot know whether it ran: unknown, never retried
            return None

    # ------------------------------------------------------------------ human decisions
    def _resume_graph(self, thread: str, payload: dict) -> dict:
        """Deliver a decision to the interrupted await node. A thread that is no longer waiting is left alone."""
        with self._lease(thread):
            snap = self.graph.get_state(self.config(thread))
            if snap.next == ("await",):
                try:
                    self.graph.invoke(Command(resume=payload), self.config(thread), durability="sync")
                except LostRace:
                    pass
            return self._state(thread)

    def _supersede(self, thread: str, message: str) -> None:
        with self._lease(thread):
            s = self._state(thread)
            s.update(final="superseded", step="done", error=message)
            self.graph.update_state(self.config(thread), {"s": s}, as_node="dispatch")
            self._project(s)

    def resume(self, thread: str, rr: c.ResumeRequest) -> c.InvestigationResource:
        state = self._state(thread)
        if state is None:
            raise EngineError("NOT_FOUND", f"no investigation {thread}")
        req = self._req(state)
        inc = req.incident
        status = self._status_of(state)
        latest = self.store.latest_version(inc.incident_id)
        if status == "superseded" or latest != inc.incident_version or rr.expected_incident_version != inc.incident_version:
            raise EngineError("STALE_INCIDENT", f"incident is at version {latest}",
                              expected_version=rr.expected_incident_version, current_version=latest)
        changed = self._pinned_changes(state)
        if rr.decision in ("approved", "overridden") and self._topology_changed(state, req):
            changed.append("topology")
        if changed:
            self._supersede(thread, f"{', '.join(changed)} changed during the pause")
            self._trace({"type": "superseded", "incident_id": inc.incident_id,
                         "reason": "_or_".join(changed) + "_changed"})
            raise EngineError("PRECONDITION_FAILED", f"{', '.join(changed)} changed: a new incident version is required",
                              current_version=latest)
        h = rr.action_hash
        if status != "awaiting_approval":
            already = state["executed"].get(h) or state["resolved"].get(h)
            if already and rr.decision in ("approved", "overridden", "rejected") and \
                    (h in state["executed"] or state["resolved"].get(h) in ("rejected", "overridden")):
                return self.resource(thread)            # idempotent retry by the approval service
            raise EngineError("PRECONDITION_FAILED", f"investigation is {status}, nothing to decide")
        if h not in self._pending(state):
            raise EngineError("PRECONDITION_FAILED", "action is not pending approval")
        proposal = c.Proposal.model_validate(state["proposal"])
        action = next(a for a in proposal.proposed_actions if a.action_hash == h)
        now = self.clock.now()
        if rr.decision == "expired":
            if now <= action.expires_at:
                raise EngineError("PRECONDITION_FAILED", "action has not expired")
            return self._resolve(thread, inc.incident_id, h, "expired", {"type": "action_expired", "action_hash": h})
        try:
            record = self.ports.approvals.get_approval(rr.approval_id)
        except Exception as exc:  # noqa: BLE001
            raise EngineError("DEPENDENCY_UNAVAILABLE", f"approval service unavailable ({type(exc).__name__})") from exc
        if not isinstance(record, c.ApprovalRecord):
            raise EngineError("PRECONDITION_FAILED", "no approval record for this resume request")
        if record.action_hash != h or record.decision != rr.decision or record.incident_id != inc.incident_id:
            raise EngineError("PRECONDITION_FAILED", "approval record does not match the resume request")
        if rr.decision == "rejected":
            return self._resolve(thread, inc.incident_id, h, "rejected",
                                 {"type": "action_rejected", "action_hash": h, "reason": rr.reason,
                                  "operator_id": record.operator_id})
        if rr.decision == "more_evidence":
            self._trace({"type": "more_evidence_requested", "incident_id": inc.incident_id, "action_hash": h,
                         "operator_id": record.operator_id, "reason": rr.reason})
            if self.coordinator is None:
                return self.resource(thread)   # no coordinator wired: the request is recorded only
            remaining = max(0, req.constraints.max_checks - state["checks_used"])    # the budget is not renewed
            newer = self.coordinator.add_evidence(inc.incident_id, [], remaining_checks=remaining)
            self._supersede(thread, f"superseded by version {newer.incident.incident_version}")
            return self.investigate(newer)
        ok, why = validate_approval(record, pending_hash=h, current_version=latest, now=now, accept=(rr.decision,))
        if not ok:
            code = "STALE_INCIDENT" if "stale" in why else "PRECONDITION_FAILED"
            raise EngineError(code, why, expected_version=record.incident_version, current_version=latest)
        if now > action.expires_at:
            raise EngineError("PRECONDITION_FAILED", "action expired before it was approved")
        if rr.decision == "approved":
            return self._run_decision(thread, req, action, h,
                                      c.PolicyDecision.model_validate(state["decisions"][h]), record, h, "approved")
        return self._override(thread, state, req, proposal, rr, record, h, now)

    def _override(self, thread, state, req, proposal, rr, record, h, now) -> c.InvestigationResource:
        inc = req.incident
        ov = rr.override_action
        if ov is None or record.override_action != ov:
            raise EngineError("PRECONDITION_FAILED", "override action missing or different from the approval record")
        expected = c.action_hash(action=ov.action, scope=ov.scope, params=ov.params, incident_id=inc.incident_id,
                                 incident_version=inc.incident_version, evidence_version=inc.evidence_version)
        if ov.action_hash != expected:
            raise EngineError("PRECONDITION_FAILED", "override action hash is not canonical")
        if ov.action not in [str(a) for a in req.constraints.allowed_actions] or ov.scope.node_id not in inc.node_ids:
            raise EngineError("PRECONDITION_FAILED", "override action is outside the allowed actions or scope")
        if now > ov.expires_at:
            raise EngineError("PRECONDITION_FAILED", "override action already expired")
        dec = self._decide(state, self._policy_request(state, req, proposal, ov, 900), req.constraints.policy_version)
        if dec.outcome == "deny":
            raise EngineError("PRECONDITION_FAILED", f"policy denies the override: {dec.reason}")
        self.store.put_override(ov.action_hash, ov.model_dump_json())
        return self._run_decision(thread, req, ov, h, dec, record, ov.action_hash, "overridden")

    def _run_decision(self, thread, req, action, orig_hash, decision, record, exec_hash,
                      resolution) -> c.InvestigationResource:
        if not self.store.claim_decision(thread, orig_hash):
            if self.store.get_reservation(f"{exec_hash}:v{req.incident.incident_version}") is None:
                return self.resource(thread)        # another worker is deciding right now
        s = self._resume_graph(thread, {
            "kind": "execute", "hash": orig_hash, "exec_hash": exec_hash, "resolution": resolution,
            "action": action.model_dump(mode="json"), "decision": decision.model_dump(mode="json"),
            "approval_id": record.approval_id, "operator_id": record.operator_id})
        if exec_hash not in s["executed"] and s["resolved"].get(exec_hash) != "shadow":
            self.store.release_decision(thread, orig_hash)
            raise EngineError("DEPENDENCY_UNAVAILABLE", "audit log unavailable: the action was not executed")
        return self.resource(thread)

    def _resolve(self, thread: str, incident_id: str, h: str, how: str, entry: dict) -> c.InvestigationResource:
        if not self.store.claim_decision(thread, h):
            return self.resource(thread)
        self._resume_graph(thread, {"kind": "resolve", "hash": h, "how": how})
        self._trace({**entry, "incident_id": incident_id})
        return self.resource(thread)

    # ------------------------------------------------------------------ background duties
    # finished: nothing will ever resume these threads, so their checkpoints are only replay detail
    _FINISHED = ("closed", "failed", "superseded", "rejected_input")

    def prune_checkpoints(self) -> int:
        """Delete the checkpoints of investigations finished more than retention.checkpoint_days ago (batch 2, D2).
        Waiting ones are never touched; the audit log, the store rows and the evidence stay."""
        before = (self.clock.now() - timedelta(days=self.cfg.retention.checkpoint_days)).isoformat()
        pruned = 0
        for thread in self.store.finished_before(self._FINISHED, before):
            try:
                self._checkpointer.delete_thread(thread)
                pruned += 1
            except Exception:  # noqa: BLE001 - a failed prune leaves the thread as it was; retried next sweep
                log.warning("checkpoint prune failed for %s", thread)
        if pruned:
            self._trace({"type": "checkpoints_pruned", "count": pruned, "before": before})
        return pruned

    def sweep_expired(self) -> int:
        """Expire pending actions whose validity ended. An expired action is never executed."""
        expired = 0
        for thread, _, _ in self.store.list_investigations(["awaiting_approval"]):
            with self._lease(thread):
                s = self._state(thread)
                if s is None or s["step"] != "await":
                    continue
                now = self.clock.now()
                for a in s["proposal"]["proposed_actions"]:
                    h = a["action_hash"]
                    if h in self._pending(s) and now > datetime.fromisoformat(a["expires_at"]) \
                            and self.store.claim_decision(thread, h):
                        s = self._resume_graph(thread, {"kind": "resolve", "hash": h, "how": "expired"})
                        self._trace({"type": "action_expired", "action_hash": h, "incident_id": s["incident_id"]})
                        expired += 1
        return expired

    def watchdog_tick(self) -> int:
        """Give every investigation that outlived deadline + margin its fallback proposal (plan D16)."""
        handled = 0
        for thread, _, deadline in self.store.list_investigations(ACTIVE):
            if self.clock.now() <= datetime.fromisoformat(deadline) + timedelta(
                    seconds=self.cfg.investigation.watchdog_margin_s):
                continue
            try:
                with self._lease(thread, wait_s=0.0):          # a live worker on it: leave it alone
                    s = self._state(thread)
                    if s is None or s["step"] in ("done", "await"):
                        continue
                    req = self._req(s)
                    inc = req.incident
                    if s["proposal"] is None:
                        pid = f"P-{inc.incident_id}-{inc.incident_version}-a"
                        try:        # the work a hung case already did is reported, unless its state cannot be read
                            done = self._inquiry(s)
                        except Exception:  # noqa: BLE001 - the safety net must never fail on a broken state
                            done = None
                        try:
                            fb = fallback_proposal(req, "deadline", self.policy, self.clock.now(),
                                                   trace_id=f"T-{inc.incident_id}-{inc.incident_version}",
                                                   proposal_id=pid, language=self.language, config=self.cfg,
                                                   lead_basis=s.get("lead_basis", "scored"), done=done,
                                                   hyps=(done.hyps if done else None) or None,
                                                   evidence_ids=list(s.get("evidence_ids") or []))
                        except NoSafeAction:
                            continue
                        if not self.store.insert_proposal(inc.incident_id, inc.incident_version, pid, fb.model_dump_json()):
                            fb = c.Proposal.model_validate_json(self.store.get_proposal(inc.incident_id, inc.incident_version))
                        s["proposal"] = fb.model_dump(mode="json")
                    s["stop_reason"], s["step"] = s["stop_reason"] or "deadline", "policy"
                    self.graph.update_state(self.config(thread), {"s": s}, as_node="propose")
                    self._trace({"type": "watchdog_fallback", "thread": thread})
                    try:
                        self.graph.invoke(None, self.config(thread), durability="sync")
                    except LostRace:
                        pass
                    handled += 1
            except EngineError:
                continue
        return handled

    def recover_all(self) -> int:
        """After a restart: start accepted-but-unstarted requests, continue every unfinished investigation, and retry
        actions deferred by an audit outage."""
        n = 0
        for _, body in self.store.inbox_pending():
            self.investigate(c.InvestigationRequest.model_validate_json(body))
            n += 1
        for thread, _, _ in self.store.list_investigations(ACTIVE):
            with self._lease(thread):
                snap = self.graph.get_state(self.config(thread))
                if snap.values:
                    try:
                        n += int(self._continue(thread, snap))
                    except LostRace:
                        pass
        for thread, _, _ in self.store.list_investigations(["awaiting_approval"]):
            s = self._state(thread)
            if s is not None and any(s["decisions"][h]["outcome"] == "allow" for h in self._pending(s)):
                self._resume_graph(thread, {"kind": "retry"})
                n += 1
        return n


__all__ = ["ALL_CRASH_POINTS", "Engine", "EngineError", "LostRace", "SimulatedCrash", "lease_name"]
