"""Executor: the only component that applies an action. The agent never executes anything itself.

Data actions take real, reversible effect in the quality ledger (report Table 15): a flag keeps the raw value; a
quarantine excludes the channel until expiry or revert; an advisory estimate is computed by the feeder service and
written on `estimate:<channel>`, never over the raw value. An inspection opens a ticket. Actions that would change an
asset (recalibrate, isolate, remote meter restart) stay in the sandbox with a rollback description: no physical effect
(report Table 2). The field actions (dispatch a crew, notify customers, billing review, security check, relief plan)
change nothing here either: approving one opens a WORK ORDER for the person who does it (coordination/workorders.py).
Idempotent by key; it re-checks the incident version and the action expiry at the moment of execution.
"""
from __future__ import annotations

from datetime import datetime

import energymind_contracts as c

from ..infra.clock import Clock
from ..infra.events import envelope
from .quality_ledger import QualityLedger
from .workorders import open_for
from ..case.field_actions import ACTIONS
from ..infra.store import Store

ROLLBACK = {
    "recalibrate_meter": "restore the previous calibration constants recorded before the change",
    "isolate_load": "reconnect the load after a fresh precondition check",
    "remote_meter_restart": "the meter keeps its previous configuration; if it stays silent, escalate to a site visit",
}


class SandboxExecutor:
    def __init__(self, store: Store, clock: Clock, *, estimates=None, scope=None, approvals=None):
        self.store, self.clock = store, clock
        self.ledger = QualityLedger(store)
        self.estimates, self.scope = estimates, scope    # feeder EstimatePort; scope issuer for its token
        self.approvals = approvals                        # who approved (the work order carries the approver's id)
        self.effects: list[str] = []      # keys applied by THIS process (tests); the ledger is the durable record

    def _state(self, key: str, row: dict) -> c.ExecutionState:
        return c.ExecutionState(execution_id=row["execution_id"], action_hash=row["action_hash"], state=row["state"],
                                detail=row["detail"], finished_at=datetime.fromisoformat(row["finished_at"]))

    def status(self, idempotency_key: str) -> c.ExecutionState | None:
        row = self.store.exec_get(idempotency_key)
        return self._state(idempotency_key, row) if row else None

    def submit(self, req: c.ExecutionRequest) -> c.ExecutionState:
        existing = self.status(req.idempotency_key)
        if existing:
            return existing
        now = self.clock.now()
        found = self.store.proposal_by_id(req.proposal_id)
        state, detail = "rejected_stale", "unknown proposal"
        if found:
            incident_id, _, body = found
            proposal = c.Proposal.model_validate_json(body)
            action = next((a for a in proposal.proposed_actions if a.action_hash == req.action_hash), None)
            if action is None and (ov := self.store.get_override(req.action_hash)):
                action = c.ProposedAction.model_validate_json(ov)   # a human's replacement action
            if action is None:
                state, detail = "rejected_stale", "action hash is not part of the proposal"
            elif self.store.latest_version(incident_id) != req.expected_incident_version:
                state, detail = "rejected_stale", "incident version changed"
            elif now > action.expires_at:
                state, detail = "rejected_expired", "action expired"
            else:
                state, detail = self._apply(action, incident_id, req, now, proposal)
        result = c.ExecutionState(execution_id=req.execution_id, action_hash=req.action_hash, state=state,
                                  detail=detail, finished_at=now)
        event = envelope("execution.completed.v1", result, entity_id=req.idempotency_key,
                         entity_version=req.expected_incident_version, correlation_id=req.proposal_id,
                         event_time=now, now=now)
        first = self.store.exec_put(req.idempotency_key, req.execution_id, req.action_hash, state, detail,
                                    now.isoformat(), event=event)
        if first and state == "succeeded":
            self.effects.append(req.idempotency_key)
        return self.status(req.idempotency_key)

    def _approver(self, approval_id: str | None) -> str:
        """The approver as the approval service recorded it ('unknown' when it cannot be read: never taken from a body)."""
        if not approval_id or self.approvals is None:
            return "unknown"
        try:
            return str(self.approvals.get_approval(approval_id).operator_id)
        except Exception:  # noqa: BLE001 - the work order still opens; the approval id lets anyone look the approver up
            return "unknown"

    def _work_order(self, action: c.ProposedAction, incident_id: str, req: c.ExecutionRequest, now,
                    proposal: c.Proposal) -> dict | None:
        if action.action not in ACTIONS.entries or ACTIONS.entries[action.action].work_order is None:
            return None
        return open_for(self.store, ACTIONS, proposal, action, incident_id=incident_id,
                        version=req.expected_incident_version, idempotency_key=req.idempotency_key,
                        approval_id=req.approval_id, approver_id=self._approver(req.approval_id), now=now)

    def _tell_steg(self, wo: dict, action: c.ProposedAction, proposal: c.Proposal, now) -> None:
        """The agent acted alone (policy auto_dispatch): it writes to STEG's inbox what it sent, where, and why, so a
        person can cancel the work order. Never to the customer (the thread's origin is the agent)."""
        supported = sorted({str(getattr(h.kind, "value", h.kind)).replace("_", " ") for h in proposal.hypotheses
                            if h.status == "supported"})
        why = f"the investigation supports {', '.join(supported)}" if supported else "the checks did not settle the cause"
        text = (f"I opened work order {wo['work_order_id']}: {wo['who']} to {wo['node_id']}. {wo['what']} "
                f"Due {wo['due'][:16].replace('T', ' ')}. Why: {why}. Cancel it on Work orders if it is not needed.")
        try:
            self.store.request_open(wo["node_id"], f"The AI sent: {str(action.action).replace('_', ' ')}", text, "agent",
                                    now.isoformat(), by="agent")
        except Exception:  # noqa: BLE001 - the work order is the effect; a missing note never undoes it
            pass

    def _apply(self, action: c.ProposedAction, incident_id: str, req: c.ExecutionRequest, now,
               proposal: c.Proposal) -> tuple[str, str]:
        node, chans = action.scope.node_id, list(action.scope.channels)
        w0, w1 = action.params.get("window_start"), action.params.get("window_end")
        common = dict(action_hash=action.action_hash, action=action.action, node_id=node, channels=chans,
                      window_start=w0, window_end=w1, expires_at=action.expires_at, now=now)
        eid = "Q-" + c.sha256_of(req.idempotency_key)[7:19]
        wo = self._work_order(action, incident_id, req, now, proposal)
        if wo and not req.approval_id:
            self._tell_steg(wo, action, proposal, now)
        if action.action in c.MUTATING_ACTIONS:
            self.ledger.record(eid, detail={"sandbox": True, "rollback": ROLLBACK.get(action.action, "")}, **common)
            return "succeeded", (f"sandbox: no physical effect (record {eid}; rollback: {ROLLBACK.get(action.action, '')})"
                                 + (f"; work order {wo['work_order_id']} opened" if wo else ""))
        if action.action in c.FIELD_ACTIONS:       # a person does it: the work order is the effect, nothing else changes
            return "succeeded", f"work order {wo['work_order_id']} opened for {node} ({action.action}); no data or asset changed"
        if action.action == "request_inspection":
            ticket = "INSP-" + c.sha256_of(req.idempotency_key)[7:19]
            reason = str(action.params.get("reason_code") or "unspecified")
            self.store.inspection_open(ticket, incident_id, req.expected_incident_version, action.action_hash,
                                       node, reason, now.isoformat())
            return "succeeded", (f"inspection ticket {ticket} opened for {node} ({reason})"
                                 + (f"; work order {wo['work_order_id']} opened" if wo else ""))
        if action.action == "advisory_estimate":
            if self.estimates is None or not w0 or not w1:
                return "failed", "estimate service not configured or window unknown: nothing written"
            estimates = []
            try:
                for ch in chans or ["p"]:
                    token = self.scope.issue(incident_id, req.expected_incident_version, [node], None) if self.scope else ""
                    est = c.EstimateResult.model_validate(self.estimates.estimate(c.EstimateRequest(
                        asset_id=node, channel=ch, start=datetime.fromisoformat(w0), end=datetime.fromisoformat(w1),
                        scope_token=token, idempotency_key=f"{req.idempotency_key}:{ch}")))
                    estimates.append(est.model_dump(mode="json"))
            except Exception as exc:  # noqa: BLE001 - a failed estimate is reported, never silently "done"
                return "failed", f"estimate not computed: {type(exc).__name__}"
            self.ledger.record(eid, detail={"estimate": estimates}, **common)
            return "succeeded", (f"advisory_estimate: written on {', '.join(e['channel'] for e in estimates)} "
                                 f"(method {estimates[0]['method']}), raw value kept")
        # flag_sample, quarantine_channel
        self.ledger.record(eid, detail={}, **common)
        return "succeeded", f"{action.action}: reversible, raw value kept (record {eid})"
