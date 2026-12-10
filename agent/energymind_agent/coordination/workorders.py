"""Work orders: what a person is asked to do once an action is approved.

An approved (or overridden-to) action that has a work-order template in configs/actions.yaml opens exactly one work order
(unique on the action's hash), carrying the approver's id as the approval service recorded it. A work order is then
moved open -> in_progress -> done, or cancelled, by an operator or the client; done and cancelled are final. The agent
never marks one done on its own: only a person's status change, or the inspector's report on the visit that the work
order asked for, closes it. Every opening and every change is written to the audit by the caller.
"""
from __future__ import annotations

from datetime import datetime

import energymind_contracts as c

from ..case.field_actions import ActionBook, work_order_draft
from ..infra.store import Store

TRANSITIONS = {"open": {"in_progress", "done", "cancelled"}, "in_progress": {"done", "cancelled"},
               "done": set(), "cancelled": set()}
STATUSES = tuple(TRANSITIONS)


def work_order_id(idempotency_key: str) -> str:
    return "WO-" + c.sha256_of(idempotency_key)[7:19]


def open_for(store: Store, book: ActionBook, proposal: c.Proposal, action: c.ProposedAction, *, incident_id: str,
             version: int, idempotency_key: str, approval_id: str | None, approver_id: str, now: datetime) -> dict | None:
    """The work order of an approved action, or None when the action has no template. Idempotent: a second call for the
    same action returns the existing one."""
    existing = store.workorder_by_action(action.action_hash)
    if existing is not None:
        return existing
    draft = next((r.work_order for r in proposal.ranked_actions
                  if r.action_hash == action.action_hash and r.work_order is not None), None)
    if draft is None:        # an override's action, or an action that fell outside the ranked four: the template's draft
        draft = work_order_draft(book, action.action, action.scope.node_id, now, proposal.explanation.language)
    if draft is None:
        return None
    store.workorder_open({
        "work_order_id": work_order_id(idempotency_key), "investigation_id": f"INV-{incident_id}-{version}",
        "incident_id": incident_id, "incident_version": version, "action": action.action,
        "action_hash": action.action_hash, "approval_id": approval_id, "approver_id": approver_id,
        "node_id": action.scope.node_id, "who": draft.who, "what": draft.what, "where": draft.where,
        "due": draft.due.isoformat(), "checklist": list(draft.checklist), "created_at": now.isoformat()})
    return store.workorder_by_action(action.action_hash)


def set_status(store: Store, work_order_id_: str, status: str, note: str, now: datetime) -> tuple[str, dict | None]:
    """('updated' | 'unchanged' | 'refused' | 'missing', the work order). Asking for the status it already has is
    idempotent ('unchanged'); leaving a final status is refused."""
    wo = store.workorder_get(work_order_id_)
    if wo is None:
        return "missing", None
    if wo["status"] == status:
        return "unchanged", wo
    allowed_from = [s for s, to in TRANSITIONS.items() if status in to]
    if wo["status"] not in allowed_from or not store.workorder_set_status(work_order_id_, status, note, now.isoformat(),
                                                                          allowed_from=allowed_from):
        return "refused", store.workorder_get(work_order_id_)
    return "updated", store.workorder_get(work_order_id_)


def as_contract(wo: dict) -> c.WorkOrder:
    return c.WorkOrder(
        work_order_id=wo["work_order_id"], investigation_id=wo["investigation_id"], incident_id=wo["incident_id"],
        incident_version=wo["incident_version"], action=wo["action"], action_hash=wo["action_hash"],
        approval_id=wo["approval_id"], approver_id=wo["approver_id"], node_id=wo["node_id"], who=wo["who"],
        what=wo["what"], where=wo["where"], due=wo["due"], checklist=wo["checklist"], status=wo["status"],
        outcome_note=wo["outcome_note"], created_at=wo["created_at"], updated_at=wo["updated_at"])


__all__ = ["STATUSES", "TRANSITIONS", "as_contract", "open_for", "set_status", "work_order_id"]
