"""2.7.0 (value-oriented actions): what an action is worth, the work order that carries it out, and the ranked list.

Everything here is DATA the agent computes deterministically from evidence it already holds (agent/coordination/value.py);
no model text ever writes a value. A value that cannot be computed says so (`computable=false`, `reason`): there is no
placeholder number. Units are kept apart (customer_minutes, kWh, TND, truck_rolls_avoided, peak_loading_pct); the optional
`tnd_equivalent` exists only to rank actions against each other and always lists the assumptions it rests on.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import Field, model_validator

from .common import ActionType, AwareDatetime, ContractModel, Identifier, Probability, Sha256


class ValueDriver(ContractModel):
    """One number a value rests on: where it came from."""

    name: str = Field(min_length=1, max_length=64)
    value: float
    evidence_id: Identifier | None = Field(default=None, description="the evidence record that holds the number")
    source: Literal["evidence", "window", "config"] = Field(
        description="evidence: read from a check/law/footprint record; window: counted from the case's own time "
                    "window; config: a parameter of configs/value.yaml (also listed in `assumptions`)")


class ActionValue(ContractModel):
    value_model: str = Field(min_length=1, max_length=64, description="name in configs/actions.yaml")
    computable: bool
    unit: str | None = Field(default=None, description="customer_minutes | kWh | TND | truck_rolls_avoided | peak_loading_pct")
    amount: float | None = None
    tnd_equivalent: float | None = Field(default=None, description="ranking aid only; rests on `assumptions`")
    label: str | None = Field(default=None, max_length=80, description="e.g. 'avoided cost (assumption)'")
    figures: dict[str, float] = Field(default_factory=dict, description="named intermediate numbers (customers, kWh...)")
    drivers: list[ValueDriver] = Field(default_factory=list)
    evidence_ids: list[Identifier] = Field(default_factory=list, description="the evidence the figure rests on")
    assumptions: list[str] = Field(default_factory=list, description="keys of configs/value.yaml the figure used")
    notes: list[str] = Field(default_factory=list, max_length=8, description="what is deliberately NOT claimed")
    reason: str | None = Field(default=None, max_length=300, description="why it cannot be computed (or was dropped)")
    text: str = Field(default="", max_length=600, description="the value in words; its numbers are claim-checked")
    claim_check: Literal["passed", "failed", "not_run"] = "not_run"

    @model_validator(mode="after")
    def _computable_or_says_why(self) -> "ActionValue":
        if self.computable:
            if self.unit is None or self.amount is None:
                raise ValueError("a computable value needs a unit and an amount")
            if not self.drivers:
                raise ValueError("a computable value must list the numbers it rests on (drivers)")
        else:
            if not self.reason:
                raise ValueError("a value that cannot be computed must say why")
            if self.amount is not None or self.tnd_equivalent is not None:
                raise ValueError("a value that cannot be computed carries no number")
        return self


class WorkOrderDraft(ContractModel):
    """What a person is asked to do, written before anyone approves it; the approval turns it into a work order."""

    who: str = Field(min_length=1, max_length=120, description="the role that carries it out")
    what: str = Field(min_length=1, max_length=300)
    where: Identifier = Field(description="the node (house, meter or section) the work is about")
    due: AwareDatetime
    checklist: list[str] = Field(default_factory=list, max_length=12)


class RankedAction(ContractModel):
    rank: int = Field(ge=1, le=4)
    action: ActionType
    action_hash: Sha256 = Field(description="hash of the matching entry of proposed_actions")
    authority: Literal["auto", "human"]
    title: str = Field(min_length=1, max_length=120)
    why: str = Field(min_length=1, max_length=500, description="the reason, with the evidence ids it rests on")
    evidence_ids: list[Identifier] = Field(default_factory=list)
    confidence: Probability | None = Field(
        default=None, description="the case's own weighed probability of the causes this action answers; None = not "
                                  "weighed. Never the detector's confidence relabelled.")
    confidence_basis: str | None = Field(default=None, max_length=80)
    value: ActionValue
    work_order: WorkOrderDraft | None = None


class WorkOrderStatus(str, Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    CANCELLED = "cancelled"


class WorkOrder(ContractModel):
    """Created when an approver approves (or overrides to) an action that has a work-order template."""

    work_order_id: Identifier
    investigation_id: Identifier | None = None
    incident_id: Identifier
    incident_version: int = Field(ge=1)
    action: ActionType
    action_hash: Sha256
    approval_id: Identifier | None = None
    approver_id: Identifier = Field(description="from the approver's key, never from a request body")
    node_id: Identifier
    who: str
    what: str
    where: Identifier
    due: AwareDatetime
    checklist: list[str] = Field(default_factory=list)
    status: WorkOrderStatus = WorkOrderStatus.OPEN
    outcome_note: str = Field(default="", max_length=500)
    created_at: AwareDatetime
    updated_at: AwareDatetime


class WorkOrderStatusIn(ContractModel):
    status: WorkOrderStatus
    note: str = Field(default="", max_length=500)


__all__ = ["ActionValue", "RankedAction", "ValueDriver", "WorkOrder", "WorkOrderDraft", "WorkOrderStatus",
           "WorkOrderStatusIn"]
