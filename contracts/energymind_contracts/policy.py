"""What the agent sends to the policy gateway and what flows after it (approval, execution).

Owner: governance teammate (policy.py / OPA, approvals, executor). The agent only
PRODUCES PolicyRequest and CONSUMES PolicyDecision and ResumeRequest.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import Field, model_validator

from .common import ActionType, AwareDatetime, ContractModel, Identifier, Probability, Sha256
from .proposal import ProposedAction


class Authority(str, Enum):
    AUTO = "auto"
    HUMAN = "human"
    NONE = "none"


class PolicyRequest(ContractModel):
    """POST /v1/policy/evaluate (Phase 2) or policy.route() adapter (Phase 1). One per action."""

    request_id: Identifier
    incident_id: Identifier
    incident_version: int = Field(ge=1)
    evidence_version: Sha256
    proposal_id: Identifier
    action: ActionType
    action_hash: Sha256
    node_id: Identifier
    channels: list[str] = Field(default_factory=list)
    verdict_label: str
    confidence: Probability
    independent_evidence_sources: int = Field(ge=0, description="distinct source lineages, not evidence count")
    novel_regime: bool | None = Field(default=None, description="None = unknown; the policy treats it as True")
    repeat_count: int = Field(default=0, ge=0, description="recent low-confidence detections on this channel")
    evidence_age_s: int = Field(ge=0)
    consequence_grade: str | None = Field(
        default=None, pattern="^(none|overload)$",
        description="2.2.0: thermal consequence of a real event on the supply path (law L12); None = not assessed")
    lead_basis: Literal["scored", "physics_unscored", "model_only", "model_confirmed"] = Field(
        default="scored",
        description="2.5.0: scored = a detector verdict and a violated law (or no law screen needed); "
                    "physics_unscored = opened by a physics lead, no verdict, no confidence; "
                    "model_only = a detector verdict with no violated law")
    expires_at: AwareDatetime
    requested_by: Identifier = Field(default="agent", description="service identity; real identity comes from mTLS/token")


class PolicyDecision(ContractModel):
    request_id: Identifier
    action_hash: Sha256
    outcome: str = Field(pattern="^(allow|deny|review)$")
    authority: Authority
    reason: str
    policy_version: str
    expires_at: AwareDatetime

    @model_validator(mode="after")
    def _coherent(self) -> "PolicyDecision":
        mapping = {"allow": "auto", "review": "human", "deny": "none"}
        if mapping[self.outcome] != self.authority:
            raise ValueError(f"outcome '{self.outcome}' requires authority '{mapping[self.outcome]}'")
        return self


class ApprovalRecord(ContractModel):
    """Written by the approval service when an authenticated operator decides."""

    approval_id: Identifier
    incident_id: Identifier
    incident_version: int = Field(ge=1)
    action_hash: Sha256
    decision: str = Field(pattern="^(approved|rejected|overridden|more_evidence)$")
    operator_id: Identifier
    reason: str = ""
    override_action: ProposedAction | None = None
    decided_at: AwareDatetime
    expires_at: AwareDatetime

    @model_validator(mode="after")
    def _reason(self) -> "ApprovalRecord":
        if self.decision in {"rejected", "overridden"} and not self.reason.strip():
            raise ValueError("reason mandatory for rejection/override")
        if self.decision == "overridden" and self.override_action is None:
            raise ValueError("an override must carry the replacement action")
        return self


class ExecutionRequest(ContractModel):
    execution_id: Identifier
    proposal_id: Identifier
    action_hash: Sha256
    policy_request_id: Identifier
    approval_id: Identifier | None = Field(default=None, description="required when authority=human")
    expected_incident_version: int = Field(ge=1)
    idempotency_key: str


class ExecutionState(ContractModel):
    execution_id: Identifier
    action_hash: Sha256
    state: str = Field(pattern="^(succeeded|failed|unknown|rejected_stale|rejected_expired)$")
    detail: str = ""
    finished_at: AwareDatetime
