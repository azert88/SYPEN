"""INPUT of the agent layer and the investigation resource it exposes.

Producer of InvestigationRequest: the incident coordinator (Phase 1: an adapter that
reads outputs/incidents.jsonl). Transport: payload of an `incident.updated.v1` event,
or body of `POST /v1/investigations`.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import Field, model_validator

from .common import (ActionType, AwareDatetime, ContractModel, Identifier, Sha256)
from .proposal import Proposal, ProposedAction
from .verdict import VerdictV1

LeadOrigin = Literal["physics", "model"]


class LeadRef(ContractModel):
    """2.5.0: what made an incident open on a node and a window. A `physics` lead is a violated law found by the
    physics watch (no detector verdict, hence no confidence); a `model` lead is a detector verdict."""

    node_id: Identifier
    start: AwareDatetime
    end: AwareDatetime
    origin: LeadOrigin
    law_evidence_id: Identifier | None = Field(
        default=None, description="evidence id of the law report that holds the violation (physics leads)")
    violated_laws: list[Identifier] = Field(default_factory=list)
    channels: list[str] = Field(default_factory=list)


class IncidentSnapshot(ContractModel):
    incident_id: Identifier
    incident_version: int = Field(ge=1, description="monotonic; a new version invalidates older proposals")
    evidence_version: Sha256 = Field(description="hash of the evidence set this version is built on")
    node_ids: list[Identifier] = Field(min_length=1)
    feeder_id: Identifier | None = None
    opened_at: AwareDatetime
    verdicts: list[VerdictV1] = Field(
        min_length=0, description="2.5.0: may be empty when a physics lead opened the incident (then `leads` is not)")
    leads: list[LeadRef] = Field(
        default_factory=list, description="2.5.0: what opened the incident; empty for a pre-2.5.0 incident")
    feeder_evidence_ids: list[Identifier] = Field(default_factory=list)
    topology_snapshot_id: Identifier | None = None

    @property
    def origin(self) -> Literal["physics", "model", "both"]:
        """Where the case came from: a physics lead and a verdict = both; a physics lead alone = physics."""
        physics = any(lead.origin == "physics" for lead in self.leads)
        if physics and self.verdicts:
            return "both"
        return "physics" if physics else "model"

    @model_validator(mode="after")
    def _verdicts_belong_to_incident(self) -> "IncidentSnapshot":
        if not self.verdicts and not self.leads:
            raise ValueError("an incident needs at least one verdict or one lead")
        for v in self.verdicts:
            if v.incident_id != self.incident_id:
                raise ValueError(f"verdict for {v.incident_id} inside incident {self.incident_id}")
            if v.node_id not in self.node_ids:
                raise ValueError(f"verdict node {v.node_id} not in node_ids")
        for lead in self.leads:
            if lead.node_id not in self.node_ids:
                raise ValueError(f"lead node {lead.node_id} not in node_ids")
        return self


class InvestigationConstraints(ContractModel):
    max_checks: int = Field(default=3, ge=0, le=3)
    max_llm_calls: int = Field(default=8, ge=0, le=20)
    deadline: AwareDatetime
    allowed_tools: list[str] = Field(default_factory=lambda: [
        "get_asset_context", "get_evidence", "run_supported_check",
        "simulate_hypothesis", "retrieve_cases", "propose_action", "evaluate_laws"])
    allowed_actions: list[ActionType] = Field(
        min_length=1, description="read from policy.yaml by the producer, never hard-coded")
    policy_version: str


class InvestigationRequest(ContractModel):
    schema_version: str = "investigation-request/2"
    idempotency_key: str = Field(description="'{incident_id}:v{incident_version}'")
    scope_token: str = Field(description="opaque, issued by the gateway; the agent cannot widen it")
    incident: IncidentSnapshot
    constraints: InvestigationConstraints

    @model_validator(mode="after")
    def _key_matches(self) -> "InvestigationRequest":
        expected = f"{self.incident.incident_id}:v{self.incident.incident_version}"
        if self.idempotency_key != expected:
            raise ValueError(f"idempotency_key must be '{expected}'")
        return self


class InvestigationState(str, Enum):
    """States of the durable workflow (report Table 14 / OMEGA Part VII)."""

    EVIDENCE_RECEIVED = "evidence_received"
    INVESTIGATING = "investigating"
    RETRIEVING = "retrieving"
    PROPOSING = "proposing"
    POLICY_EVALUATED = "policy_evaluated"
    AWAITING_APPROVAL = "awaiting_approval"
    EXECUTED = "executed"
    CLOSED = "closed"
    UNRESOLVED = "unresolved"
    REJECTED_INPUT = "rejected_input"
    SUPERSEDED = "superseded"  # a newer incident version arrived


class InvestigationResource(ContractModel):
    """Body of GET /v1/investigations/{id} and payload of investigation.updated.v1."""

    investigation_id: Identifier
    incident_id: Identifier
    incident_version: int = Field(ge=1)
    state: InvestigationState
    checks_used: int = Field(ge=0, le=3)
    llm_calls_used: int = Field(ge=0)
    proposal: Proposal | None = None
    pending_approval_action_hashes: list[Sha256] = Field(default_factory=list)
    trace_id: Identifier
    updated_at: AwareDatetime
    error: str | None = None


class ResumeRequest(ContractModel):
    """POST /v1/investigations/{id}/resume, sent by the approval service, never by the UI directly."""

    approval_id: Identifier
    action_hash: Sha256
    expected_incident_version: int = Field(ge=1)
    decision: str = Field(pattern="^(approved|rejected|overridden|more_evidence|expired)$",
                          description="'expired' is only sent by the expiry sweeper")
    reason: str = Field(default="", max_length=2000)
    override_action: ProposedAction | None = None

    @model_validator(mode="after")
    def _reason_required(self) -> "ResumeRequest":
        if self.decision in {"rejected", "overridden"} and not self.reason.strip():
            raise ValueError("a reason is mandatory for a rejection or an override")
        if self.decision == "overridden" and self.override_action is None:
            raise ValueError("an override must carry the replacement action")
        return self
