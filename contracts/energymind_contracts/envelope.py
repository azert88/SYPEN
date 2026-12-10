"""Event envelope (OMEGA Part VIII). Every message on the queue is wrapped in it.

Delivery is at-least-once: consumers deduplicate on `event_id` and ignore an
`entity_version` lower than or equal to the one already processed.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Generic, TypeVar

from pydantic import Field, model_validator

from .canonical import sha256_of
from .common import AwareDatetime, ContractModel, Identifier, Sha256


class EventType(str, Enum):
    MEASUREMENT_WINDOW_READY = "measurement.window.ready.v1"
    LOCAL_EVIDENCE_READY = "local.evidence.ready.v1"
    FEEDER_EVIDENCE_READY = "feeder.evidence.ready.v1"
    INCIDENT_UPDATED = "incident.updated.v1"           # -> consumed by the agent
    EXPLANATION_READY = "explanation.ready.v1"
    INVESTIGATION_UPDATED = "investigation.updated.v1"  # <- produced by the agent
    DECISION_RECORDED = "decision.recorded.v1"
    EXECUTION_COMPLETED = "execution.completed.v1"
    OUTCOME_REVIEWED = "outcome.reviewed.v1"            # -> curation of shared cases
    CASE_APPROVED = "case.approved.v1"
    CASE_REVOKED = "case.revoked.v1"


P = TypeVar("P")


class EventEnvelope(ContractModel, Generic[P]):
    event_id: Identifier
    event_type: EventType
    producer: Identifier = Field(description="service name, e.g. 'incident-coordinator'")
    tenant_id: Identifier = "demo"
    asset_id: Identifier | None = Field(default=None, description="partition key (house or feeder)")
    correlation_id: Identifier = Field(description="same value end to end for one incident trace")
    event_time: AwareDatetime = Field(description="time on the electrical system")
    produced_at: AwareDatetime
    entity_id: Identifier
    entity_version: int = Field(ge=1)
    content_hash: Sha256 = Field(description="sha256 of the canonical JSON of `payload`")
    schema_version: str = "1"
    payload: P

    @model_validator(mode="after")
    def _hash_matches_payload(self) -> "EventEnvelope[P]":
        expected = sha256_of(self.payload)
        if self.content_hash != expected:
            raise ValueError(f"content_hash mismatch: expected {expected}")
        return self

    @classmethod
    def wrap(cls, payload: Any, **fields: Any) -> "EventEnvelope":
        return cls(payload=payload, content_hash=sha256_of(payload), **fields)
