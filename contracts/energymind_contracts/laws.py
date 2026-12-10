"""Physical-law screening (contract 2.2.0, additive). Owner: our physics service.

Tool `evaluate_laws`: `POST /v1/laws/evaluate` with a `LawRequest` returns a `LawReport`, one `LawResult` per law.
A law is `verified`, `violated`, or `not_applicable` (it could not be evaluated, and says what is missing). A law that
could not be evaluated is never counted as verified.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import Field, model_validator

from .common import AwareDatetime, ContractModel, Identifier
from .context import NodeContext, Phase
from .verdict import PhysicsCheckV1


class LawStatus(str, Enum):
    VERIFIED = "verified"
    VIOLATED = "violated"
    NOT_APPLICABLE = "not_applicable"


class LawResult(ContractModel):
    law_id: Identifier = Field(description="e.g. L1_meter_consistency, L6_branch_kvl")
    status: LawStatus
    check: PhysicsCheckV1 = Field(description="observed vs expected interval, residual and unit")
    missing: list[str] = Field(default_factory=list, description="what prevented the evaluation (not_applicable)")
    meters: list[Identifier] = Field(default_factory=list, description="meters whose data were used")
    fallback: str | None = Field(default=None, description="a weaker source used for a requirement, e.g. 'neighbours:grid_context'")

    @model_validator(mode="after")
    def _status_matches_check(self) -> "LawResult":
        if self.status == LawStatus.NOT_APPLICABLE.value:
            if not self.missing:
                raise ValueError("a not_applicable law must say what is missing")
            if self.check.supported:
                raise ValueError("a not_applicable law was not evaluated: check.supported must be false")
        else:
            if not self.check.supported:
                raise ValueError(f"a {self.status} law must have an evaluated check")
            if (self.status == LawStatus.VERIFIED.value) != (self.check.passed is True):
                raise ValueError("verified means check.passed=true; violated means check.passed=false")
        return self


class LawRequest(ContractModel):
    asset_id: Identifier
    window_id: Identifier
    start: AwareDatetime
    end: AwareDatetime
    context: NodeContext = Field(description="what the agent received from the graph, possibly partial")
    laws: list[Identifier] = Field(default_factory=list, description="empty = every law the context allows")
    scope_token: str
    idempotency_key: str

    @model_validator(mode="after")
    def _ordered(self) -> "LawRequest":
        if self.end <= self.start:
            raise ValueError("end must be after start")
        return self


class SymptomFinding(ContractModel):
    """2.4.0: what the symptom screen saw on one channel of the node's meter, against the node's own baseline. Evidence
    from the suspect's own meter: it may support a cause, never rule one out."""

    channel: str
    phase: Phase
    finding: Literal["level_shift", "zero", "missing", "repeats", "ramp"]
    observed: float | None = None
    baseline: float | None = None
    score: float | None = Field(default=None, description="how far beyond its bound, in units of the bound")


class LawReport(ContractModel):
    evidence_id: Identifier
    asset_id: Identifier
    results: list[LawResult]
    source_lineage: list[Identifier] = Field(description="every meter, window and snapshot the report rests on")
    measurement_gaps: list[str] = Field(default_factory=list, description="series missing or of unusable quality")
    topology_snapshot_id: Identifier | None = None
    duration_ms: int = Field(ge=0)
    symptoms: list[SymptomFinding] = Field(default_factory=list, description="2.4.0: the symptom screen of the window")


__all__ = ["LawReport", "LawRequest", "LawResult", "LawStatus", "SymptomFinding"]
