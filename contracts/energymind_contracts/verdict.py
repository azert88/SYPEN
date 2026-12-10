"""Typed, validated mirror of `energymind/schemas.py::Verdict` (owned by the controller).

This file does NOT redefine the Verdict: it validates what `Verdict.to_dict()` produces,
so the detector/explain pipeline keeps its dataclass and the agent gets checked input.
"""
from __future__ import annotations

from typing import Any

from pydantic import Field, field_validator, model_validator

from .common import (AwareDatetime, ConfidenceComponents, ContractModel, HypothesisKind, Identifier, Probability,
                     VerdictLabel)
from .explanation import ExplanationArtifact

CLASSES = ("normal", "measurement_problem", "physical_event")


class PhysicsCheckV1(ContractModel):
    check_id: Identifier
    supported: bool = Field(description="False = could not be evaluated, NEVER counted as passed")
    passed: bool | None = None
    observed: float | None = None
    expected_lo: float | None = None
    expected_hi: float | None = None
    normalized_residual: float | None = None
    unit: str | None = Field(default=None, description="unit of observed/expected, e.g. V, W, 1 (2.2.0)")
    note: str = ""

    @model_validator(mode="after")
    def _unsupported_has_no_result(self) -> "PhysicsCheckV1":
        if not self.supported and self.passed is not None:
            raise ValueError(f"check {self.check_id}: unsupported check cannot have passed={self.passed}")
        return self


class TopFeature(ContractModel):
    feature: str
    contribution: float


class VerdictV1(ContractModel):
    incident_id: Identifier
    node_id: Identifier
    start: AwareDatetime
    end: AwareDatetime
    probs: list[Probability] = Field(min_length=3, max_length=3,
                                     description="[p_normal, p_measurement, p_physical], calibrated")
    label: VerdictLabel
    confidence: Probability
    channels: list[str] = Field(default_factory=list)
    top_features: list[TopFeature] = Field(default_factory=list)
    physics_checks: list[PhysicsCheckV1] = Field(default_factory=list)
    explanation: str = ""
    model_version: str = ""
    policy_version: str = ""
    proposed_action: str = ""
    window: dict[str, Any] = Field(default_factory=dict)
    window_id: str = ""
    content_hash: str = ""
    model_run_id: str = ""
    topology_snapshot_id: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    contradiction_ids: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    hypotheses: list[str] = Field(default_factory=list, description="'kind' or 'kind:channel'")
    confidence_components: ConfidenceComponents | None = None
    novel_regime: bool | None = Field(default=None, description="None = unknown, treated as True by the policy")
    attribution: ExplanationArtifact | None = Field(
        default=None, description="2.3.0, optional: the ML owner's SHAP/LIME attribution of THIS verdict (model behaviour, "
                                  "never a physical cause); same node and incident")

    @field_validator("probs")
    @classmethod
    def _probs_sum_to_one(cls, v: list[float]) -> list[float]:
        if abs(sum(v) - 1.0) > 1e-3:
            raise ValueError(f"probs must sum to 1 (got {sum(v):.4f})")
        return v

    @field_validator("hypotheses")
    @classmethod
    def _known_hypotheses(cls, v: list[str]) -> list[str]:
        known = {h.value for h in HypothesisKind}
        for h in v:
            if h.split(":", 1)[0] not in known:
                raise ValueError(f"unknown hypothesis kind '{h}'; allowed: {sorted(known)}")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> "VerdictV1":
        if self.end <= self.start:
            raise ValueError("end must be after start")
        if self.attribution is not None and (self.attribution.node_id != self.node_id
                                             or self.attribution.incident_id != self.incident_id):
            raise ValueError("attribution must explain this verdict (same node_id and incident_id)")
        if self.label != VerdictLabel.UNRESOLVED.value:
            idx = CLASSES.index(self.label)
            if abs(self.confidence - self.probs[idx]) > 1e-6:
                raise ValueError("confidence must equal the calibrated prob of `label`")
        elif abs(self.confidence - max(self.probs)) > 1e-6:
            raise ValueError("for 'unresolved', confidence must equal max(probs)")
        return self

    @classmethod
    def from_dataclass(cls, verdict: Any) -> "VerdictV1":
        """Accept an `energymind.schemas.Verdict` instance or its `to_dict()`."""
        data = verdict.to_dict() if hasattr(verdict, "to_dict") else dict(verdict)
        return cls.model_validate(data)
