"""Explanation artifact (report 7.3): produced by the explanation worker AFTER the numerical decision, stored beside the
evidence record, referenced by the operator view. Detection never waits for it and never depends on it.

Physics rules come first, because a model attribution is not proof of a physical cause. An explanation never carries a
confidence: that belongs to the verdict.
"""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from .common import AwareDatetime, ContractModel, Identifier, Sha256


class FeatureAttribution(ContractModel):
    feature: str
    contribution: float = Field(description="signed weight relative to `background`; not a physical cause")


class ExplanationArtifact(ContractModel):
    artifact_id: Identifier
    incident_id: Identifier
    node_id: Identifier
    model_run_id: Identifier = Field(description="the frozen model run that produced the verdict being explained")
    method: Literal["shap", "lime", "physics_rules", "integrated_gradients", "graph_explainer"]
    method_version: str
    target: str = Field(description="the output explained, e.g. 'measurement_problem'")
    attributions: list[FeatureAttribution] = Field(default_factory=list)
    background: str = Field(description="reference the attribution is relative to (SHAP background, LIME neighbourhood)")
    fidelity: float | None = Field(default=None, ge=0.0, le=1.0)
    stability: float | None = Field(default=None, ge=0.0, le=1.0)
    limits: list[str] = Field(min_length=1, description="what this explanation does NOT show (mandatory)")
    input_hash: Sha256 = Field(description="hash of the features the explanation was computed from")
    created_at: AwareDatetime
