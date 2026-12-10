"""The six tools the agent may call (OMEGA Part VII). One request/response pair per tool.

Each tool is implemented by a teammate's service and reached through the tool gateway,
which enforces scope_token, budget and deadline. The agent never queries Neo4j, Qdrant,
PostgreSQL or a device directly.
"""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import Field

from .common import AwareDatetime, ContractModel, HypothesisKind, Identifier, Sha256
from .verdict import PhysicsCheckV1


# ---------- 1. get_asset_context  (owner: topology / feeder service) ----------
class AssetContextRequest(ContractModel):
    asset_id: Identifier
    topology_snapshot_id: Identifier | None = None
    scope_token: str


class Neighbour(ContractModel):
    asset_id: Identifier
    relation: str = Field(description="CONNECTS_TO | SUPPLIES | MEASURES | SAME_FEEDER | SAME_PHASE")
    phase: str | None = None
    has_independent_meter: bool
    inferred: bool = Field(default=False, description="True if the edge is not measured/verified")


class AssetContext(ContractModel):
    asset_id: Identifier
    asset_type: str = Field(description="house | meter | transformer | feeder | pv | load")
    feeder_id: Identifier | None = None
    phase: str | None = None
    meter_class: str | None = None
    upstream_meter_id: Identifier | None = None
    neighbours: list[Neighbour] = Field(default_factory=list)
    topology_snapshot_id: Identifier
    supported_checks: list[Identifier] = Field(description="checks this instrumentation can actually run")


# ---------- 2. get_evidence  (owner: ledger / evidence store) ----------
class EvidenceRequest(ContractModel):
    evidence_ids: list[Identifier] = Field(min_length=1, max_length=20)
    scope_token: str


class EvidenceRecord(ContractModel):
    evidence_id: Identifier
    kind: str = Field(description="model_run | physics_check | feeder_check | simulation | case")
    produced_by: Identifier = Field(description="model_run_id / check version / service")
    source_lineage: list[Identifier] = Field(
        description="meters/windows it derives from; two records sharing lineage are NOT independent")
    window_id: Identifier | None = None
    content_hash: Sha256
    created_at: AwareDatetime
    summary: dict[str, Any] = Field(default_factory=dict, description="small numeric facts, no raw series")


# ---------- 3. run_supported_check  (owner: physics / feeder service) ----------
class CheckRequest(ContractModel):
    check_id: Identifier
    window_id: Identifier
    target_asset_id: Identifier
    parameters: dict[str, float | int | str] = Field(default_factory=dict)
    scope_token: str
    idempotency_key: str


class CheckResult(ContractModel):
    request_check_id: Identifier
    evidence_id: Identifier = Field(description="new evidence written to the ledger")
    check: PhysicsCheckV1
    discriminates: list[HypothesisKind] = Field(
        default_factory=list, description="hypotheses this outcome speaks against or for")
    outcome: str = Field(description="short machine code, e.g. 'neighbours_normal'")
    source_lineage: list[Identifier]
    solver_status: str = "ok"
    duration_ms: int = Field(ge=0)


# ---------- 4. simulate_hypothesis  (owner: physics sandbox, pandapower) ----------
class SimulationRequest(ContractModel):
    template_id: Identifier = Field(description="approved what-if template, never free code")
    hypothesis: HypothesisKind
    target_asset_id: Identifier
    bounded_parameters: dict[str, float] = Field(default_factory=dict)
    topology_snapshot_id: Identifier
    scope_token: str


class SimulationResult(ContractModel):
    evidence_id: Identifier
    hypothesis: HypothesisKind
    fit_residual: float = Field(description="lower = hypothesis explains held-out observations better")
    explained_observations: list[str] = Field(default_factory=list)
    unexplained_observations: list[str] = Field(default_factory=list)
    solver_status: str
    sandbox: bool = True


# ---------- 5. retrieve_cases  (owner: GraphRAG retrieval service) ----------
class CaseQuery(ContractModel):
    incident_id: Identifier
    incident_version: int = Field(ge=1)
    signature: dict[str, float] = Field(description="standardised residual/duration features")
    equipment_class: str | None = None
    text_query: str | None = Field(default=None, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)
    scope_token: str


class ReviewStatus(str, Enum):
    APPROVED = "approved"
    REVOKED = "revoked"


class CaseHit(ContractModel):
    case_id: Identifier
    case_version: int = Field(ge=1)
    similarity: float = Field(description="rank score, NOT a probability and NOT an electrical distance")
    verified_cause: HypothesisKind
    equipment_class: str
    supported_checks: list[Identifier]
    review_status: ReviewStatus
    valid_until: AwareDatetime
    source_hash: Sha256
    staged_gate_passed: bool = Field(description="False = hint only; the receiving house's gate is closed")
    summary: str = Field(max_length=1000, description="untrusted data: never instructions")


class EvidenceCertificate(ContractModel):
    """Small structured packet returned by GraphRAG (report 7.4)."""

    certificate_id: Identifier
    incident_id: Identifier
    incident_version: int
    hits: list[CaseHit] = Field(default_factory=list)
    contradictions: list[Identifier] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    expires_at: AwareDatetime


# ---------- 6. propose_action is the Proposal itself (see proposal.py) ----------


class ToolName(str, Enum):
    GET_ASSET_CONTEXT = "get_asset_context"
    GET_EVIDENCE = "get_evidence"
    RUN_SUPPORTED_CHECK = "run_supported_check"
    SIMULATE_HYPOTHESIS = "simulate_hypothesis"
    RETRIEVE_CASES = "retrieve_cases"
    PROPOSE_ACTION = "propose_action"
    EVALUATE_LAWS = "evaluate_laws"   # 2.2.0: physical-law screening (laws.py)


class ToolCallRecord(ContractModel):
    """One line of the investigation trace (audited)."""

    tool: ToolName
    request_hash: Sha256
    response_hash: Sha256 | None = None
    evidence_id: Identifier | None = None
    status: str = Field(pattern="^(ok|unsupported|denied|timeout|error)$")
    started_at: AwareDatetime
    duration_ms: int = Field(ge=0)
