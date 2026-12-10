"""Grid context, check capabilities, measurement windows, data estimates and case references (contract 2.1.0, additive).

- GridContext (owner: graph service, Neo4j; report 7.4 "authoritative typed store of the approved grid"): what the grid
  IS around an asset. The agent takes feeder, section and meters from here, never from a caller.
- CheckCapabilities (owner: feeder/check service): what can be MEASURED there, check by check.
- WindowManifest (owner: ingestion): payload of `measurement.window.ready.v1` (report 5).
- EstimateRequest/EstimateResult (owner: feeder service): the replacement value of report Table 15, on a SEPARATE channel.
- CaseReference (owner: shared library): payload of `case.approved.v1` / `case.revoked.v1`.
"""
from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from .common import AwareDatetime, ContractModel, HypothesisKind, Identifier, Sha256


class Relation(str, Enum):
    CONNECTS_TO = "CONNECTS_TO"
    SUPPLIES = "SUPPLIES"
    MEASURES = "MEASURES"
    SAME_FEEDER = "SAME_FEEDER"
    SAME_PHASE = "SAME_PHASE"
    SAME_SECTION = "SAME_SECTION"


class GridNeighbour(ContractModel):
    asset_id: Identifier
    meter_id: Identifier = Field(description="lineage token 'meter:<id>'; independence is judged on meters")
    relation: Relation
    electrical_distance_ohm: float | None = Field(default=None, ge=0, description="impedance of the path; None = unknown")
    phase: str | None = None
    has_independent_meter: bool
    has_pv: bool = False
    inferred: bool = Field(default=False, description="True = edge not verified; evidence resting on it never rules out")


class UpstreamRef(ContractModel):
    meter_id: Identifier | None = None
    transformer_id: Identifier


class GridContext(ContractModel):
    asset_id: Identifier
    asset_type: str = Field(description="house | meter | transformer | feeder | pv | load")
    feeder_id: Identifier
    section_id: Identifier = Field(description="assets behind the same line section share an outage scope")
    transformer_id: Identifier
    bus_id: Identifier | None = None
    phases: list[str] = Field(default_factory=list)
    meter_ids: list[Identifier] = Field(min_length=1)
    pv_kwp: float = Field(default=0.0, ge=0)
    equipment_class: str = Field(default="", description="for case retrieval compatibility, e.g. smart-3ph")
    upstream: UpstreamRef
    neighbours: list[GridNeighbour] = Field(default_factory=list)
    topology_snapshot_id: Identifier
    snapshot_hash: Sha256
    valid_from: AwareDatetime


class CheckCapability(ContractModel):
    check_id: Identifier
    runnable: bool
    needs: list[str] = Field(default_factory=list, description="instrumentation the check needs")
    missing: list[str] = Field(default_factory=list, description="what is missing when runnable is false")


class CheckCapabilities(ContractModel):
    asset_id: Identifier
    topology_snapshot_id: Identifier
    calibration_version: Sha256 = Field(description="the thresholds the checks will use (learned on clean data)")
    checks: list[CheckCapability]

    @model_validator(mode="after")
    def _missing_explains(self) -> "CheckCapabilities":
        for ch in self.checks:
            if not ch.runnable and not ch.missing:
                raise ValueError(f"check {ch.check_id} is not runnable: say what is missing")
        return self


class WindowManifest(ContractModel):
    """Payload of measurement.window.ready.v1: the window exists, by content hash, before anyone analyses it."""

    window_id: Identifier
    node_id: Identifier
    start: AwareDatetime
    end: AwareDatetime
    rows: int = Field(ge=0)
    channels: list[str]
    content_hash: Sha256
    dataset: str = Field(default="", description="source and version of the raw data")

    @model_validator(mode="after")
    def _ordered(self) -> "WindowManifest":
        if self.end <= self.start:
            raise ValueError("end must be after start")
        return self


class EstimateRequest(ContractModel):
    asset_id: Identifier
    channel: str
    start: AwareDatetime
    end: AwareDatetime
    scope_token: str
    idempotency_key: str


class EstimateResult(ContractModel):
    """A replacement value, written on `estimate:<channel>`, never over the raw value (report Table 15)."""

    evidence_id: Identifier
    asset_id: Identifier
    channel: str = Field(pattern=r"^estimate:[a-z0-9_]+$")
    method: str = Field(description="e.g. neighbour_median, own_profile")
    values: list[float | None]
    timestamps: list[AwareDatetime]
    uncertainty: float | None = Field(default=None, ge=0, description="same unit as the values; None = unknown")
    source_lineage: list[Identifier]
    expires_at: AwareDatetime

    @model_validator(mode="after")
    def _aligned(self) -> "EstimateResult":
        if len(self.values) != len(self.timestamps):
            raise ValueError("values and timestamps must have the same length")
        return self


class CaseReference(ContractModel):
    """Payload of case.approved.v1 / case.revoked.v1. A revocation blocks retrieval before the index entry goes."""

    case_id: Identifier
    case_version: int = Field(ge=1)
    status: str = Field(pattern="^(approved|revoked)$")
    verified_cause: HypothesisKind
    equipment_class: str
    scope: str
    reviewer_id: Identifier
    reason: str = ""
    source_hash: Sha256
    valid_until: AwareDatetime
    origin: str = Field(default="reviewed", pattern="^(reviewed|simulated_inspection|check_confirmed|weighed)$",
                        description="2.6.0: where the card's verified cause came from")

    @model_validator(mode="after")
    def _revocation_says_why(self) -> "CaseReference":
        if self.status == "revoked" and not self.reason.strip():
            raise ValueError("a revocation must give its reason")
        return self
