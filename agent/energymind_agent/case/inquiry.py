"""Everything an investigation learned, in one plain record that the builder and the explainer read."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import energymind_contracts as c


@dataclass(frozen=True)
class Primary:
    """The investigated subject, whatever opened the case. A detector verdict gives every field; a physics lead (no
    verdict, contract 2.5.0) gives the node, the window and the law evidence only: `confidence` is None (never
    invented, never displayed) and the label is "unresolved"."""
    node_id: str
    start: datetime
    end: datetime
    channels: list[str]
    label: str
    confidence: float | None
    probs: list[float] | None
    missing: list[str]
    physics_checks: list[c.PhysicsCheckV1]
    evidence_ids: list[str]
    window_id: str | None
    content_hash: str | None
    topology_snapshot_id: str | None
    verdict: c.VerdictV1 | None
    lead: c.LeadRef | None

    @property
    def scored(self) -> bool:
        """True when the calibrated detector gave a confidence."""
        return self.confidence is not None


def primary_of(incident: c.IncidentSnapshot) -> Primary:
    """The first verdict (the coordinator orders verdicts by ascending confidence, most cautious first) when the
    incident has any; otherwise the first physics lead."""
    if incident.verdicts:
        v = incident.verdicts[0]
        return Primary(
            node_id=v.node_id, start=v.start, end=v.end, channels=v.channels, label=v.label, confidence=v.confidence,
            probs=v.probs, missing=v.missing, physics_checks=v.physics_checks, evidence_ids=v.evidence_ids,
            window_id=v.window_id, content_hash=v.content_hash, topology_snapshot_id=v.topology_snapshot_id,
            verdict=v, lead=None)
    lead = next((x for x in incident.leads if x.origin == "physics"), None)
    if lead is None:
        raise ValueError(f"incident {incident.incident_id} has neither a verdict nor a physics lead")
    return Primary(
        node_id=lead.node_id, start=lead.start, end=lead.end, channels=list(lead.channels), label="unresolved",
        confidence=None, probs=None, missing=[], physics_checks=[],
        evidence_ids=[lead.law_evidence_id] if lead.law_evidence_id else [], window_id=None, content_hash=None,
        topology_snapshot_id=incident.topology_snapshot_id, verdict=None, lead=lead)


def own_physics_lead(incident: c.IncidentSnapshot, node_id: str) -> c.LeadRef | None:
    """The physics lead on this very house, None when physics opened a case only on other houses of the incident.
    What opened a case is decided per house (spec 5.4): another house's broken law says nothing about this one."""
    return next((x for x in incident.leads if x.origin == "physics" and x.node_id == node_id), None)


def derived_window_ref(node_id: str, start: datetime, end: datetime) -> str:
    """The deterministic window id of a window that has none of its own (the physics watch uses the same rule)."""
    return "W-" + c.sha256_of({"node": node_id, "start": start.isoformat(), "end": end.isoformat()})[7:19]


def window_ref(p: Primary | c.VerdictV1) -> str:
    """The window id, or a deterministic one derived from what defines the window (node, start, end).
    Never a placeholder: two windows never share an id."""
    return p.window_id or derived_window_ref(p.node_id, p.start, p.end)


def verdict_hash(v: Primary | c.VerdictV1) -> str:
    """The detector's own content hash when it gave one, otherwise the hash of the verdict's full content. A
    physics-only primary has no verdict: the hash of its lead."""
    if isinstance(v, Primary):
        if v.verdict is not None:
            return verdict_hash(v.verdict)
        return c.sha256_of(v.lead.model_dump(mode="json"))
    return v.content_hash or c.sha256_of(v.model_dump(mode="json"))


@dataclass
class Inquiry:
    request: c.InvestigationRequest
    hyps: list[c.Hypothesis]
    evidence_ids: list[str]
    checks_run: list[c.CheckSummary] = field(default_factory=list)
    contradiction_ids: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    data_gaps: list[str] = field(default_factory=list)
    attribution: dict | None = None       # the ML owner's attribution (model behaviour, never evidence)  # laws not checkable + what they need, context gaps
    results: list[c.CheckResult] = field(default_factory=list)
    sources: int = 0                      # independent sources, see hypotheses.count_independent_sources
    repeat_count: int = 0                 # recent low-confidence detections on this channel
    retrieved_case_ids: list[str] = field(default_factory=list)
    stop_reason: str | None = None
    law_results: list = field(default_factory=list)       # LawResult from the law screen (contract 2.2.0)
    law_evidence_id: str | None = None
    simulations: list = field(default_factory=list)       # SimulationResult: hints, never sources        # budget_exhausted | deadline | tool_failure | None
    lead_basis: str = "scored"            # scored | physics_unscored | model_only | model_confirmed
    model_disagrees: bool = False         # the check that tests the model's suspect contradicted it (design 5.3)
    model_confirmed: bool = False         # the check that tests the model's suspect confirmed it (any basis)
    belief: dict | None = None            # the weighed evidence: probability per cause (design 2026-11-28)
    supported_answers: int = 0            # checks/laws that gave a real answer
    belief_prior: dict | None = None      # the detector's own start (the evidence must raise the leader above it)
    evidence_notes: dict = field(default_factory=dict)   # evidence id -> {kind, produced_by, summary}: what the value models read

    @property
    def opened_by(self) -> str:
        """Who opened the case on the investigated house: `physics` (a broken law, no detector score), `both` (a
        detector verdict and a broken law on this house) or `model` (a detector verdict alone)."""
        v = self.primary
        if not v.scored:
            return "physics"
        return "both" if own_physics_lead(self.request.incident, v.node_id) is not None else "model"

    @property
    def primary(self) -> Primary:
        """The investigated subject: the most cautious verdict, else the first physics lead (see `primary_of`)."""
        return primary_of(self.request.incident)
