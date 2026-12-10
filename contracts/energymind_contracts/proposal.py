"""OUTPUT of the agent layer: a Proposal. Never a decision, never an authorisation.

Consumers: policy gateway (POST /v1/policy/evaluate, one PolicyRequest per action),
operator UI (shows it), decision log (stores it), knowledge curator (after review).
"""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import Field, model_validator

from .canonical import action_hash
from .common import (DATA_REPAIR_ACTIONS, MUTATING_ACTIONS, ActionType, AwareDatetime, ConfidenceComponents,
                     ContractModel, HypothesisKind, HypothesisStatus, Identifier, Probability, Sha256,
                     VerdictLabel, families_of)
from .value import ActionValue, RankedAction


class ActionScope(ContractModel):
    node_id: Identifier
    channels: list[str] = Field(default_factory=list)
    feeder_id: Identifier | None = None


class ProposedAction(ContractModel):
    action: ActionType
    scope: ActionScope
    params: dict[str, float | int | str | bool] = Field(default_factory=dict)
    rationale: str = Field(max_length=500)
    action_hash: Sha256 = Field(description="energymind_contracts.canonical.action_hash(...)")
    expires_at: AwareDatetime


class Hypothesis(ContractModel):
    kind: HypothesisKind
    channel: str | None = None
    status: HypothesisStatus
    supporting_evidence_ids: list[Identifier] = Field(default_factory=list)
    contradicting_evidence_ids: list[Identifier] = Field(default_factory=list)
    note: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _eliminated_needs_evidence(self) -> "Hypothesis":
        if self.status == HypothesisStatus.ELIMINATED.value and not self.contradicting_evidence_ids:
            raise ValueError(f"hypothesis {self.kind} eliminated without contradicting evidence")
        return self


class CheckSummary(ContractModel):
    check_id: Identifier
    evidence_id: Identifier
    outcome: str
    note: str = Field(default="", description="the check's own reason, kept when it could not answer")


class CitedValue(ContractModel):
    name: str
    value: float
    unit: str


class Claim(ContractModel):
    claim: str = Field(max_length=300)
    evidence_id: Identifier
    values: list[CitedValue] = Field(default_factory=list)


class Explanation(ContractModel):
    text: str = Field(min_length=1, max_length=2000)
    language: str = Field(default="fr", pattern="^(fr|en|ar)$")
    claims: list[Claim] = Field(default_factory=list)
    generator: str = Field(pattern="^(llm|template)$")
    claim_check: str = Field(pattern="^(passed|failed|not_run)$")
    llm_model: str | None = None
    prompt_version: str | None = None

    @model_validator(mode="after")
    def _llm_text_must_be_checked(self) -> "Explanation":
        if self.generator == "llm" and self.claim_check != "passed":
            raise ValueError("LLM text may only be published if the claim check passed; use the template")
        return self


class EscalationReason(str, Enum):
    NONE = "none"
    AMBIGUOUS_HYPOTHESES = "ambiguous_hypotheses"
    LOW_CONFIDENCE = "low_confidence"
    HUMAN_ONLY_ACTION = "human_only_action"
    SINGLE_SOURCE_EVIDENCE = "single_source_evidence"
    BUDGET_EXHAUSTED = "budget_exhausted"
    DEADLINE = "deadline"
    TOOL_FAILURE = "tool_failure"
    LLM_FAILURE = "llm_failure"
    NOVEL_REGIME = "novel_regime"
    REPEATED_LOW_CONFIDENCE = "repeated_low_confidence"
    MODEL_DISAGREES = "model_disagrees"          # 2.6.0: the check that tests the model's suspect contradicted it


class ProposalStatus(str, Enum):
    PROPOSED = "proposed"            # normal end of an investigation
    UNRESOLVED = "unresolved"        # could not separate hypotheses; human needed
    FALLBACK = "fallback"            # agent/LLM failed; deterministic rules produced it


class Proposal(ContractModel):
    schema_version: str = "proposal/2"
    proposal_id: Identifier
    incident_id: Identifier
    incident_version: int = Field(ge=1)
    evidence_version: Sha256
    verdict_label: VerdictLabel = Field(description="copied from the detector, never changed")
    confidence: Probability = Field(description="copied from the calibrated verdict, never generated")
    calibration_id: str | None = None
    prediction_set: list[VerdictLabel] | None = None
    confidence_components: ConfidenceComponents | None = Field(default=None, description="copied, never generated")
    hypotheses: list[Hypothesis] = Field(min_length=1)
    checks_run: list[CheckSummary] = Field(default_factory=list, max_length=3)
    retrieved_case_ids: list[Identifier] = Field(default_factory=list)
    affected_assets: list[str] = Field(min_length=1)
    evidence_ids: list[Identifier] = Field(min_length=1)
    contradiction_ids: list[Identifier] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list, description="observations that would separate the open hypotheses")
    proposed_actions: list[ProposedAction] = Field(default_factory=list)
    recommended_check: str | None = None
    escalation_reason: EscalationReason
    weighed: dict | None = Field(default=None, description="2.6.0: {cause, p, close_min} when the case closed on the "
                                                           "weighed evidence (estimates from measured checks)")
    ranked_actions: list[RankedAction] = Field(
        default_factory=list, max_length=4,
        description="2.7.0: up to four of the proposed actions, ranked by the value computed from evidence, then by "
                    "reversibility; each with its work-order draft. Order only: authority stays with the policy.")
    case_value: ActionValue | None = Field(
        default=None, description="2.7.0: what the case delivers even when no action is asked, e.g. an avoided dispatch")
    explanation: Explanation
    status: ProposalStatus
    agent_version: str
    workflow_version: str
    trace_id: Identifier
    created_at: AwareDatetime

    @model_validator(mode="after")
    def _invariants(self) -> "Proposal":
        known = set(self.evidence_ids) | set(self.contradiction_ids)
        # every cited evidence must be declared
        for c in self.explanation.claims:
            if c.evidence_id not in known:
                raise ValueError(f"claim cites unknown evidence {c.evidence_id}")
        for ch in self.checks_run:
            if ch.evidence_id not in known:
                raise ValueError(f"check {ch.check_id} evidence {ch.evidence_id} not in evidence_ids")
        for h in self.hypotheses:
            for e in [*h.supporting_evidence_ids, *h.contradicting_evidence_ids]:
                if e not in known:
                    raise ValueError(f"hypothesis {h.kind} cites unknown evidence {e}")
        # action hashes must be exactly reproducible by the policy/executor
        seen = set()
        for a in self.proposed_actions:
            expected = action_hash(action=a.action, scope=a.scope, params=a.params,
                                   incident_id=self.incident_id, incident_version=self.incident_version,
                                   evidence_version=self.evidence_version)
            if a.action_hash != expected:
                raise ValueError(f"action_hash of {a.action} does not match canonical hash")
            if a.action_hash in seen:
                raise ValueError("duplicate proposed action")
            seen.add(a.action_hash)
        by_hash = {a.action_hash: a for a in self.proposed_actions}
        for i, r in enumerate(self.ranked_actions, 1):
            if r.rank != i:
                raise ValueError("ranked_actions must be numbered 1, 2, 3 in order")
            if r.action_hash not in by_hash or by_hash[r.action_hash].action != r.action:
                raise ValueError(f"ranked action {r.action} is not one of the proposed actions")
            for e in r.evidence_ids:
                if e not in known:
                    raise ValueError(f"ranked action {r.action} cites unknown evidence {e}")
            for e in [*r.value.evidence_ids, *(d.evidence_id for d in r.value.drivers if d.evidence_id)]:
                if e not in known:
                    raise ValueError(f"value of {r.action} cites unknown evidence {e}")
        if self.case_value is not None:
            for e in [*self.case_value.evidence_ids, *(d.evidence_id for d in self.case_value.drivers if d.evidence_id)]:
                if e not in known:
                    raise ValueError(f"case value cites unknown evidence {e}")
        open_h = [h for h in self.hypotheses if h.status != HypothesisStatus.ELIMINATED.value]
        open_families = families_of(h.kind for h in open_h)
        actions = {a.action for a in self.proposed_actions}
        # no asset-mutating proposal while the cause is ambiguous
        if len(open_h) > 1 and actions & MUTATING_ACTIONS:
            raise ValueError("an asset-mutating action cannot be proposed while several hypotheses are open")
        # repairing real grid data hides the event (report 1.2): never while a grid cause is open
        if "grid" in open_families and actions & DATA_REPAIR_ACTIONS:
            raise ValueError("a data-repair action cannot be proposed while a grid hypothesis is open")
        # 2.4.0: nor while the customer's own equipment may have really failed (the readings are then true)
        if "asset" in open_families and actions & DATA_REPAIR_ACTIONS:
            raise ValueError("a data-repair action cannot be proposed while an asset hypothesis is open")
        # rival families must be explained; ambiguity inside one family needs no escalation
        # 2.6.0: a weighed closure (one meter/data fault above the calibrated threshold) settles the rivalry
        if len(open_families) > 1 and self.escalation_reason == EscalationReason.NONE.value and not self.weighed:
            raise ValueError("several open hypothesis families require an escalation_reason")
        if self.status == ProposalStatus.UNRESOLVED.value and self.escalation_reason == EscalationReason.NONE.value:
            raise ValueError("an unresolved proposal must say why")
        # "do nothing" is legitimate only for a normal verdict or one supported benign cause
        if not self.proposed_actions:
            benign_only = (len(open_h) == 1 and open_families == {"benign"}
                           and open_h[0].status == HypothesisStatus.SUPPORTED.value)
            if self.verdict_label != VerdictLabel.NORMAL.value and not benign_only:
                raise ValueError("no action is allowed only for a normal verdict or one supported benign cause")
        return self


def build_action(*, action: ActionType | str, scope: ActionScope, params: dict[str, Any] | None,
                 rationale: str, expires_at, incident_id: str, incident_version: int,
                 evidence_version: str) -> ProposedAction:
    """Helper that computes the canonical hash for you (use it, don't hash by hand)."""
    params = params or {}
    action_value = action.value if isinstance(action, ActionType) else action
    return ProposedAction(
        action=action_value, scope=scope, params=params, rationale=rationale, expires_at=expires_at,
        action_hash=action_hash(action=action_value, scope=scope, params=params, incident_id=incident_id,
                                incident_version=incident_version, evidence_version=evidence_version),
    )
