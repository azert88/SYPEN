"""Cross-object checks: a Proposal must be coherent with the request that produced it.

Run by the agent before publishing AND by the policy gateway on receipt (defence in depth).
"""
from __future__ import annotations

from .common import VerdictLabel
from .investigation import InvestigationRequest
from .proposal import Proposal


def proposal_violations(proposal: Proposal, request: InvestigationRequest) -> list[str]:
    errors: list[str] = []
    inc = request.incident
    if proposal.incident_id != inc.incident_id:
        errors.append("incident_id differs from request")
    if proposal.incident_version != inc.incident_version:
        errors.append("STALE: incident_version differs from request")
    if proposal.evidence_version != inc.evidence_version:
        errors.append("evidence_version differs from request")

    if inc.verdicts:
        primary = inc.verdicts[0]
        label, confidence, components = primary.label, primary.confidence, primary.confidence_components
    else:     # 2.5.0: a case a physics lead opened has no verdict: "unresolved", the 0.0 policy floor, no components
        label, confidence, components = VerdictLabel.UNRESOLVED.value, 0.0, None
    if proposal.verdict_label != label:
        errors.append("verdict_label was changed by the agent")
    if abs(proposal.confidence - confidence) > 1e-9:
        errors.append("confidence was changed by the agent (must be copied)")

    if proposal.confidence_components != components:
        errors.append("confidence_components were changed by the agent (must be copied)")

    allowed = set(request.constraints.allowed_actions)
    for a in proposal.proposed_actions:
        if a.action not in allowed:
            errors.append(f"action {a.action} not allowed by policy {request.constraints.policy_version}")
        if a.scope.node_id not in inc.node_ids:
            errors.append(f"action {a.action} targets {a.scope.node_id}, outside incident scope")

    if len(proposal.checks_run) > request.constraints.max_checks:
        errors.append("check budget exceeded")

    if label == VerdictLabel.UNRESOLVED.value and proposal.escalation_reason == "none":
        errors.append("unresolved verdict proposed without escalation")
    return errors
