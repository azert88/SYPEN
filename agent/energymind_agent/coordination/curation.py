"""From a REVIEWED outcome to a candidate case card (report 9.3 steps 1-2). A detector verdict alone never creates one.

The card is reduced (report Table 17): equipment class, verified cause, the checks that separated it, a standardised
signature, a coarse sharing scope (quarter of the year, never a timestamp) and an expiry. No house id, no operator, no
raw series. Outcomes whose source is the benchmark's simulation are refused outside benchmark mode.
"""
from __future__ import annotations

from datetime import timedelta

import energymind_contracts as c

from ..case.catalog import LAWS
from ..case.inquiry import primary_of
from .signature import build_signature


class CurationRefused(ValueError):
    pass


def _separated(proposal: c.Proposal, results: list[c.CheckResult], law_report: dict | None, cause: str) -> list[str]:
    """The checks and laws whose evidence RULED OUT a rival of the verified cause (review 2026-11-11: the card used to
    list every check that ran). A law counts only if its outcome's rule eliminates one of those rivals."""
    ruled_out = {h.kind for h in proposal.hypotheses if h.status == "eliminated" and h.kind != cause}
    ids = {e for h in proposal.hypotheses if h.kind in ruled_out for e in h.contradicting_evidence_ids}
    out = [r.request_check_id for r in results if r.check.supported and r.evidence_id in ids]
    if law_report and law_report.get("evidence_id") in ids:
        for x in law_report.get("results", []):
            effect = LAWS.get(x["law_id"]).effects.get(x["status"]) if x["law_id"] in LAWS else None
            if effect is not None and effect.eliminates & ruled_out:
                out.append(x["law_id"])
    return list(dict.fromkeys(out))


def curate(outcome: c.ReviewedOutcome, proposal: c.Proposal, state: dict, *, card_ttl_days: int,
           benchmark_mode: bool = False) -> c.CaseCandidate:
    if outcome.source == "simulated_ground_truth" and not benchmark_mode:
        raise CurationRefused("a simulated ground truth is not a reviewed outcome outside the benchmark")
    if outcome.incident_id != proposal.incident_id or outcome.incident_version != proposal.incident_version:
        raise CurationRefused("the outcome does not belong to this incident version")
    req = c.InvestigationRequest.model_validate(state["request"])
    v = primary_of(req.incident)
    results = [c.CheckResult.model_validate(x) for x in state["results"]]
    separated = _separated(proposal, results, state.get("law_report"), outcome.verified_cause)
    eq = state.get("equipment_class") or "unknown"
    quarter = (outcome.decided_at.month - 1) // 3 + 1
    return c.CaseCandidate(
        candidate_id="K-" + c.sha256_of(outcome.outcome_id)[7:19], outcome_id=outcome.outcome_id,
        equipment_class=eq, verified_cause=outcome.verified_cause, supported_checks=separated,
        proposed_scope=f"epoch:{outcome.decided_at.year}-Q{quarter}/equipment:{eq}",
        expires_at=outcome.decided_at + timedelta(days=card_ttl_days),
        origin=outcome.source if outcome.source in ("simulated_inspection", "check_confirmed", "weighed") else "reviewed",
        signature=build_signature(v, results))
