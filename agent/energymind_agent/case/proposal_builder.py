"""Deterministic construction of the Proposal. The LLM never writes this object (plan sections 3 and 4).

select_actions() is the action table of the plan; build_proposal() copies label and confidence from the verdict,
computes every action hash with the contract's canonical function, and validates the result twice (the Proposal
model itself, then proposal_violations against the request). Anything that does not validate becomes a minimal
fallback proposal rather than an exception.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

from pydantic import ValidationError

import energymind_contracts as c
from energymind_contracts import HYPOTHESIS_FAMILY, families_of

from .catalog import REASONING
from . import field_actions as FA
from .explain import render
from .hypotheses import ensure_rival_families, from_strings, open_hypotheses
from .inquiry import Inquiry, primary_of, window_ref
from .locales import load_locale
from ..infra.runtime_config import RuntimeConfig, default_config

log = logging.getLogger("energymind.proposal")
SAFE_FALLBACK = ("flag_sample", "request_inspection")   # the two always-safe actions (report Table 15)
DATA_ACTIONS = {"flag_sample", "quarantine_channel", "advisory_estimate"}


class NoSafeAction(Exception):
    """The request allows neither flag_sample nor request_inspection: nothing safe can be proposed."""


@dataclass(frozen=True)
class ActionSpec:
    action: str
    channels: list[str]
    params: dict = field(default_factory=dict)
    rationale: str = ""


@dataclass
class ActionPlan:
    actions: list[ActionSpec]
    status: str
    escalation_reason: str
    recommended_check: str | None = None
    weighed: dict | None = None        # design 2026-11-28: {cause, p, close_min} when closed on the weighed evidence


def _recommendation(live: list[c.Hypothesis]):
    kinds = {h.kind for h in live}
    return next((r for r in REASONING.recommendations if r.when_open <= kinds), None)


def _recommend(live: list[c.Hypothesis], missing) -> str | None:
    rec = _recommendation(live)
    return rec.check if rec else next(iter(missing), None)


def _weighed(label: str, belief: dict | None, answers: int, disagrees: bool, policy: dict,
             prior: dict | None = None) -> dict | None:
    """The case may close on the weighed evidence (design 2026-11-28, 5.4 and 6.1): the leader is a tabled meter/data
    fault, not a calibration kind nor falsified reporting, at or above its cause's close_min; the label says measurement; no
    disagreement; at least min_supported_answers real answers; falsified reporting below its alert level."""
    from .belief import NO_FAULT, tabled
    b = policy.get("belief") or {}
    if not belief or disagrees or label != "measurement_problem":
        return None
    lead = max(belief, key=belief.get)
    close_min = float((b.get("close_min_by_cause") or {}).get(lead, b.get("close_min", 1.0)))   # per cause, else the default
    p = float(belief[lead])
    if lead == NO_FAULT or p < close_min or close_min >= 1.0 or answers < int(b.get("min_supported_answers", 1)):
        return None
    if c.HYPOTHESIS_FAMILY.get(lead) != "measurement" or lead == "falsified_reporting" or not tabled(lead)             or lead in REASONING.calibration_kinds:
        return None
    if float(belief.get("falsified_reporting", 0.0)) >= float(b.get("falsified_alert", 0.0)):
        return None
    # final review 2026-11-28: only causes whose closures the calibration replayed and found right may close alone,
    # and only if the answers raised the leader above the detector's own start (never on the model alone)
    if lead not in set(b.get("validated_causes") or []):
        return None
    if prior and float(prior.get(lead, 0.0)) >= p:
        return None
    return {"cause": lead, "p": round(p, 4), "close_min": close_min}


def select_actions(*, label: str, confidence: float | None, hyps: list[c.Hypothesis], sources: int, repeat_count: int,
                   novel_regime: bool | None, stop_reason: str | None, allowed: list[str], channels: list[str],
                   policy: dict, missing=(), language: str = "fr", lead_basis: str = "scored",
                   model_disagrees: bool = False, model_confirmed: bool = False, belief: dict | None = None,
                   supported_answers: int = 0, belief_prior: dict | None = None) -> ActionPlan:
    th, ut = policy["thresholds"], policy["under_trust"]
    rationale = load_locale(language)["rationale"]
    live = open_hypotheses(hyps)
    fams = families_of(h.kind for h in live)
    chans = list(channels)
    flag = ActionSpec("flag_sample", chans, {}, rationale["flag_sample"])
    inspect = ActionSpec("request_inspection", [], {}, rationale["request_inspection"])
    status, reason, no_action = "proposed", "none", False
    expected = {"measurement_problem": {"measurement"}, "physical_event": {"grid", "asset"}}.get(label)
    live_kinds = {h.kind for h in live}
    scored = confidence is not None       # None = not scored (a physics-only case): no threshold is ever reached

    weighed = _weighed(label, belief, supported_answers, model_disagrees, policy, belief_prior)
    if weighed:                    # design 2026-11-28: one meter/data fault above the calibrated threshold
        return ActionPlan([flag] if "flag_sample" in allowed else [], "proposed", "none", None, weighed)
    if model_disagrees:            # design 5.4: the check that tests the model's suspect contradicted it: a person decides
        acts, status, reason = [flag, inspect], "unresolved", "model_disagrees"
    elif fams == {"benign"}:
        if len(live) == 1 and live[0].status == "supported":
            acts, no_action = [], True
        else:
            acts = [flag]
    elif len(fams) != 1 or fams == {"model"} or (expected and not fams <= expected):
        acts = [flag, inspect]
        status = "unresolved"
        reason = stop_reason if stop_reason in ("budget_exhausted", "deadline", "tool_failure") else "ambiguous_hypotheses"
    elif label == "unresolved":
        acts, reason = [flag, inspect], "low_confidence"
    elif fams in ({"grid"}, {"asset"}) or "falsified_reporting" in live_kinds:     # a real event: a person decides
        acts, reason = [flag, inspect], "human_only_action"
    elif model_confirmed or lead_basis == "model_confirmed":     # a check confirmed the model's suspect (any basis)
        # design 5.4: one measurement family left and a check confirmed the model's suspect: the reversible flag, no
        # person (the policy's over-trust and novel-regime guards would send any data repair to one)
        acts = [flag]
    else:  # measurement family only
        if scored and confidence >= th["auto_quarantine_min"]:
            if sources >= policy["over_trust"]["min_evidence_sources"]:
                acts = [ActionSpec("quarantine_channel", chans, {}, rationale["quarantine_channel"])]
                if len(live) == 1 and live[0].kind in REASONING.calibration_kinds:
                    acts.append(ActionSpec("recalibrate_meter", chans, {}, rationale["recalibrate_meter"]))
                    reason = "human_only_action"
            else:
                acts = [flag, ActionSpec("advisory_estimate", chans, {}, rationale["advisory_estimate"])]
                reason = "single_source_evidence"
        elif scored and confidence >= th["advisory_min"]:
            acts = [ActionSpec("advisory_estimate", chans, {}, rationale["advisory_estimate"]), flag]
        else:
            acts = [flag]

    if label == "unresolved" and reason == "none":
        reason = "low_confidence"  # the detector abstained: the contract requires an escalation reason

    if repeat_count >= ut["repeat_count"] and scored and confidence <= ut["max_conf"] and not no_action:
        if all(a.action != "request_inspection" for a in acts):
            acts = [*acts, inspect]
        if reason == "none":
            reason = "repeated_low_confidence"

    kept = [a for a in acts if a.action in allowed]
    if len(kept) != len(acts):
        kept = [a for a in kept if a.action != "recalibrate_meter"
                or any(k.action == "quarantine_channel" for k in kept)]
        for extra in (inspect, flag):
            if extra.action in allowed and all(k.action != extra.action for k in kept):
                kept.append(extra)
        if reason == "none":
            reason = "human_only_action"
    if not kept and not no_action:
        raise NoSafeAction("neither flag_sample nor request_inspection is allowed by the policy")
    return ActionPlan(kept, status, reason, _recommend(live, missing) if status == "unresolved" or reason in (
        "human_only_action", "low_confidence") else None)


def _inspection_code(live: list[c.Hypothesis], reason: str) -> str:
    rec = _recommendation(live)
    return rec.inspection_reason if rec else reason


def _make_actions(inq: Inquiry, plan_actions: list[ActionSpec], policy: dict, now: datetime, reason: str,
                  allowed: list[str], language: str) -> list[c.ProposedAction]:
    req, inc, v = inq.request, inq.request.incident, inq.primary
    live = open_hypotheses(inq.hyps)
    out: list[c.ProposedAction] = []
    for spec in plan_actions:
        params = dict(spec.params)
        if spec.action == "request_inspection":
            params["reason_code"] = _inspection_code(live, reason)
        if spec.action in DATA_ACTIONS:      # the effect applies to this window only (quality ledger)
            params.update(window_start=v.start.isoformat(), window_end=v.end.isoformat())
        out.append(c.build_action(
            action=spec.action, scope=c.ActionScope(node_id=v.node_id, channels=spec.channels), params=params,
            rationale=spec.rationale, expires_at=now + timedelta(minutes=policy["actions"][spec.action]["expiry_min"]),
            incident_id=inc.incident_id, incident_version=inc.incident_version, evidence_version=inc.evidence_version))
    if "flag_sample" in allowed:  # every other node of the incident gets its own reversible flag
        for other in inc.verdicts[1:]:
            out.append(c.build_action(
                action="flag_sample", scope=c.ActionScope(node_id=other.node_id, channels=other.channels),
                params={"window_start": other.start.isoformat(), "window_end": other.end.isoformat()},
                rationale=load_locale(language)["rationale"]["flag_sample"],
                expires_at=now + timedelta(minutes=policy["actions"]["flag_sample"]["expiry_min"]),
                incident_id=inc.incident_id, incident_version=inc.incident_version,
                evidence_version=inc.evidence_version))
    return out


def _unique(xs) -> list[str]:
    return list(dict.fromkeys(xs))


def _field_picks(inq: Inquiry, policy: dict, allowed: list[str], cfg: RuntimeConfig) -> list[FA.Pick]:
    """The field actions the evidence supports. A defect in this layer never stops an investigation: the proposal is
    then built without field actions, and the defect is logged."""
    try:
        return [p for p in FA.select(FA.ACTIONS, FA.facts_of(inq, cfg.investigation.data_step_minutes), inq.hyps)
                if p.action in allowed and p.action in policy["actions"]]
    except Exception:  # noqa: BLE001
        log.exception("field action selection failed: proposing without field actions")
        return []


def _ranking(actions, picks, inq: Inquiry, policy: dict, now: datetime, language: str, cfg: RuntimeConfig) -> FA.Ranking:
    try:
        return FA.rank(FA.ACTIONS, actions, picks, inq, policy, now=now, language=language,
                       step_minutes=cfg.investigation.data_step_minutes, rel_tol=cfg.claims.rel_tol)
    except Exception:  # noqa: BLE001 - the values are an addition to the proposal, never a reason to lose it
        log.exception("ranking the actions failed: proposing without values")
        return FA.Ranking()


def build_proposal(inq: Inquiry, policy: dict, now: datetime, *, trace_id: str, proposal_id: str,
                   language: str = "fr", explanation: c.Explanation | None = None,
                   config: RuntimeConfig | None = None) -> c.Proposal:
    cfg = config or default_config()
    req, inc, v = inq.request, inq.request.incident, inq.primary
    try:
        plan = select_actions(
            label=v.label, confidence=v.confidence, hyps=inq.hyps, sources=inq.sources,
            repeat_count=inq.repeat_count, novel_regime=v.verdict.novel_regime if v.verdict else None, stop_reason=inq.stop_reason,
            allowed=[str(a) for a in req.constraints.allowed_actions], channels=v.channels, policy=policy,
            missing=inq.missing, language=language, lead_basis=inq.lead_basis, model_disagrees=inq.model_disagrees,
            model_confirmed=inq.model_confirmed, belief=inq.belief, supported_answers=inq.supported_answers,
            belief_prior=inq.belief_prior)
        allowed = [str(a) for a in req.constraints.allowed_actions]
        rationale = load_locale(language)["rationale"]
        # the field actions the evidence supports (configs/actions.yaml): picked from evidence, never from text
        picks = _field_picks(inq, policy, allowed, cfg)
        plan.actions = [*plan.actions, *(ActionSpec(p.action, [], {"cause": p.cause}, rationale[p.action])
                                         for p in picks)]
        refs = [e for h in inq.hyps for e in (*h.supporting_evidence_ids, *h.contradicting_evidence_ids)]
        actions = _make_actions(inq, plan.actions, policy, now, plan.escalation_reason, allowed, language)
        ranking = _ranking(actions, picks, inq, policy, now, language, cfg)
        proposal = c.Proposal(
            proposal_id=proposal_id, incident_id=inc.incident_id, incident_version=inc.incident_version,
            evidence_version=inc.evidence_version, verdict_label=v.label,
            confidence=v.confidence if v.confidence is not None else 0.0,   # a policy floor, never displayed
            confidence_components=v.verdict.confidence_components if v.verdict else None,
            hypotheses=inq.hyps, checks_run=inq.checks_run,
            retrieved_case_ids=inq.retrieved_case_ids,
            affected_assets=[f"{v.node_id}/meter/{ch}" for ch in v.channels] or [f"{v.node_id}/meter"],
            evidence_ids=_unique([*inq.evidence_ids, *refs]), contradiction_ids=inq.contradiction_ids,
            missing=_unique([*inq.missing, *inq.data_gaps]),
            proposed_actions=actions, ranked_actions=ranking.ranked, case_value=ranking.case_value,
            recommended_check=plan.recommended_check, escalation_reason=plan.escalation_reason, weighed=plan.weighed,
            explanation=explanation or render(inq, language, rel_tol=cfg.claims.rel_tol), status=plan.status,
            agent_version=cfg.identity.agent_version, workflow_version=cfg.identity.workflow_version,
            trace_id=trace_id, created_at=now)
        if not c.proposal_violations(proposal, req):
            return proposal
    except (ValidationError, ValueError) as exc:  # never let a construction defect reach the policy
        if isinstance(exc, NoSafeAction):
            raise
    return fallback_proposal(req, "tool_failure", policy, now, trace_id=trace_id, proposal_id=proposal_id,
                             language=language, config=cfg, lead_basis=inq.lead_basis)


def fallback_proposal(req: c.InvestigationRequest, reason: str, policy: dict, now: datetime, *, trace_id: str,
                      proposal_id: str, language: str = "fr", config: RuntimeConfig | None = None,
                      lead_basis: str = "scored", hyps: list[c.Hypothesis] | None = None,
                      evidence_ids: list[str] | None = None, done: Inquiry | None = None) -> c.Proposal:
    """Minimal, always-valid proposal: flag the readings and ask for an inspection. Used when the investigation
    cannot finish (deadline, failures) or when construction would otherwise break a contract rule."""
    inc, v = req.incident, primary_of(req.incident)
    allowed = [str(a) for a in req.constraints.allowed_actions]
    safe = [a for a in SAFE_FALLBACK if a in allowed]
    if not safe:
        raise NoSafeAction("neither flag_sample nor request_inspection is allowed by the policy")
    # the causes the investigation already built (rival families, the house's own equipment, evidence applied) when
    # there are any; else the verdict's, with the rival families added
    hyps = hyps or from_strings(ensure_rival_families(list(v.verdict.hypotheses) if v.verdict else [], v.channels,
                                                      per_phase=False))
    refs = [e for h in hyps for e in (*h.supporting_evidence_ids, *h.contradicting_evidence_ids)]
    evidence = _unique([*v.evidence_ids, *(evidence_ids or []), *refs]) or [window_ref(v)]
    inq = Inquiry(request=req, hyps=hyps, evidence_ids=evidence, missing=list(v.missing), stop_reason=reason,
                  lead_basis=lead_basis)
    if done is not None:        # the work already done is reported, even though the agent could not conclude
        inq = replace(done, hyps=hyps, evidence_ids=evidence, stop_reason=reason, lead_basis=lead_basis)
    cfg = config or default_config()
    rationale = load_locale(language)["rationale"]
    specs = [ActionSpec(a, v.channels if a == "flag_sample" else [], {}, rationale[a]) for a in safe]
    return c.Proposal(
        proposal_id=proposal_id, incident_id=inc.incident_id, incident_version=inc.incident_version,
        evidence_version=inc.evidence_version, verdict_label=v.label,
        confidence=v.confidence if v.confidence is not None else 0.0,   # a policy floor, never displayed
        confidence_components=v.verdict.confidence_components if v.verdict else None, hypotheses=hyps, checks_run=inq.checks_run,
        affected_assets=[f"{v.node_id}/meter/{ch}" for ch in v.channels] or [f"{v.node_id}/meter"],
        evidence_ids=evidence, missing=list(v.missing),
        proposed_actions=_make_actions(inq, specs, policy, now, reason, allowed, language),
        escalation_reason=reason, explanation=render(inq, language, rel_tol=cfg.claims.rel_tol), status="fallback",
        agent_version=cfg.identity.agent_version, workflow_version=cfg.identity.workflow_version,
        trace_id=trace_id, created_at=now)


__all__ = ["ActionPlan", "ActionSpec", "NoSafeAction", "build_proposal", "fallback_proposal", "select_actions",
           "HYPOTHESIS_FAMILY"]
