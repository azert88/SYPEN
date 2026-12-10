"""Per-action policy evaluation (plan Task 8). Independent of any model; deny-by-default.

Differs from the Phase 1 `route()` on purpose: route() chooses an action for a verdict, this answers the question
actually asked ("may THIS action run?"), uses the contract's canonical hash, and never defaults a missing
evidence-source count to "many".
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import yaml

import energymind_contracts as c

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "policy.yaml"


def load_policy(path=None) -> dict:
    with open(path or DEFAULT_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _decision(req: c.PolicyRequest, pol: dict, now: datetime, outcome: str, reason: str,
              expiry_min: int | None) -> c.PolicyDecision:
    authority = {"allow": "auto", "review": "human", "deny": "none"}[outcome]
    return c.PolicyDecision(
        request_id=req.request_id, action_hash=req.action_hash, outcome=outcome, authority=authority,
        reason=reason, policy_version=pol["version"], expires_at=now + timedelta(minutes=expiry_min or 0))


def evaluate_action(req: c.PolicyRequest, pol: dict, now: datetime, *, action_override: str | None = None
                    ) -> c.PolicyDecision:
    """`action_override` lets an adapter evaluate an action string that the contract vocabulary refuses."""
    action = action_override or req.action
    table, th, ot, ut = pol["actions"], pol["thresholds"], pol["over_trust"], pol["under_trust"]
    spec = table.get(action)
    if spec is None:
        return _decision(req, pol, now, "deny", f"action {action!r} not in policy table (deny-by-default)", None)
    exp = spec["expiry_min"]
    if req.evidence_age_s > pol["max_evidence_age_s"]:
        return _decision(req, pol, now, "deny",
                         f"evidence too old ({req.evidence_age_s}s > {pol['max_evidence_age_s']}s)", exp)
    if action in pol.get("auto_dispatch", []) and not spec.get("mutates_asset"):
        return _decision(req, pol, now, "allow",
                         f"'{action}': the agent sends someone to check; a cancellable work order, no data or asset changed",
                         exp)
    if req.lead_basis in pol.get("flag_only_bases", []) and action != "flag_sample":
        return _decision(req, pol, now, "review",
                         f"'{action}' on a {req.lead_basis} case: only flagging is automatic, a human decides", exp)
    if spec.get("mutates_asset") or spec["authority"] == "human":
        return _decision(req, pol, now, "review", f"'{action}' requires human approval", exp)
    if req.confidence < spec["min_conf"]:
        return _decision(req, pol, now, "deny",
                         f"confidence {req.confidence:.2f} below {spec['min_conf']:.2f} for '{action}'", exp)
    if action == "flag_sample":
        return _decision(req, pol, now, "allow", "flag_sample: reversible, raw value kept", exp)
    if req.verdict_label != "measurement_problem":
        return _decision(req, pol, now, "review", "automatic data action only for a measurement problem", exp)
    if req.consequence_grade == "overload" and action in pol.get("consequence_review", []):
        return _decision(req, pol, now, "review", f"'{action}' during an overload of the supply path: human decides", exp)
    if req.consequence_grade is None and pol["consequence_unknown_review"] and action in pol.get("consequence_review", []):
        return _decision(req, pol, now, "review", f"'{action}' with the supply path's loading unknown: human decides", exp)
    if req.novel_regime is None or req.novel_regime:
        return _decision(req, pol, now, "review", "novel or unknown regime: human decides", exp)
    if req.confidence >= ot["high_conf"] and req.independent_evidence_sources < ot["min_evidence_sources"]:
        return _decision(req, pol, now, "review", "over-trust guard: high confidence on single-source evidence", exp)
    if req.repeat_count >= ut["repeat_count"] and req.confidence <= ut["max_conf"]:
        return _decision(req, pol, now, "review",
                         f"under-trust guard: {req.repeat_count} repeated low-confidence detections", exp)
    return _decision(req, pol, now, "allow", f"auto: confidence {req.confidence:.2f} >= {spec['min_conf']:.2f}", exp)


def validate_approval(record: c.ApprovalRecord, *, pending_hash: str, current_version: int,
                      now: datetime, accept: tuple[str, ...] = ("approved",)) -> tuple[bool, str]:
    """An approval authorises exactly one action hash, on the current incident version, until it expires.
    Evidence age is NOT re-checked here: it applies at evaluation time, and fresh evidence makes a new version.
    `accept` lists the decisions that count (an override is also a human authorisation, of its own action)."""
    if record.decision not in accept:
        return False, f"record is not an approval ({record.decision})"
    if record.action_hash != pending_hash:
        return False, "approval is bound to a different action hash"
    if record.incident_version != current_version:
        return False, f"stale approval: incident is at version {current_version}, approval for {record.incident_version}"
    if now > record.expires_at:
        return False, "approval expired"
    return True, "ok"
