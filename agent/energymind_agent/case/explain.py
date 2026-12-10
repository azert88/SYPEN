"""Deterministic explanation template. Always available; the LLM may only improve wording, never facts.

Physics first, model second (plan 7.3): this text states what was checked, what was ruled out and on which evidence,
what remains, and what could not be evaluated. A check that was not evaluated is never described as passed.
"""
from __future__ import annotations

import energymind_contracts as c

from .claim_checker import check_text
from .inquiry import Inquiry, own_physics_lead
from .locales import load_locale

def _why(note: str, t: dict) -> str:
    """The check's own reason for not deciding, without its internal gate figure (not a fact to cite)."""
    return note.split(" (")[0].strip() or t["unsupported_why"]


def _name(h: c.Hypothesis) -> str:
    return f"{h.kind}:{h.channel}" if h.channel else h.kind


def _pct(x: float) -> str:
    return f"{x * 100:.1f}".rstrip("0").rstrip(".") + " %"


def render(inq: Inquiry, language: str = "fr", *, rel_tol: float | None = None) -> c.Explanation:
    loc = load_locale(language)
    t = {**loc["template"], "labels": loc["labels"]}
    v = inq.primary
    lines: list[str] = []
    lead = own_physics_lead(inq.request.incident, v.node_id)   # this house's own lead, never another house's
    if lead is not None:        # opened by a broken physical law (alone, or together with a detector verdict)
        lines.append(t["opened_physics"].format(laws=", ".join(lead.violated_laws) or "-",
                                                eid=lead.law_evidence_id or inq.law_evidence_id or "-"))
    elif inq.lead_basis == "model_only":
        lines.append(t["opened_model_only"])
    if v.scored:
        lines.append(t["verdict"].format(label=t["labels"][v.label], conf=_pct(v.confidence)))
        allowed = [v.confidence]
    else:   # a physics-only case has no detector confidence: none is printed and none is allowed as a number
        lines.append(t["verdict_unscored"])
        allowed = []
    claims = []
    for r in inq.results:
        if not r.check.supported:
            lines.append(t["unsupported"].format(check=r.request_check_id, why=_why(r.check.note, t)))
            continue
        obs = t["obs"].format(v=r.check.observed) if r.check.observed is not None else ""
        lines.append(t["check"].format(check=r.request_check_id, outcome=r.outcome, eid=r.evidence_id, obs=obs))
        cited = ([c.CitedValue(name="observed", value=r.check.observed, unit="")]
                 if r.check.observed is not None else [])
        if r.check.observed is not None:
            allowed.append(r.check.observed)
        claims.append(c.Claim(claim=f"{r.request_check_id}: {r.outcome}"[:300], evidence_id=r.evidence_id, values=cited))
    status_word = loc["labels"].get("law_status", {})
    for x in inq.law_results:
        if x.status == "not_applicable":
            continue
        ch = x.check
        unit = f" {ch.unit}" if ch.unit and ch.unit != "1" else ""
        g = lambda v: "-" if v is None else f"{v:g}"        # noqa: E731 - a law the physics could not size (nan on the wire)
        if ch.observed is None and ch.expected_lo is None and ch.expected_hi is None:
            lines.append(t["law_unsized"].format(law=x.law_id, status=status_word.get(x.status, x.status),
                                                 eid=inq.law_evidence_id))
        else:
            lines.append(t["law"].format(law=x.law_id, status=status_word.get(x.status, x.status),
                                         eid=inq.law_evidence_id, obs=g(ch.observed), lo=g(ch.expected_lo),
                                         hi=g(ch.expected_hi), unit=unit))
        allowed += [v for v in (ch.observed, ch.expected_lo, ch.expected_hi) if v is not None]
        claims.append(c.Claim(claim=f"{x.law_id}: {x.status}"[:300], evidence_id=inq.law_evidence_id,
                              values=[c.CitedValue(name="observed", value=ch.observed, unit=ch.unit or "")]
                              if ch.observed is not None else []))
    na = [x.law_id for x in inq.law_results if x.status == "not_applicable"]
    if na:
        lines.append(t["law_na"].format(items=", ".join(na)))
    for sim in inq.simulations:
        fit = sim.fit_residual if sim.fit_residual == sim.fit_residual and sim.fit_residual != float("inf") else None
        if fit is not None:
            allowed.append(fit)
            lines.append(t["simulation"].format(template=sim.solver_status.split(":")[0], hypothesis=sim.hypothesis,
                                                res=fit, status=sim.solver_status, eid=sim.evidence_id))
    for ch in v.physics_checks:
        if not ch.supported:
            lines.append(t["unsupported"].format(check=ch.check_id, why=_why(ch.note, t)))
    a = inq.attribution
    if a and a["items"]:
        method = a["method"] or t["labels"]["method_unknown"]
        lines.append(t["attribution"].format(method=method, items=", ".join(f"{f} ({x:+g})" for f, x in a["items"])))
        allowed += [x for _, x in a["items"]] + [abs(x) for _, x in a["items"]]
    out = [h for h in inq.hyps if h.status == "eliminated"]
    live = [h for h in inq.hyps if h.status != "eliminated"]
    if out:
        lines.append(t["ruled_out"].format(items="; ".join(
            t["ev"].format(kind=_name(h), ids=", ".join(h.contradicting_evidence_ids)) for h in out)))
    if len(live) == 1 and live[0].kind.startswith("benign") and live[0].status == "supported":
        lines.append(t["no_action"])
    if live:
        lines.append(t["remaining"].format(items=", ".join(_name(h) for h in live)))
    if inq.missing:
        lines.append(t["missing"].format(items=", ".join(inq.missing)))
    if inq.stop_reason:
        lines.append(t["stop"].format(reason=(t.get("stop_reasons") or {}).get(inq.stop_reason, inq.stop_reason)))
    text = "\n".join(lines)[:2000]
    ok = not check_text(text, allowed, rel_tol=rel_tol)
    return c.Explanation(text=text, language=language, claims=claims, generator="template",
                         claim_check="passed" if ok else "failed")
