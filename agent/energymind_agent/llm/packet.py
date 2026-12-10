"""The only thing that ever leaves the machine towards the LLM: a reduced, aliased evidence packet (plan D8).

No real asset id (aliased N1, N2...), no timestamp (time-of-day band only), no incident id, no scope, no meter lineage,
no raw series. Past-case text is truncated and labelled untrusted. The packet also states exactly which numbers the
LLM's text may contain, so the claim checker can verify the answer against it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import energymind_contracts as c

from ..case.inquiry import Inquiry

SUMMARY_MAX = 200


@dataclass
class Packet:
    text: str
    aliases: dict[str, str]                       # alias -> real asset id (stays local)
    numbers: list[float]
    evidence_values: dict[str, list[float]]
    case_ids: set[str] = field(default_factory=set)


def _band(hour: int) -> str:
    if hour < 5 or hour >= 22:
        return "night"
    return "morning" if hour < 12 else "afternoon" if hour < 17 else "evening"


def build_packet(inq: Inquiry, *, candidates=(), cases=()) -> Packet:
    v = inq.primary
    nodes = sorted(inq.request.incident.node_ids)
    aliases = {f"N{i}": real for i, real in enumerate(nodes, 1)}
    node_alias = next(a for a, r in aliases.items() if r == v.node_id)
    # the detector's calibrated confidence belongs to the verdict's own evidence; measured values to the checks'
    # evidence. A physics-only case has none: no confidence number is offered to the explanation.
    numbers = [v.confidence] if v.scored else []
    values = {eid: [v.confidence] for eid in v.evidence_ids} if v.scored else {}
    checks = []
    unsupported = [ch.check_id for ch in v.physics_checks if not ch.supported]
    for r in inq.results:
        if not r.check.supported:
            unsupported.append(r.request_check_id)
            continue
        item = {"check": r.request_check_id, "outcome": r.outcome, "evidence_id": r.evidence_id}
        if r.check.observed is not None:
            item["observed"] = r.check.observed
            numbers.append(r.check.observed)
            values.setdefault(r.evidence_id, []).append(r.check.observed)
        checks.append(item)
    laws, not_checkable = [], []
    for x in inq.law_results:
        if x.status == "not_applicable":
            not_checkable.append(x.law_id)
            continue
        ch = x.check
        laws.append({"law": x.law_id, "status": x.status, "evidence_id": inq.law_evidence_id, "observed": ch.observed,
                     "expected": [ch.expected_lo, ch.expected_hi], "unit": ch.unit})
        for num in (ch.observed, ch.expected_lo, ch.expected_hi):
            if num is not None:
                numbers.append(num)
                values.setdefault(inq.law_evidence_id, []).append(num)
    if inq.attribution:
        numbers += [x for _, x in inq.attribution["items"]] + [abs(x) for _, x in inq.attribution["items"]]
    live = [h for h in inq.hyps if h.status != "eliminated"]
    name = lambda h: f"{h.kind}:{h.channel}" if h.channel else h.kind  # noqa: E731
    packet = {
        "n_nodes": len(nodes), "node": node_alias,
        # `confidence` is null when the detector gave none (a physics-only case): the LLM is told there is none
        "verdict": {"label": v.label, "confidence": v.confidence if v.scored else None,
                    "channels": v.channels, "band": _band(v.end.hour)},
        "opened_by": inq.opened_by,
        "hypotheses": {"open": [name(h) for h in live if h.status == "open"],
                       "supported": [name(h) for h in live if h.status == "supported"],
                       "eliminated": [{"kind": name(h), "evidence": h.contradicting_evidence_ids}
                                      for h in inq.hyps if h.status == "eliminated"]},
        "physical_laws": laws, "laws_not_checkable": not_checkable,
        "model_behaviour": ({"not_a_physical_cause": True, "method": inq.attribution["method"],
                             "top": [{"feature": f, "contribution": x} for f, x in inq.attribution["items"]],
                             "limits": inq.attribution["limits"]} if inq.attribution else None),
        "checks_done": checks, "unsupported": sorted(set(unsupported)), "missing": inq.missing,
        "evidence_ids": inq.evidence_ids, "independent_sources": inq.sources,
        "candidates": [{"check": cid, "separates": sorted(sep)} for cid, sep in candidates],
        "cases": [{"id": h.case_id, "cause": h.verified_cause, "untrusted_summary": h.summary[:SUMMARY_MAX]}
                  for h in cases],
        "allowed_numbers": numbers, "evidence_numbers": values, "stop_reason": inq.stop_reason,
    }
    return Packet(text=json.dumps(packet, ensure_ascii=False, separators=(",", ":")), aliases=aliases, numbers=numbers,
                  evidence_values=values, case_ids={h.case_id for h in cases})


__all__ = ["Packet", "build_packet", "c"]
