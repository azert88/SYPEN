"""Hypothesis bookkeeping: initial causes, evidence-driven updates, independent-source counting.

Rule 0: the detector's label never eliminates anything. Elimination needs evidence (plan section 4).
"""
from __future__ import annotations

from collections.abc import Iterable

import energymind_contracts as c
from energymind_contracts import HYPOTHESIS_FAMILY, families_of, kind_of

from .catalog import BENIGN, CHECKS, LAWS, POWER_CHANNELS, REASONING, V_CHANNELS, base_channel


def default_hypotheses(channels: Iterable[str], *, per_phase: bool) -> list[str]:
    """Causes worth considering for the affected channels (configs/reasoning.yaml). Independent of the detector's label."""
    d = REASONING.default_hypotheses
    bases = {base_channel(ch) for ch in channels}
    out: list[str] = []
    if bases & V_CHANNELS:
        out += list(d["voltage"])
        out += [f"{k}:v" for k in d["voltage_measurement"]]
    power = sorted(bases & POWER_CHANNELS)
    sets = REASONING.channel_sets
    if bases & sets.get("battery", frozenset()):
        out += list(d.get("asset_battery", ()))
    if bases & sets.get("pv", frozenset()):
        out += list(d.get("asset_pv", ()))
    for ch in sorted(bases & (sets.get("battery", frozenset()) | sets.get("pv", frozenset()))):
        out += [f"{k}:{ch}" for k in d.get("equipment_measurement", ())]      # its sensor may be the one that lies
    if power:
        out += list(d["power"]) + list(d.get("grid_loading", ()))
        if per_phase:
            out += list(d["power_per_phase"])
        for ch in power:
            out += [f"{k}:{ch}" for k in d["power_measurement"]]
    return list(dict.fromkeys(out))


def ensure_rival_families(hypotheses: list[str], channels: Iterable[str], *, per_phase: bool) -> list[str]:
    """If the verdict omits a rival family (grid, measurement or benign), add that family's defaults."""
    have = families_of(hypotheses) if hypotheses else set()
    out = list(hypotheses)
    for h in default_hypotheses(channels, per_phase=per_phase):
        fam = HYPOTHESIS_FAMILY[kind_of(h)]
        if fam not in have and h not in out:
            out.append(h)
    # A coordinated falsification satisfies every physical relation by construction, so the detector's physics can
    # never exclude it: it stays a candidate on power channels whatever the detector names (report 4.3).
    for ch in sorted({base_channel(x) for x in channels} & POWER_CHANNELS):
        for kind in REASONING.default_hypotheses["always_on_power"]:
            if f"{kind}:{ch}" not in out and kind not in out:
                out.append(f"{kind}:{ch}")
    return out


def from_strings(strings: Iterable[str]) -> list[c.Hypothesis]:
    out = []
    for s in strings:
        kind, _, channel = s.partition(":")
        out.append(c.Hypothesis(kind=kind, channel=channel or None, status="open"))
    return out


def open_hypotheses(hyps: Iterable[c.Hypothesis]) -> list[c.Hypothesis]:
    return [h for h in hyps if h.status != "eliminated"]


def open_families(hyps: Iterable[c.Hypothesis]) -> set[str]:
    return families_of(h.kind for h in open_hypotheses(hyps))


def _channel_ok(restrict: frozenset[str] | None, suspect: Iterable[str]) -> bool:
    return restrict is None or bool({base_channel(s) for s in suspect} & restrict)


def _eliminate(h: c.Hypothesis, evidence_id: str) -> c.Hypothesis:
    if h.status == "eliminated":
        return h
    return h.model_copy(update={"status": "eliminated",
                                "contradicting_evidence_ids": [*h.contradicting_evidence_ids, evidence_id]})


def _support(h: c.Hypothesis, evidence_id: str) -> c.Hypothesis:
    if h.status == "eliminated":
        return h
    return h.model_copy(update={"status": "supported",
                                "supporting_evidence_ids": [*h.supporting_evidence_ids, evidence_id]})


def update_hypotheses(hyps: list[c.Hypothesis], result: c.CheckResult, suspect_meter: str,
                      suspect_channels: Iterable[str], prior_outcomes: Iterable[str] = (),
                      inferred_meters: Iterable[str] = (), supports_only: bool = False) -> list[c.Hypothesis]:
    """Apply one check result. Unsupported, unknown or unauthorised effects change nothing. `supports_only`: a result
    obtained through a weaker fallback (law_catalog) may support a cause, never rule one out."""
    if not result.check.supported:
        return hyps
    spec = CHECKS.get(result.request_check_id) or LAWS.get(result.request_check_id)
    effect = spec.effects.get(result.outcome) if spec else None
    if effect is None or not _channel_ok(effect.channels, suspect_channels):
        return hyps
    if effect.requires and effect.requires not in set(prior_outcomes):
        return hyps
    # evidence that rests only on unverified (inferred) grid edges is not independent: it never rules out
    excluded = {suspect_meter, *inferred_meters}
    independent = spec.lineage == "independent" and any(
        tok.startswith("meter:") and tok not in excluded for tok in result.source_lineage)
    out = []
    for h in hyps:
        if h.channel and effect.channels is not None and base_channel(h.channel) not in effect.channels:
            out.append(h)          # a voltage law says nothing about a power-sensor cause (review 2026-11-11)
        elif h.kind in effect.eliminates and not supports_only:
            allowed = independent or effect.exception or HYPOTHESIS_FAMILY[h.kind] == spec.home_family
            out.append(_eliminate(h, result.evidence_id) if allowed else h)
        elif h.kind in effect.supports:
            out.append(_support(h, result.evidence_id))
        else:
            out.append(h)
    return out


def apply_physics_evidence(hyps: list[c.Hypothesis], checks: Iterable[c.PhysicsCheckV1], evidence_id: str,
                           channels: Iterable[str]) -> list[c.Hypothesis]:
    """A physical relation the detector evaluated on the suspect's OWN meter and found VIOLATED supports the sensor
    causes its law supports (L1 in reasoning.yaml): it rules nothing out. Review 2026-11-11: it used to eliminate every
    grid and benign cause on one source, never studied on real data (L1/L2 not evaluable there), while 15-min means of
    V*I can break the relation during a real load change. Passing or unsupported relations change nothing."""
    if not any(ch.supported and ch.passed is False for ch in checks):
        return hyps
    supports = LAWS["L1_meter_consistency"].effects["violated"].supports
    chans = {base_channel(ch) for ch in channels}
    return [_support(h, evidence_id) if h.kind in supports and (not h.channel or base_channel(h.channel) in chans)
            else h for h in hyps]


def apply_symptoms(hyps: list[c.Hypothesis], findings, evidence_id: str) -> list[c.Hypothesis]:
    """The symptom screen (contract 2.4.0): each finding SUPPORTS the causes reasoning.yaml `symptoms` names for it,
    never rules one out (the suspect's own meter). A cause tied to a channel is supported only by a symptom on it."""
    out = list(hyps)
    for f in findings:
        kinds = REASONING.symptoms.get(f"{f.finding}:{f.channel}", frozenset()) | \
            REASONING.symptoms.get(f"{f.finding}:*", frozenset())
        out = [_support(h, evidence_id) if h.kind in kinds and (not h.channel or base_channel(h.channel) == f.channel)
               else h for h in out]
    return out


def equipment_causes(hyps: list[c.Hypothesis], node_channels) -> tuple[list[c.Hypothesis], list[str]]:
    """Causes of the customer's equipment the node's meter shows (reasoning.yaml `equipment`), added open."""
    have = {h.kind for h in hyps}
    added = [k for ch, kinds in sorted(REASONING.equipment.items()) if ch in set(node_channels)
             for k in sorted(kinds) if k not in have]
    added = list(dict.fromkeys(added))
    return [*hyps, *(c.Hypothesis(kind=k, status="open") for k in added)], added


def count_independent_sources(records: Iterable[c.EvidenceRecord], *, suspect_meter: str,
                              inferred_meters: Iterable[str] = ()) -> int:
    """Distinct meters OTHER than the suspect behind the evidence (report 8.3: "two independent sources").

    The suspect meter never vouches for itself (decision 2026-11-07). Windows, simulations and cases are not sources;
    meters behind one declared gateway count once, and a meter behind the suspect's own gateway is not independent of
    it; repeated residuals from one meter count once."""
    gateway_of: dict[str, str] = {}
    meters: set[str] = set()
    for r in records:
        gws = [t for t in r.source_lineage if t.startswith("gateway:")]
        for t in r.source_lineage:
            if t.startswith("meter:"):
                meters.add(t)
                if gws:
                    gateway_of[t] = gws[0]
    suspect_path = gateway_of.get(suspect_meter, suspect_meter)
    meters -= set(inferred_meters)
    return len({gateway_of.get(m, m) for m in meters} - {suspect_meter, suspect_path})


__all__ = ["BENIGN", "V_CHANNELS", "apply_physics_evidence", "apply_symptoms", "count_independent_sources",
           "default_hypotheses", "equipment_causes",
           "ensure_rival_families", "from_strings", "open_families", "open_hypotheses", "update_hypotheses"]
