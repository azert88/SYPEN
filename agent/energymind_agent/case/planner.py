"""Deterministic investigation planner: the production path, the LLM's fallback and the measuring stick.

Chooses the next check by EXPECTED separation: the still-open hypotheses it could separate, times the share of runs
in which it gave a definite answer on real data (configs/check_power.yaml); a check that never decides is skipped. It only ever picks from the checks the
instrumentation supports, never repeats a check, and stops as soon as nothing useful is left (plan section 4).
"""
from __future__ import annotations

from collections.abc import Iterable

import energymind_contracts as c
from energymind_contracts import HYPOTHESIS_FAMILY

from .catalog import CHECK_POWER, CHECKS, CheckSpec, base_channel
from .hypotheses import open_hypotheses


def _separable(spec: CheckSpec, open_kinds: set[str], eliminated: set[str], channels: Iterable[str],
               prior: set[str], *, live: list[c.Hypothesis] | None = None,
               eliminations_only: bool = False) -> set[str]:
    """Open hypotheses this check could still support or eliminate, ignoring outcomes that already contradict
    what is known (an outcome that would support a hypothesis we eliminated cannot happen)."""
    if spec.requires and spec.requires not in prior:
        return set()
    bases = {base_channel(ch) for ch in channels}
    if spec.channels is not None and not (bases & spec.channels):
        return set()
    out: set[str] = set()
    for effect in spec.effects.values():
        if effect.supports & eliminated:
            continue
        if effect.supports and not (effect.supports & open_kinds):
            continue  # this outcome would confirm a cause nobody suspects: it cannot happen, so it separates nothing
        if effect.requires and effect.requires not in prior:
            continue
        if effect.channels is not None and not (bases & effect.channels):
            continue
        here = open_kinds   # an effect limited to channels acts only on causes of those channels (as in hypotheses)
        if live is not None and effect.channels is not None:
            here = {h.kind for h in live if not h.channel or base_channel(h.channel) in effect.channels}
        if not eliminations_only:
            out |= effect.supports & here
        for k in effect.eliminates & here:
            if spec.lineage == "independent" or effect.exception or HYPOTHESIS_FAMILY[k] == spec.home_family:
                out.add(k)
    return out


def could_rule_out(hyps: list[c.Hypothesis], supported_checks: Iterable[str], used: set[str], *,
                   channels: Iterable[str], prior_outcomes: Iterable[str] = ()) -> bool:
    """True if an unused, runnable check has an outcome that would RULE OUT an open cause. When the budget ends and
    this is False, the investigation did not stop for lack of budget: what remained could only support a cause."""
    live = open_hypotheses(hyps)
    open_kinds, eliminated, prior = {h.kind for h in live}, {h.kind for h in hyps if h.status == "eliminated"},         set(prior_outcomes)
    return any(_separable(CHECKS[cid], open_kinds, eliminated, channels, prior, live=live, eliminations_only=True)
               for cid in supported_checks if cid in CHECKS and cid not in used)


def _stop(reason: str) -> c.PlannerDecision:
    return c.PlannerDecision(next_step="stop", check_id=None, simulation_template_id=None,
                             target_hypotheses=[], reason=reason[:400])


def candidate_checks(hyps: list[c.Hypothesis], supported_checks: Iterable[str], used: set[str], *,
                     channels: Iterable[str], missing: Iterable[str] = (), need_independent_source: bool = False,
                     prior_outcomes: Iterable[str] = ()) -> list[tuple[str, set[str]]]:
    """Checks worth running now, best first, each with the open hypotheses it could separate."""
    live = open_hypotheses(hyps)
    open_kinds = {h.kind for h in live}
    eliminated = {h.kind for h in hyps if h.status == "eliminated"}
    prior = set(prior_outcomes)
    missing = set(missing)
    scored = []
    for check_id in supported_checks:
        spec = CHECKS.get(check_id)
        if spec is None or check_id in used or (spec.when_open and not spec.when_open & open_kinds):
            continue
        sep = _separable(spec, open_kinds, eliminated, channels, prior, live=live)
        if need_independent_source and (spec.lineage != "independent" or spec.source != "meter"):
            continue
        if not sep and not need_independent_source:
            continue
        power = CHECK_POWER.get(check_id)
        if power is not None and power <= 0:
            continue                      # measured: it never gives a definite answer, it would only spend budget
        scored.append((-len(sep) * (1.0 if power is None else power), 0 if spec.lineage == "independent" else 1,
                       0 if (missing & {check_id, *spec.effects}) else 1, check_id, sep))
    scored.sort(key=lambda t: t[:4])
    return [(t[3], t[4]) for t in scored]


def plan_next(hyps: list[c.Hypothesis], supported_checks: Iterable[str], used: set[str], remaining: int, *,
              channels: Iterable[str], missing: Iterable[str] = (), need_independent_source: bool = False,
              prior_outcomes: Iterable[str] = ()) -> c.PlannerDecision:
    if remaining <= 0:
        return _stop("check budget exhausted")
    cands = candidate_checks(hyps, supported_checks, used, channels=channels, missing=missing,
                             need_independent_source=need_independent_source, prior_outcomes=prior_outcomes)
    if not cands:
        return _stop("no remaining check separates the open hypotheses" if not need_independent_source
                     else "no independent check is available")
    check_id, sep = cands[0]
    targets = sorted(sep) or sorted({h.kind for h in open_hypotheses(hyps)})[:1]
    return c.PlannerDecision(
        next_step="run_check", check_id=check_id, simulation_template_id=None,
        target_hypotheses=targets,
        reason=(f"{check_id} can separate {len(sep)} open hypothesis(es)"
                + (" and adds an independent source" if need_independent_source else ""))[:400])
