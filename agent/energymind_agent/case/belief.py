"""Weighing the evidence (design 2026-11-28): a probability per cause.

The start is the detector's own per-cause probabilities (the verdict's `window.cause_probs`), or uniform without
them. Every check and law answer then multiplies each cause by how often that answer was MEASURED under that cause
(the `observed` counts of configs/check_power.yaml and law_power.yaml, from the studies on the v3 dataset's labelled
events), with Laplace smoothing so nothing unseen becomes impossible. "Cannot tell" is an answer like any other: it
happens more under some causes. The clean-data causes and the detector's "normal" share are one state, NO_FAULT, that a
fault must beat. Hard rules come first: `restrict` drops what a measured rule eliminated; a probability never revives
it. These are estimates from small measured cells; callers show them as such.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import yaml

import energymind_contracts as c

from .catalog import CHECKS, REASONING

NO_FAULT = "no_fault"
_CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@lru_cache(maxsize=1)
def load_tables() -> dict[str, dict[str, dict[str, int]]]:
    """{check_or_law: {outcome: {cell: count}}}, cells being 'kind', 'kind:channel' or 'none:channel'."""
    out: dict = {}
    for name in ("check_power.yaml", "law_power.yaml"):
        p = _CONFIGS / name
        if p.exists():
            out.update((yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("observed") or {})
    return out


def _state(kind: str) -> str:
    return NO_FAULT if kind in REASONING.clean_data_is else kind


def _cells(table: dict) -> set[str]:
    return {cell for cells in table.values() for cell in cells}


def tabled(kind: str) -> bool:
    """The cause has at least one measured cell in some table (it may be the cause a case closes on)."""
    return any(cell == kind or cell.startswith(f"{kind}:") for t in load_tables().values() for cell in _cells(t))


def _cell(state: str, channel: str | None, cells: set[str]) -> str | None:
    if state == NO_FAULT:
        for cand in (f"none:{channel}", "none", "none:p", "none:v"):      # law tables store clean windows as "none"
            if cand in cells:
                return cand
        return None
    if channel and f"{state}:{channel}" in cells:
        return f"{state}:{channel}"
    if state in cells:
        return state
    return next((x for x in sorted(cells) if x.startswith(f"{state}:")), None)


def _likelihood(table: dict, outcome: str, cell: str, alpha: float) -> float:
    n_out = len(table) + (0 if outcome in table else 1)
    total = sum(cells.get(cell, 0) for cells in table.values())
    return (table.get(outcome, {}).get(cell, 0) + alpha) / (total + alpha * n_out)


def prior(hyps: list[c.Hypothesis], cause_probs: dict | None, *, floor: float) -> dict[str, float]:
    states = sorted({_state(h.kind) for h in hyps if h.status != "eliminated"} | {NO_FAULT})
    if not cause_probs:
        return {s: 1 / len(states) for s in states}
    w = {s: 0.0 for s in states}
    for k, p in cause_probs.items():
        s = NO_FAULT if k == "normal" else _state(k)
        if s in w:
            w[s] += float(p)
    w = {s: (v if v > 0 else floor) for s, v in w.items()}
    total = sum(w.values())
    return {s: v / total for s, v in w.items()}


def update(belief: dict[str, float], source: str, outcome: str, channel: str | None, *, alpha: float,
           tables: dict | None = None) -> dict[str, float]:
    table = (tables if tables is not None else load_tables()).get(source)
    if not table:
        return belief
    cells = _cells(table)
    liks = {s: _likelihood(table, outcome, cell, alpha) for s in belief if (cell := _cell(s, channel, cells))}
    if not liks:
        return belief
    mean = sum(liks.values()) / len(liks)
    new = {s: p * liks.get(s, mean) for s, p in belief.items()}
    total = sum(new.values())
    return {s: v / total for s, v in new.items()} if total > 0 else belief


def restrict(belief: dict[str, float], hyps: list[c.Hypothesis]) -> dict[str, float]:
    """Hard rules first: a cause eliminated is 0. NO_FAULT stays unless the case listed clean causes and every one of
    them was eliminated."""
    alive = {_state(h.kind) for h in hyps if h.status != "eliminated"}
    had_clean = any(h.kind in REASONING.clean_data_is for h in hyps)
    keep = {s for s in belief if s in alive or (s == NO_FAULT and not had_clean)}
    new = {s: (p if s in keep else 0.0) for s, p in belief.items()}
    total = sum(new.values())
    return {s: v / total for s, v in new.items()} if total > 0 else belief


def _entropy(b: dict[str, float]) -> float:
    return -sum(p * math.log(p) for p in b.values() if p > 0)


def best_checks(belief: dict[str, float], candidates: list[str], channel: str | None, *,
                alpha: float, tables: dict | None = None) -> list[tuple[str, float]]:
    """Candidates ranked by expected reduction of uncertainty (value of information), highest first."""
    tables = tables if tables is not None else load_tables()
    now, out = _entropy(belief), []
    for chk in candidates:
        table = tables.get(chk)
        when = CHECKS[chk].when_open if chk in CHECKS else frozenset()
        if not table or (when and not any(belief.get(k, 0) > 0 for k in when)):     # the planner's rule, the same
            continue
        cells = _cells(table)
        covered = {s: cell for s in belief if (cell := _cell(s, channel, cells))}
        if not list(covered)[1:]:       # a table that measured at most one of these causes cannot separate them
            continue
        expected = 0.0
        for outcome in table:
            post = update(belief, chk, outcome, channel, alpha=alpha, tables=tables)
            expected += _p_outcome(belief, table, outcome, covered, alpha) * _entropy(post)
        out.append((chk, round(now - expected, 4)))
    return sorted(out, key=lambda x: -x[1])


def _p_outcome(belief: dict[str, float], table: dict, outcome: str, covered: dict[str, str], alpha: float) -> float:
    """P(this outcome | the current belief), from the measured counts."""
    liks = {s: _likelihood(table, outcome, cell, alpha) for s, cell in covered.items()}
    mean = sum(liks.values()) / len(liks)        # an uncovered cause: the same mean `update` gives it
    return sum(p * liks.get(s, mean) for s, p in belief.items())


def answer_chance(belief: dict[str, float], check: str, channel: str | None, *, alpha: float,
                  tables: dict | None = None) -> float | None:
    """Plan 2026-12-09: how likely the check is to answer (not 'unsupported') under the current belief. None when no
    study measured it for these causes: unknown, never 0."""
    table = (tables if tables is not None else load_tables()).get(check)
    if not table:
        return None
    cells = _cells(table)
    covered = {s: cell for s in belief if (cell := _cell(s, channel, cells))}
    if not covered:
        return None
    return round(1.0 - _p_outcome(belief, table, "unsupported", covered, alpha), 3)


__all__ = ["NO_FAULT", "answer_chance", "best_checks", "load_tables", "prior", "restrict", "tabled", "update"]
