"""Evaluate every physical law on a LawRequest: verified, violated, or not applicable with the reason.

Order of honesty: (1) the shared catalogue decides from the context what is checkable; (2) a law whose data turn out
unusable is not applicable; (3) a law whose tolerance was not learned for this topology snapshot is not applicable
(a grid-dependent tolerance is never borrowed from another topology); (4) only then verified or violated.
"""
from __future__ import annotations

import math
import time
from datetime import timedelta

import pandas as pd

import energymind_contracts as c
from energymind_contracts.law_catalog import LAWS, law_requirements

from .laws import LAW_FUNCS, ONE_SIDED, RATING_LAWS, TOPOLOGICAL, NotEvaluable, Stat, Window
from .series import SeriesSet
from .symptoms import screen


def _na(law: str, missing: list[str], note: str = "") -> c.LawResult:
    return c.LawResult(law_id=law, status="not_applicable", missing=missing,
                       check=c.PhysicsCheckV1(check_id=law, supported=False, note=note[:300]))


def _tolerance(tol: dict | None, key: str, node: str, ctx: c.NodeContext) -> dict | None:
    if not tol:
        return None
    if key in TOPOLOGICAL and tol.get("snapshot_hash") != ctx.snapshot_hash:
        return None
    entry = tol.get("laws", {}).get(key) or {}
    return entry.get(node) or entry.get("*")


def _decide(law: str, st: Stat, tol: dict | None, node: str, ctx: c.NodeContext) -> c.LawResult:
    meters = sorted(dict.fromkeys(st.meters))
    if not math.isfinite(st.value):     # e.g. an energy register that went backwards: violated, no number to show
        return c.LawResult(law_id=law, status="violated", meters=meters, check=c.PhysicsCheckV1(
            check_id=law, supported=True, passed=False, unit=st.unit, note=st.note[:300]))
    if law in RATING_LAWS:
        meter = next((m for m in ctx.meters if m.location.asset_id == node), None)
        acc = (meter.meter_class.accuracy_percent or 0.0) if meter and meter.meter_class else 0.0
        bound = 1.0 + acc / 100
        ok = st.value <= bound
        check = c.PhysicsCheckV1(check_id=law, supported=True, passed=ok, observed=round(st.value, 4), expected_lo=0.0,
                                 expected_hi=round(bound, 4), normalized_residual=round(st.value / bound, 4),
                                 unit=st.unit, note=st.note[:300])
        return c.LawResult(law_id=law, status="verified" if ok else "violated", check=check, meters=meters)
    if st.parts:                       # several one-sided sub-statistics (L10)
        excess = {}
        for part, value in st.parts.items():
            t = _tolerance(tol, f"{st.key}:{part}", node, ctx)
            if t is None:
                return _na(law, [f"tolerance not learned for {st.key}:{part}"], st.note)
            excess[part] = (value - t["hi"], value, t["hi"])
        part, (over, value, hi) = max(excess.items(), key=lambda kv: kv[1][0])   # the part closest to / past its bound
        ok = all(e[0] <= 0 for e in excess.values())
        check = c.PhysicsCheckV1(check_id=law, supported=True, passed=ok, observed=round(value, 6), expected_lo=0.0,
                                 expected_hi=round(hi, 6), normalized_residual=round(value / hi, 4) if hi > 0 else None,
                                 unit="1", note=(st.note + f" (deciding part: {part})")[:300])
        return c.LawResult(law_id=law, status="verified" if ok else "violated", check=check, meters=meters,
                           fallback=st.fallback)
    t = _tolerance(tol, st.key, node, ctx)
    if t is None:
        return _na(law, [f"tolerance not learned for {st.key} on this topology snapshot"], st.note)
    center, lo, hi = t["center"], t["lo"], t["hi"]
    ok = lo <= st.value <= hi
    span = (hi - center) if st.value >= center else (center - lo)
    check = c.PhysicsCheckV1(
        check_id=law, supported=True, passed=ok, observed=round(st.value, 4), expected_lo=round(lo, 4),
        expected_hi=round(hi, 4), normalized_residual=round(abs(st.value - center) / span, 4) if span > 0 else None,
        unit=st.unit, note=st.note[:300])
    return c.LawResult(law_id=law, status="verified" if ok else "violated", check=check, meters=meters,
                       fallback=st.fallback)


def window_of(req: c.LawRequest, ctx: c.NodeContext, params: dict) -> Window:
    node = next((m for m in ctx.meters if m.location.asset_id == ctx.asset.asset_id), None)
    step = timedelta(seconds=node.cadence_s) if node and node.cadence_s else (req.end - req.start) / params["window_steps"]
    s, e = pd.Timestamp(req.start), pd.Timestamp(req.end)
    return Window(s, e, s - params["baseline_steps"] * step)


def evaluate_stats(ctx: c.NodeContext, S: SeriesSet, w: Window, params: dict) -> dict[str, Stat | list[str]]:
    """{law: Stat} or {law: [missing reasons]}. Shared by evaluation and by learning, so both see the same numbers."""
    reqs = law_requirements(ctx, min_neighbours=params["min_neighbours"])
    out: dict[str, Stat | list[str]] = {}
    for law in LAWS:
        missing, fb = reqs[law]
        if missing:
            out[law] = missing
            continue
        fn = LAW_FUNCS.get(law)
        if fn is None:
            out[law] = [f"law engine {params.get('name', '')}: {law} is not implemented yet"]
            continue
        try:
            out[law] = fn(ctx, S, w, params, fallback=fb)
        except NotEvaluable as exc:
            out[law] = [str(exc)]
    return out


def evaluate(req: c.LawRequest, source, tolerances: dict | None, params: dict) -> c.LawReport:
    t0 = time.perf_counter()
    ctx = req.context
    w = window_of(req, ctx, params)
    meters = [m.meter_id for m in ctx.meters] + [n.meter_id for n in ctx.neighbours if n.meter_id]
    gaps: list[str] = []
    try:
        S = source.series(list(dict.fromkeys(meters)), w.base_start, w.end)
        gaps += list(S.unavailable)
    except Exception as exc:  # noqa: BLE001 - the store may be down: every law says so, nothing is guessed
        S, gaps = SeriesSet(), [f"measurement store unavailable ({type(exc).__name__})"]
    wanted = set(req.laws)
    results = []
    for law, got in evaluate_stats(ctx, S, w, params).items():
        if wanted and law not in wanted:
            continue
        results.append(_na(law, got) if isinstance(got, list) else _decide(law, got, tolerances, ctx.asset.asset_id, ctx))
    try:                                      # the symptom screen never stops a law report
        symptoms = screen(ctx, S, w, params) if "symptoms" in params else []
    except Exception as exc:  # noqa: BLE001
        symptoms, gaps = [], [*gaps, f"symptom screen failed ({type(exc).__name__})"]
    used = sorted({m for r in results for m in r.meters})
    lineage = [*used, f"window:{req.window_id}", *([f"snapshot:{ctx.topology_snapshot_id}"] if ctx.topology_snapshot_id else [])]
    eid = "E-L" + c.sha256_of({"key": req.idempotency_key, "results": [r.model_dump(mode="json") for r in results]})[7:17]
    return c.LawReport(evidence_id=eid, asset_id=ctx.asset.asset_id, results=results, source_lineage=lineage,
                       measurement_gaps=gaps[:50], topology_snapshot_id=ctx.topology_snapshot_id,
                       duration_ms=int((time.perf_counter() - t0) * 1000), symptoms=symptoms)


__all__ = ["evaluate", "evaluate_stats", "window_of"]
