"""The symptom screen (contract 2.4.0 `LawReport.symptoms`): what deviates on each channel of the node's own meter,
against that channel's own recent baseline. It answers "what does the window look like", channel by channel, so the
agent does not depend on fields the detector leaves empty. It is evidence from the suspect's own meter: the agent lets
it support causes, never rule one out. Bounds live in the packaged laws.yaml `symptoms`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import energymind_contracts as c

from .laws import node_meter
from .series import cut


def _bounds(p: dict, channel: str) -> dict:
    s = p["symptoms"]
    return {**s["default"], **(s.get("channels", {}).get(channel) or {}),
            "full": channel in set(s.get("full_screen_channels") or [])}


def _one(x: pd.Series, b: pd.Series, p: dict, q: dict) -> tuple[str, float | None, float | None, float | None] | None:
    """(finding, observed, baseline, score) for one series, the first that applies, or None."""
    coverage = float(x.notna().mean()) if len(x) else 0.0
    if coverage < p["min_coverage"]:
        return "missing", coverage, None, None
    if not q.get("full"):
        return None
    xv, bv = x.dropna().to_numpy(dtype=float), b.dropna().to_numpy(dtype=float)
    if len(bv) < q["min_baseline"]:
        return None
    xm, bm = float(np.median(xv)), float(np.median(bv))
    if abs(bm) > 0 and abs(xm) <= q["zero_frac"] * abs(bm):
        return "zero", xm, bm, None
    if len(xv) >= 2 and np.unique(xv).size == 1 and np.unique(bv).size > 1:
        return "repeats", xm, bm, None
    bound = max(1.4826 * float(np.median(np.abs(bv - bm))), q["floor_frac"] * abs(bm), q["floor_abs"])
    if abs(xm - bm) > q["shift_k"] * bound:
        return "level_shift", xm, bm, round(abs(xm - bm) / (q["shift_k"] * bound), 3)
    steps = np.diff(xv)
    if len(xv) >= 3 and (np.all(steps > 0) or np.all(steps < 0)) and abs(xv[-1] - xv[0]) > q["shift_k"] * bound:
        return "ramp", xm, bm, round(abs(xv[-1] - xv[0]) / (q["shift_k"] * bound), 3)
    return None


def screen(ctx: c.NodeContext, S, w, p: dict) -> list[c.SymptomFinding]:
    meter = node_meter(ctx)
    if meter is None:
        return []
    out = []
    for chd in meter.channels:
        s = S.get(meter.meter_id, chd.channel, chd.phase)
        if s is None:                          # declared, never received
            out.append(c.SymptomFinding(channel=chd.channel, phase=chd.phase, finding="missing", observed=0.0))
            continue
        got = _one(cut(s, w.start, w.end), cut(s, w.base_start, w.start), p, _bounds(p, chd.channel))
        if got:
            finding, observed, baseline, score = got
            out.append(c.SymptomFinding(channel=chd.channel, phase=chd.phase, finding=finding,
                                        observed=None if observed is None else round(observed, 4),
                                        baseline=None if baseline is None else round(baseline, 4), score=score))
    return out


__all__ = ["screen"]
