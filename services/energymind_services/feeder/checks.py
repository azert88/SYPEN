"""The nine supported checks, computed from the measured view (TEAM_CONTRACTS §3.C). No threshold is written here:
each comes from the calibration bundle learned on clean data (calibrate.py), using the SAME statistic functions.

Each check = `stat(ctx) -> dict | None` (None: cannot be evaluated) + a decision against the calibration:
- a definite "moved/broken/high/confirmed" outcome when the statistic exceeds the clean-data threshold;
- a definite "normal" outcome ONLY if the power gate passes: the suspect's own deviation is large enough that the
  check would have seen it (report 7.2: "a quiet or unavailable check is never proof of normality");
- otherwise `unsupported`, with the reason in `note`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from ..data.feeder_data import FeederData
from .topology import Topology

PHASES = ("l1", "l2", "l3")


@dataclass
class Ctx:
    data: FeederData
    topo: Topology
    node: str
    start: pd.Timestamp
    end: pd.Timestamp
    channels: list[str]
    params: dict = field(default_factory=dict)

    @property
    def step(self) -> timedelta:
        return timedelta(minutes=self.data.cfg["grid"]["step_minutes"])

    def baseline_span(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        n = max(int(self.params["baseline_steps"]), int((self.end - self.start) / self.step))
        return self.start - n * self.step, self.start

    def w(self, node: str | None = None) -> pd.DataFrame:
        return self.data.window(node or self.node, self.start, self.end)

    def b(self, node: str | None = None) -> pd.DataFrame:
        a, z = self.baseline_span()
        return self.data.window(node or self.node, a, z)

    def up(self, ch: str, which: str) -> pd.Series:
        s = self.data.upstream(ch)
        a, z = (self.start, self.end) if which == "w" else self.baseline_span()
        return s[(s.index >= a) & (s.index < z)]


@dataclass
class CheckOutcome:
    outcome: str
    supported: bool
    observed: float | None = None
    expected_lo: float | None = None
    expected_hi: float | None = None
    normalized_residual: float | None = None
    lineage: list[str] = field(default_factory=list)
    note: str = ""


def _rel_change(w: pd.Series, b: pd.Series) -> float | None:
    w, b = w.dropna(), b.dropna()
    if len(w) == 0 or len(b) == 0:
        return None
    base = float(np.median(b))
    if abs(base) < 1e-9:
        return None
    return (float(np.median(w)) - base) / abs(base)


def _reporting(ctx: Ctx, nodes: list[str], ch: str) -> list[str]:
    out = []
    for n in nodes:
        w, b = ctx.w(n)[ch], ctx.b(n)[ch]
        # an outage leaves a residual voltage: still reporting; a dead meter (NaN) is not
        if w.notna().mean() >= 0.5 and b.notna().mean() >= 0.5:
            out.append(n)
    return out


# ---------------------------------------------------------------------- statistics
def stat_neighbour_voltage(ctx: Ctx) -> dict | None:
    """Second-largest deviation among neighbours moving in the suspect's direction: 'moved' needs at least two
    independent neighbours to follow the suspect (an outage behind one line moves a few houses, not the median)."""
    nbs = [n.asset_id for n in ctx.topo.context(ctx.node).neighbours]
    rep = _reporting(ctx, nbs, "v")
    if len(rep) < ctx.params["min_reporting_neighbours"]:
        return None
    own = _rel_change(ctx.w()["v"], ctx.b()["v"])
    devs = {n: d for n in rep if (d := _rel_change(ctx.w(n)["v"], ctx.b(n)["v"])) is not None}
    if own is None or len(devs) < ctx.params["min_reporting_neighbours"]:
        return None
    sign = 1.0 if own >= 0 else -1.0
    along = sorted((sign * d for d in devs.values()), reverse=True)
    return {"stat": float(along[1]), "own": own, "meters": sorted(devs),
            "observed": float(np.median([ctx.w(n)["v"].median() for n in devs]))}


def stat_upstream_voltage(ctx: Ctx) -> dict | None:
    d = _rel_change(ctx.up("v", "w"), ctx.up("v", "b"))
    own = _rel_change(ctx.w()["v"], ctx.b()["v"])
    if d is None or own is None:
        return None
    return {"stat": d, "own": own, "meters": [], "observed": float(ctx.up("v", "w").median())}


def _residual(ctx: Ctx, which: str, nodes: list[str]) -> pd.Series | None:
    frames = [ctx.w(n)["p"] if which == "w" else ctx.b(n)["p"] for n in nodes]
    total = pd.concat(frames, axis=1)
    if total.isna().any().any():
        return None
    up = ctx.up("p", which)
    return up - total.sum(axis=1)


def stat_feeder_balance(ctx: Ctx) -> dict | None:
    nodes = ctx.topo.houses
    rw, rb = _residual(ctx, "w", nodes), _residual(ctx, "b", nodes)
    if rw is None or rb is None or len(rw) == 0 or len(rb) == 0:
        return None
    # losses grow with the transformer flow: compare the residual change with the change of flow (fit on clean data)
    k = ctx.params["loss_per_w"]
    up_w, up_b = ctx.up("p", "w"), ctx.up("p", "b")
    d_res = float((rw - k * up_w).median() - (rb - k * up_b).median())
    own = float(ctx.w()["p"].median() - ctx.b()["p"].median())
    return {"stat": d_res, "own": own, "meters": nodes, "observed": d_res}


def _typical_ratio(ctx: Ctx, node: str, which: str, ch: str) -> pd.Series:
    """Value / its typical value at the same clock time over the past days: removes the daily solar curve."""
    f = ctx.data.frame(node)[ch]
    win = ctx.w(node)[ch] if which == "w" else ctx.b(node)[ch]
    if len(win) == 0:
        return win
    days = int(ctx.params["pv_typical_days"])
    pos = f.index.get_indexer(win.index)
    per_day = int(timedelta(days=1) / ctx.step)
    arr = f.to_numpy(float)
    past = np.stack([arr[np.clip(pos - d * per_day, 0, len(arr) - 1)] for d in range(1, days + 1)])
    typ = np.nanmedian(past, axis=0)
    ratio = np.where(typ > ctx.params["daylight_pv_w"], win.to_numpy(float) / np.where(typ > 0, typ, 1), np.nan)
    return pd.Series(ratio, index=win.index)


def stat_neighbour_pv(ctx: Ctx) -> dict | None:
    pv_nbs = [n.asset_id for n in ctx.topo.context(ctx.node).neighbours if n.has_pv]
    devs, used = [], []
    for n in _reporting(ctx, pv_nbs, "pv"):
        rw, rb = _typical_ratio(ctx, n, "w", "pv").dropna(), _typical_ratio(ctx, n, "b", "pv").dropna()
        if len(rw) >= ctx.params["min_samples"] and len(rb) >= ctx.params["min_samples"]:
            devs.append(float(rw.median() - rb.median()))
            used.append(n)
    if len(used) < ctx.params["min_reporting_neighbours"]:
        return None                          # no PV neighbour, or not daylight: cannot be evaluated
    own = _rel_change(ctx.w()["p"], ctx.b()["p"])
    if own is None:
        return None
    return {"stat": float(np.median(devs)), "own": own, "meters": used, "observed": float(np.median(devs))}


def stat_load_context(ctx: Ctx) -> dict | None:
    days = int(ctx.params["history_days"])
    f = ctx.data.frame(ctx.node)["p"]
    w = ctx.w()["p"].dropna()
    if len(w) == 0:
        return None
    level = float(w.median())
    tod = [t.time() for t in ctx.w().index]
    hist = f[(f.index < ctx.start) & (f.index >= ctx.start - timedelta(days=days))]
    same = hist[[t.time() in tod for t in hist.index]].dropna()
    if len(same) < ctx.params["min_history_samples"]:
        return None
    return {"stat": level, "own": level, "meters": [], "history": same.to_numpy(), "observed": level}


def stat_phase_balance(ctx: Ctx) -> dict | None:
    def unbalance(df):
        i = df[[f"i_{p}" for p in PHASES]].dropna()
        m = i.mean(axis=1)
        ok = m > 0
        return ((i.max(axis=1) - i.min(axis=1))[ok] / m[ok])
    uw, ub = unbalance(ctx.w()), unbalance(ctx.b())
    if len(uw) == 0 or len(ub) == 0:
        return None
    if float(ctx.w()["i"].median()) < ctx.params["min_current_a"]:
        return None
    return {"stat": float(uw.median() - ub.median()), "own": float(ctx.w()["i"].median()), "meters": [],
            "observed": float(uw.median())}


def stat_frozen(ctx: Ctx) -> dict | None:
    w = ctx.w()
    f = ctx.data.frame(ctx.node)
    first = max(0, f.index.searchsorted(ctx.start) - 1)
    w1 = f.iloc[first:f.index.searchsorted(ctx.end)]          # the freeze holds the value seen just before the window
    cols = [f"{q}_{p}" for q in ("v", "i", "p", "q", "s") for p in PHASES]
    if len(w) < ctx.params["min_samples"]:
        return None
    runs = {}
    for col in cols:
        x = w1[col].to_numpy(float)
        if np.isnan(x[1:]).all():
            runs[col] = len(x) - 1
            continue
        longest, cur = 1, 1
        for k in range(1, len(x)):
            same = x[k] == x[k - 1] and x[k] != 0 and np.isfinite(x[k])
            cur = cur + 1 if same else 1
            longest = max(longest, cur)
        runs[col] = longest
    missing = float(w[cols].isna().mean().max())
    return {"stat": runs, "missing": missing, "own": None, "meters": [], "observed": float(max(runs.values())),
            "rows": len(w)}


def stat_replay(ctx: Ctx) -> dict | None:
    w = ctx.w()
    cols = [f"p_{p}" for p in PHASES]
    x = w[cols].to_numpy(float)
    if len(w) < ctx.params["min_samples"] or np.isnan(x).any():
        return None
    scale = float(np.median(np.abs(x))) or 1.0
    f = ctx.data.frame(ctx.node)[cols]
    # the meter's typical level over the same bounded history as load_context (history_days before the window): a
    # measurement store serves a bounded history, so the check gives the same answer on any store (batch 2, A2)
    hist = f[(f.index < ctx.start) & (f.index >= ctx.start - timedelta(days=int(ctx.params["history_days"])))]
    typical = float(np.nanmedian(np.abs(hist.to_numpy(float)))) if len(hist) else float("nan")
    if typical and scale < ctx.params["min_level_frac"] * typical:
        return None      # near-zero readings (a dead or disconnected meter) match anything: no replay can be judged
    best = np.inf
    for d in range(1, int(ctx.params["replay_days"]) + 1):
        sh = timedelta(days=d)
        past = f[(f.index >= ctx.start - sh) & (f.index < ctx.end - sh)].to_numpy(float)
        if past.shape != x.shape or np.isnan(past).any():
            continue
        best = min(best, float(np.median(np.abs(x - past))) / scale)
    full = f.to_numpy(float)
    a = f.index.searchsorted(ctx.start)
    for k in range(1, int(ctx.params["delay_steps"]) + 1):   # delay by k steps: window[0:k] == samples[a-k:a]
        if a - k < 0 or k > len(x):
            continue
        head, before = x[:k], full[a - k:a]
        if np.isnan(before).any():
            continue
        best = min(best, float(np.median(np.abs(head - before))) / scale)
    if not np.isfinite(best):
        return None
    return {"stat": best, "own": None, "meters": [], "observed": best}


def stat_noise(ctx: Ctx) -> dict | None:
    w, b = ctx.w(), ctx.b()
    # a robust spread (median |second difference|) on at least noise_min_samples points: one appliance switching in
    # the window must not look like a noisy sensor; too short a window cannot tell, so it is not evaluated
    if len(w) < ctx.params["noise_min_samples"] or len(b) < ctx.params["noise_min_samples"]:
        return None
    meter_sigma = ctx.params["meter_sigma"]
    ratios, base_rel = [], []
    for q in ("v", "i", "p"):
        for p in PHASES:
            col = f"{q}_{p}"
            dw, db = np.diff(w[col].to_numpy(), 2), np.diff(b[col].to_numpy(), 2)
            med = float(np.median(np.abs(b[col].dropna()))) if b[col].notna().any() else 0.0
            if np.isnan(dw).any() or np.isnan(db).any() or med <= 0:
                continue
            # a near-flat baseline is floored at the meter's own published noise: never divide by almost nothing
            floor = np.sqrt(6) * meter_sigma[q] * med * 0.6745          # median |N(0, s)| = 0.6745 s
            sb = max(float(np.median(np.abs(db))), floor)
            ratios.append(float(np.median(np.abs(dw)) / sb))
            base_rel.append(sb / med)
    if not ratios:
        return None
    return {"stat": max(ratios), "own": min(base_rel), "meters": [], "observed": max(ratios)}


def stat_check_meter(ctx: Ctx) -> dict | None:
    """The house's second, independent meter (v4's check meter, channel meter2) against its main meter, step by step:
    the median absolute difference over the window, relative to the second meter's level (floored, so a house at rest
    does not divide by almost nothing). A main meter that is silent while the second one reads is a full disagreement.
    A real grid event moves both meters; a fault of the main meter (frozen, dropout, drift, bias, tampering, replay)
    moves only the main one. Not evaluated where the house has no second meter."""
    w = ctx.w()
    if "meter2" not in w.columns or len(w) < ctx.params["min_samples"]:
        return None
    m2, p = w["meter2"], w["p"]
    if m2.notna().mean() < 0.5:
        return None
    own = _rel_change(p, ctx.b()["p"])
    if p.notna().mean() < 0.5:
        return {"stat": 1.0, "own": 1.0, "meters": [], "observed": 1.0}
    both = p.notna() & m2.notna()
    if int(both.sum()) < ctx.params["min_samples"]:
        return None                       # the two meters never read the same steps: nothing to compare
    scale = max(float(m2[both].abs().mean()), float(ctx.params["check_meter_floor_w"]))
    stat = float((p[both] - m2[both]).abs().median()) / scale
    return {"stat": stat, "own": own, "meters": [], "observed": stat}


def stat_maintenance(ctx: Ctx) -> dict | None:
    """The site's planned-work calendar (an operational record, not a measurement): was work planned on this house's
    link during the window? None where the site keeps no calendar: "nothing planned" is never assumed."""
    rows = ctx.data.maintenance(ctx.node, ctx.start, ctx.end)
    if rows is None:
        return None
    return {"stat": 1.0 if rows else 0.0, "own": None, "meters": [], "observed": float(len(rows))}


STATS = {
    "neighbour_voltage_consistency": stat_neighbour_voltage,
    "upstream_voltage_consistency": stat_upstream_voltage,
    "feeder_power_balance": stat_feeder_balance,
    "neighbour_pv_consistency": stat_neighbour_pv,
    "load_context": stat_load_context,
    "phase_balance": stat_phase_balance,
    "frozen_run": stat_frozen,
    "replay_match": stat_replay,
    "noise_level": stat_noise,
    "check_meter_agreement": stat_check_meter,
    "maintenance_window": stat_maintenance,
}
NO_CALENDAR = "no maintenance calendar for this site"


# ---------------------------------------------------------------------- decisions
def _thr(calib: dict, check: str, node: str) -> float:
    t = calib["thresholds"][check]
    return float(t.get(node, t["*"]))


def decide(check: str, st: dict | None, calib: dict, ctx: Ctx) -> CheckOutcome:
    if check == "maintenance_window":          # a calendar, not a meter: it never counts as a meter source
        lineage = [f"calendar:{ctx.node}"]
        if st is None:
            return CheckOutcome("unsupported", False, lineage=lineage, note=NO_CALENDAR)
        return CheckOutcome("planned_maintenance" if st["stat"] > 0 else "no_planned_maintenance", True,
                            observed=st["observed"], lineage=lineage)
    me = f"meter:{ctx.node}"
    if st is None:
        return CheckOutcome("unsupported", False, lineage=[me], note="cannot be evaluated: data or instrumentation missing")
    gate = float(calib["gate_factor"])
    lineage = [me] + [f"meter:{m}" for m in st.get("meters", [])]
    if check in ("upstream_voltage_consistency", "feeder_power_balance"):
        lineage.append(f"meter:{ctx.data.upstream_meter_id}")
    if check == "check_meter_agreement":
        lineage.append(f"check_meter:{ctx.node}")          # another instrument than the suspect meter
    t = _thr(calib, check, ctx.node) if check in calib["thresholds"] else 0.0

    def out(o, supported=True, note=""):
        return CheckOutcome(o, supported, observed=st.get("observed"), expected_lo=-t, expected_hi=t,
                            normalized_residual=(st["stat"] / t if isinstance(st.get("stat"), float) and t else None),
                            lineage=sorted(set(lineage)), note=note)

    def gated_normal(normal, own_scale):
        if own_scale is not None and abs(own_scale) >= gate * t:
            return out(normal)
        return CheckOutcome("unsupported", False, lineage=sorted(set(lineage)), observed=st.get("observed"),
                            note=f"the suspect's own deviation is below what this check can see (gate {gate}x threshold)")

    if check == "neighbour_voltage_consistency":
        return out("neighbours_moved") if st["stat"] > t else gated_normal("neighbours_normal", st["own"])
    if check == "upstream_voltage_consistency":
        return out("upstream_moved") if abs(st["stat"]) > t else gated_normal("upstream_normal", st["own"])
    if check == "feeder_power_balance":
        return out("balance_broken") if abs(st["stat"]) > t else gated_normal("balance_ok", st["own"])
    if check == "neighbour_pv_consistency":
        return out("pv_ramp_shared") if st["stat"] < -t else gated_normal("pv_not_shared", st["own"])
    if check == "load_context":
        lo, hi = np.quantile(st["history"], [calib["load_context_q"], 1 - calib["load_context_q"]])
        o = out("within_known_pattern" if lo <= st["stat"] <= hi else "outside_known_pattern")
        o.expected_lo, o.expected_hi = float(lo), float(hi)
        return o
    if check == "phase_balance":
        if st["stat"] > t:
            return out("phase_unbalanced")
        # "balanced" only where the house's natural swing leaves room to see an imbalance of the design size
        if t <= calib["phase_mde"]:
            return out("phase_balanced")
        return CheckOutcome("unsupported", False, lineage=sorted(set(lineage)), observed=st.get("observed"),
                            note="this house's phases swing more than the imbalance the check must see")
    if check == "frozen_run":
        runs = st["stat"]
        thr = {col: float(calib["thresholds"]["frozen_run"].get(col, calib["thresholds"]["frozen_run"]["*"]))
               for col in runs}
        frozen = any(r > thr[col] for col, r in runs.items()) or st["missing"] >= calib["missing_share"]
        if frozen:
            o = out("frozen_confirmed")
        else:
            # "not frozen" only if a freeze of THIS window's length would have exceeded the threshold of every
            # register of the suspect channels
            bases = {ch.split("_")[0] for ch in ctx.channels} or {"v", "p"}
            relevant = [col for col in runs if col.split("_")[0] in bases] or list(runs)
            if all(thr[col] < st["rows"] + 1 for col in relevant):
                o = out("not_frozen")
            else:
                return CheckOutcome("unsupported", False, lineage=sorted(set(lineage)), observed=st.get("observed"),
                                    note="this register repeats values naturally: a freeze this short cannot be told")
        o.normalized_residual = None
        return o
    if check == "replay_match":
        return out("replay_confirmed") if st["stat"] < t else out("no_replay")
    if check == "check_meter_agreement":
        # agreement says the reading is what another instrument saw, only for a deviation the check could have seen
        return out("meters_disagree") if st["stat"] > t else gated_normal("meters_agree", st["own"])
    if check == "noise_level":
        if st["stat"] > t:
            return out("noise_high")
        # normal only if a sensor noise of the design size (noise_mde_frac of the median) would have crossed t
        # white noise of std sigma adds 6 sigma^2 to the variance of a second difference
        predicted = float(np.sqrt(1 + 6 * (0.6745 * calib["noise_mde_frac"] / max(st["own"], 1e-9)) ** 2))
        return out("noise_normal") if predicted > t else CheckOutcome(
            "unsupported", False, lineage=sorted(set(lineage)), observed=st.get("observed"),
            note="natural variability hides a sensor noise of the design size")
    raise KeyError(check)


def run_check(check: str, ctx: Ctx, calib: dict) -> CheckOutcome:
    ctx.params = {**calib["params"], **ctx.params}
    return decide(check, STATS[check](ctx), calib, ctx)
