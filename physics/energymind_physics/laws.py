"""The physical laws (physics_laws.md), each a statistic computed from a NodeContext and measured series only.

A law returns a `Stat` (compared with a learned tolerance by the engine) or raises `NotEvaluable` with the reason; it
never returns "fine" for data it could not use. Units are physical (V, W) or relative ("1").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import energymind_contracts as c

from .series import PHASES, SeriesSet, cut
from .solar import sun_elevation


class NotEvaluable(Exception):
    pass


@dataclass(frozen=True)
class Window:
    start: pd.Timestamp
    end: pd.Timestamp
    base_start: pd.Timestamp       # L7: the baseline is [base_start, start)


@dataclass
class Stat:
    value: float
    unit: str
    meters: list[str]
    key: str                       # tolerance key: the law id, or "<law>:<fallback>"
    note: str = ""
    fallback: str | None = None
    parts: dict[str, float] = field(default_factory=dict)    # L10: several one-sided sub-statistics


def node_meter(ctx: c.NodeContext) -> c.NodeMeter | None:
    return next((m for m in ctx.meters if m.location.asset_id == ctx.asset.asset_id), None)


def meter_for(ctx: c.NodeContext, asset_id: str) -> c.NodeMeter | None:
    return next((m for m in ctx.meters if m.location.asset_id == asset_id), None)


def _w(s: pd.Series | None, w: Window, p: dict, what: str, *, base=False) -> pd.Series:
    if s is None:
        raise NotEvaluable(f"measurements: {what} not received")
    x = cut(s, w.base_start, w.start) if base else cut(s, w.start, w.end)
    if len(x) == 0 or x.notna().mean() < p["min_coverage"]:
        raise NotEvaluable(f"measurements: {what} measured in less than {p['min_coverage']:.0%} of the window")
    return x


def _median(x: pd.Series) -> float:
    return float(np.nanmedian(x.to_numpy(dtype=float)))


# ---------------------------------------------------------------- L1, L2: the node's own meter
def l1_meter_consistency(ctx, S: SeriesSet, w: Window, p: dict, fallback=None) -> Stat:
    m = node_meter(ctx).meter_id
    vals = []
    for ph in PHASES:
        v, i, s = S.get(m, "v", ph), S.get(m, "i", ph), S.get(m, "s", ph)
        if v is None or i is None or s is None:
            continue
        df = pd.concat([_w(v, w, p, f"{m} v {ph}"), _w(i, w, p, f"{m} i {ph}"), _w(s, w, p, f"{m} s {ph}")], axis=1)
        r = (df.iloc[:, 2] - df.iloc[:, 0] * df.iloc[:, 1]).abs() / (df.iloc[:, 2].abs() + 1)
        vals.append(_median(r))
    if not vals:
        raise NotEvaluable("measurements: v, i and s on one phase of the node meter")
    return Stat(max(vals), "1", [m], "L1_meter_consistency", note="median |S - V*I| / |S| over the window, worst phase")


def l2_power_triangle(ctx, S: SeriesSet, w: Window, p: dict, fallback=None) -> Stat:
    meter = node_meter(ctx)
    m = meter.meter_id
    two_sided = bool(meter.meter_class and meter.meter_class.q_pf_usable)
    vals = []
    for ph in (*PHASES, "total"):
        P, Q, Sa = S.get(m, "p", ph), S.get(m, "q", ph), S.get(m, "s", ph)
        if P is None or Q is None or Sa is None:
            continue
        df = pd.concat([_w(P, w, p, f"{m} p {ph}"), _w(Q, w, p, f"{m} q {ph}"), _w(Sa, w, p, f"{m} s {ph}")], axis=1)
        gap = (np.sqrt(df.iloc[:, 0] ** 2 + df.iloc[:, 1] ** 2) - df.iloc[:, 2]) / (df.iloc[:, 2].abs() + 1)
        vals.append(_median(gap.abs() if two_sided and ph != "total" else gap.clip(lower=0)))
    if not vals:
        raise NotEvaluable("measurements: p, q and s on one phase of the node meter")
    return Stat(max(vals), "1", [m], "L2_power_triangle",
                note="relative gap between S and sqrt(P^2+Q^2)" + ("" if two_sided else " (one-sided: Q not trusted)"))


# ---------------------------------------------------------------- L4, L5: Kirchhoff's current law on the zone
def _zone_sum(ctx, S, w, p, ch: str) -> tuple[pd.Series, pd.Series, list[str]]:
    b = ctx.boundary
    bp = _w(S.total(b.meter_id, ch), w, p, f"{b.meter_id} {ch}")
    parts, used = [], [b.meter_id]
    for member in b.zone_members:
        mm = meter_for(ctx, member)
        parts.append(_w(S.total(mm.meter_id, ch) if mm else None, w, p, f"meter of {member} {ch}"))
        used.append(mm.meter_id)
    return bp, pd.concat(parts, axis=1).sum(axis=1, skipna=False), used


def _zone_balance(ctx, S, w, p, ch: str, law: str) -> Stat:
    bp, total, used = _zone_sum(ctx, S, w, p, ch)
    # relative to the boundary's APPARENT power: reactive power alone is small and changes sign, a ratio to it explodes.
    # Line losses are NOT modelled: measured 2026-11-10 they are ~0.2 % of the boundary flow here and modelling them
    # made the clean residual slightly wider (L5 p90 10.7 % vs 10.6 %); L5's width has another cause (open question)
    # A boundary meter that publishes no reactive power (a transformer shared with other feeders whose q is not
    # published) scales the ACTIVE balance by |P|: real power dominates a residential LV feeder, and the tolerance is
    # learned on the same scale. The reactive balance (L5) then has no boundary q and stays not evaluable.
    bP = _w(S.total(ctx.boundary.meter_id, "p"), w, p, f"{ctx.boundary.meter_id} p")
    q_series = S.total(ctx.boundary.meter_id, "q")
    if q_series is None and ch == "p":
        scale, scale_name = bP.abs(), "|p|"
    else:
        bQ = _w(q_series, w, p, f"{ctx.boundary.meter_id} q")
        scale, scale_name = np.sqrt(bP ** 2 + bQ ** 2), "|s|"
    rel = (bp - total) / np.maximum(scale, p["balance_floor_w"])
    if rel.notna().mean() < p["min_coverage"]:
        raise NotEvaluable(f"measurements: zone {ch} not complete in the window")
    return Stat(_median(rel), "1", used, law,
                note=f"(boundary - sum of zone meters) / boundary {scale_name}, {ch}: {_median(bp):.0f} vs "
                     f"{_median(total):.0f}")


def l4_zone_balance_p(ctx, S, w, p, fallback=None) -> Stat:
    return _zone_balance(ctx, S, w, p, "p", "L4_zone_balance_p")


def l5_zone_balance_q(ctx, S, w, p, fallback=None) -> Stat:
    return _zone_balance(ctx, S, w, p, "q", "L5_zone_balance_q")


# ---------------------------------------------------------------- L6, L7: voltage along the supply path
def _boundary(ctx) -> tuple[c.NodeMeter, str]:
    b = ctx.boundary
    bm = next(m for m in ctx.meters if m.meter_id == b.meter_id)
    return bm, bm.location.bus_id


def _paths_to(ctx, bus: str) -> dict[str, set[str]]:
    """Branch ids from each zone member's bus up to `bus` (the boundary meter)."""
    out = {}
    for member in ctx.boundary.zone_members:
        mb = ctx.zone.asset_buses.get(member)
        path = c.path_to_source(ctx.zone, mb, {bus}) if mb else None
        if path is None:
            raise NotEvaluable(f"zone: no path from {member} to the boundary meter")
        out[member] = {br.branch_id for br in path}
    return out


def l6_branch_kvl(ctx, S, w, p, fallback=None) -> Stat:
    bm, bbus = _boundary(ctx)
    me = ctx.asset.asset_id
    path = c.path_to_source(ctx.zone, ctx.zone.asset_buses.get(me) or ctx.asset.bus_id, {bbus})
    if not path:
        raise NotEvaluable("zone: no path from the node to the boundary meter")
    paths = _paths_to(ctx, bbus)
    nm = node_meter(ctx).meter_id
    v_node = _w(S.total(nm, "v"), w, p, f"{nm} v")
    v_b = _w(S.total(bm.meter_id, "v"), w, p, f"{bm.meter_id} v")
    flows = {}
    for member in paths:
        mm = meter_for(ctx, member).meter_id
        flows[member] = (_w(S.total(mm, "p"), w, p, f"{mm} p"), _w(S.total(mm, "q"), w, p, f"{mm} q"))
    expected = 0.0
    for br in path:
        down = [m for m, br_ids in paths.items() if br.branch_id in br_ids]
        P = sum((flows[m][0] for m in down), start=pd.Series(0.0, index=v_node.index))
        Q = sum((flows[m][1] for m in down), start=pd.Series(0.0, index=v_node.index))
        expected = expected + (br.r_ohm * P + br.x_ohm * Q) / (3 * v_node)
    observed = v_b - v_node
    res = observed - expected
    return Stat(_median(res), "V", [nm, bm.meter_id, *(meter_for(ctx, m).meter_id for m in flows)], "L6_branch_kvl",
                note=f"drop {bm.meter_id} -> node: expected {_median(expected):.2f} V, measured {_median(observed):.2f} V")


def _delta(s, w, p, what) -> float:
    return _median(_w(s, w, p, what)) - _median(_w(s, w, p, what, base=True))


def l7_voltage_sensitivity(ctx, S, w, p, fallback=None) -> Stat:
    me = ctx.asset.asset_id
    nm = node_meter(ctx).meter_id
    dv_node = _delta(S.total(nm, "v"), w, p, f"{nm} v")
    has_rx = (fallback is None and ctx.zone is not None and ctx.boundary is not None
              and any(m.meter_id == ctx.boundary.meter_id for m in ctx.meters))
    if has_rx:
        try:
            bm, bbus = _boundary(ctx)
            paths = _paths_to(ctx, bbus)
            dv_b = _delta(S.total(bm.meter_id, "v"), w, p, f"{bm.meter_id} v")
            v_ref = _median(_w(S.total(nm, "v"), w, p, f"{nm} v"))
            if not np.isfinite(v_ref) or v_ref <= 0:   # no supply at the house (an outage): no drop to predict
                raise NotEvaluable(f"measurements: {nm} v is zero in the window, the impedance prediction is undefined")
            branch ={br.branch_id: br for br in ctx.zone.branches}
            dpq = {}
            for member in paths:
                mm = meter_for(ctx, member).meter_id
                dpq[member] = (_delta(S.total(mm, "p"), w, p, f"{mm} p"), _delta(S.total(mm, "q"), w, p, f"{mm} q"))

            def predicted(i: str) -> float:
                drop = 0.0
                for j, (dp, dq) in dpq.items():
                    shared = paths[i] & paths[j]
                    r = sum(branch[b].r_ohm for b in shared)
                    x = sum(branch[b].x_ohm for b in shared)
                    drop += (r * dp + x * dq) / (3 * v_ref)
                return dv_b - drop

            res_node = dv_node - predicted(me)
            others = []
            for n in ctx.neighbours:
                if n.asset_id in paths and not n.inferred and n.meter_id and S.total(n.meter_id, "v") is not None:
                    try:
                        others.append(abs(_delta(S.total(n.meter_id, "v"), w, p, f"{n.meter_id} v") - predicted(n.asset_id)))
                    except NotEvaluable:
                        pass
            return Stat(res_node, "V", [nm, bm.meter_id, *(meter_for(ctx, m).meter_id for m in dpq)],
                        "L7_voltage_sensitivity",
                        note=f"node voltage change {dv_node:+.2f} V vs predicted {predicted(me):+.2f} V; "
                             f"neighbours' median |residual| {np.median(others) if others else float('nan'):.2f} V")
        except NotEvaluable:
            pass                       # fall back to the comparison without impedances below
    dvs, used = [], [nm]
    for n in ctx.neighbours:
        if n.inferred or not n.meter_id or S.total(n.meter_id, "v") is None:
            continue
        try:
            dvs.append(_delta(S.total(n.meter_id, "v"), w, p, f"{n.meter_id} v"))
            used.append(n.meter_id)
        except NotEvaluable:
            continue
    if len(dvs) < p["min_neighbours"]:
        raise NotEvaluable(f"measurements: voltage of {p['min_neighbours']} verified neighbours")
    return Stat(dv_node - float(np.median(dvs)), "V", used, "L7_voltage_sensitivity:no_impedance",
                note=f"node change {dv_node:+.2f} V vs neighbours' median {np.median(dvs):+.2f} V (no impedance used)",
                fallback="no_impedance")


# ---------------------------------------------------------------- L10, L13: ratings
def l10_pv_bounds(ctx, S, w, p, fallback=None) -> Stat:
    a = ctx.asset
    nm = node_meter(ctx).meter_id
    pv = S.total(nm, "pv") if S.total(nm, "pv") is not None else (S.total(nm, "p") if a.asset_type == "pv" else None)
    x = _w(pv, w, p, f"{nm} pv")
    rating = 1000.0 * (a.inverter_kva if a.inverter_kva is not None else a.pv_kwp)
    # the sun's position belongs to the instant the data were MEASURED: under a replay (benchmark, test bench) the
    # series carry live timestamps, so the service passes the offset back (0 in production)
    elev = sun_elevation(a.latitude, a.longitude, x.index - pd.Timedelta(seconds=p.get("replay_offset_s", 0.0)))
    night = elev < p["night_elevation_deg"]
    vals = x.to_numpy(dtype=float)
    night_ratio = float(np.nanmax(np.clip(vals[night], 0, None)) / rating) if night.any() else 0.0
    day_ratio = float(np.nanmax(np.clip(vals, 0, None)) / rating)
    return Stat(max(night_ratio, day_ratio), "1", [nm], "L10_pv_bounds",
                note=f"max PV / rating {day_ratio:.2f}; at night {night_ratio:.3f}",
                parts={"night": night_ratio, "day": day_ratio})


def l13_device_limits(ctx, S, w, p, fallback=None) -> Stat:
    a = ctx.asset
    meter = node_meter(ctx)
    m = meter.meter_id
    ratios, notes = [], []
    if a.breaker_a is not None:
        for ph in PHASES:
            if S.get(m, "i", ph) is not None:
                ratios.append(float(np.nanmax(_w(S.get(m, "i", ph), w, p, f"{m} i {ph}"))) / a.breaker_a)
        notes.append(f"current vs breaker {a.breaker_a:.0f} A")
    if a.contracted_kw is not None and S.total(m, "p") is not None:
        ratios.append(float(np.nanmax(_w(S.total(m, "p"), w, p, f"{m} p"))) / (1000 * a.contracted_kw))
        notes.append(f"power vs contracted {a.contracted_kw:.1f} kW")
    if not ratios:
        raise NotEvaluable("measurements: current or power of the node meter")
    return Stat(max(ratios), "1", [m], "L13_device_limits", note="; ".join(notes))


# ---------------------------------------------------------------- L3, L8: frequency and energy register
def l3_frequency(ctx, S, w, p, fallback=None) -> Stat:
    nm = node_meter(ctx).meter_id
    f_node = _w(S.total(nm, "f"), w, p, f"{nm} f")
    others = [m.meter_id for m in ctx.meters if m.meter_id != nm and S.total(m.meter_id, "f") is not None]
    if not others:
        raise NotEvaluable("measurements: frequency of a second meter")
    ref = _w(S.total(others[0], "f"), w, p, f"{others[0]} f")
    return Stat(_median((f_node - ref).abs()), "Hz", [nm, others[0]], "L3_frequency",
                note=f"median |f(node) - f({others[0]})| over the window")


def l8_energy_register(ctx, S, w, p, fallback=None) -> Stat:
    meter = node_meter(ctx)
    m = meter.meter_id
    reg = next((ch.channel for ch in meter.channels if ch.kind == "register" and ch.channel.startswith("e_")), None)
    e = _w(S.total(m, reg) if reg else None, w, p, f"{m} {reg}").dropna()
    pw = _w(S.total(m, "p"), w, p, f"{m} p").dropna()
    if len(e) < 2 or len(pw) < 2:
        raise NotEvaluable("measurements: at least two register and power samples in the window")
    if (e.diff().dropna() < 0).any():
        return Stat(float("inf"), "1", [m], "L8_energy_register", note="the energy register went BACKWARDS")
    hours = (e.index[-1] - e.index[0]).total_seconds() / 3600
    expected = float(pw.clip(lower=0).mean()) * hours                     # Wh imported over the same span
    delta = float(e.iloc[-1] - e.iloc[0])
    return Stat((delta - expected) / max(expected, p["balance_floor_w"] * hours), "1", [m], "L8_energy_register",
                note=f"register advanced {delta:.0f} Wh, integrated power {expected:.0f} Wh")


# ---------------------------------------------------------------- L12: thermal loading against ratings
def l12_thermal_loading(ctx, S, w, p, fallback=None) -> Stat:
    bm = next(m for m in ctx.meters if m.meter_id == ctx.boundary.meter_id)
    if any(chd.channel == "loading" for chd in bm.channels):        # 2.4.0: the meter reports its own loading
        ld = _w(S.total(bm.meter_id, "loading"), w, p, f"{bm.meter_id} loading")
        peak = float(np.nanmax(ld))
        return Stat(peak, "1", [bm.meter_id], "L12_thermal_loading", note=f"peak loading {peak:.2f} of rating (reported)")
    branches = ctx.zone.branches if ctx.zone else ctx.supply_path
    br = next(b for b in branches if b.branch_id == bm.location.branch_id)
    P = _w(S.total(bm.meter_id, "p"), w, p, f"{bm.meter_id} p")
    Q = _w(S.total(bm.meter_id, "q"), w, p, f"{bm.meter_id} q")
    s_va = np.sqrt(P ** 2 + Q ** 2)
    if br.sn_kva:
        ratio, what = float(np.nanmax(s_va)) / (1000 * br.sn_kva), f"{br.branch_id} apparent power vs {br.sn_kva:.0f} kVA"
    else:
        v = _w(S.total(bm.meter_id, "v"), w, p, f"{bm.meter_id} v")
        ratio, what = float(np.nanmax(s_va / (3 * v))) / br.max_i_a, f"{br.branch_id} current vs {br.max_i_a:.0f} A"
    return Stat(ratio, "1", [bm.meter_id], "L12_thermal_loading", note=f"peak loading {ratio:.2f} of rating: {what}")


# ---------------------------------------------------------------- 2.4.0: the customer's equipment, completeness
def _own(ctx, S, w, p, chan):
    m = node_meter(ctx).meter_id
    return _w(S.total(m, chan), w, p, f"{m} {chan}")


def l14_battery_energy_balance(ctx, S, w, p, fallback=None) -> Stat:
    """(state-of-charge change x capacity - energy that flowed in) / capacity, over the window's intervals."""
    m = node_meter(ctx).meter_id
    soc = _own(ctx, S, w, p, "soc").dropna()
    if len(soc) < 2:
        raise NotEvaluable("measurements: two state-of-charge samples in the window")
    net = (_own(ctx, S, w, p, "p_charge") - _own(ctx, S, w, p, "p_discharge")).reindex(soc.index)
    dt_h = soc.index.to_series().diff().dt.total_seconds().div(3600).iloc[1:]
    flowed = float((net.iloc[1:] * dt_h).sum())                      # Wh into the battery between the samples
    cap = 1000.0 * ctx.asset.battery_kwh
    stored = float(soc.iloc[-1] - soc.iloc[0]) * cap
    return Stat((stored - flowed) / cap, "1", [m], "L14_battery_energy_balance",
                note=f"state of charge moved {stored:+.0f} Wh, charge minus discharge {flowed:+.0f} Wh")


def l15_charge_availability(ctx, S, w, p, fallback=None) -> Stat:
    """Share of the samples with PV available and the battery not full where it does not charge, against the
    declared bound (a rating-like law: a working charger charges, so no tolerance is learned on events)."""
    m = node_meter(ctx).meter_id
    pv, soc, pc = (_own(ctx, S, w, p, x) for x in ("pv", "soc", "p_charge"))
    eligible = (pv >= p["charge_min_pv_w"]) & (soc <= p["charge_max_soc"])
    if not eligible.any():
        raise NotEvaluable("measurements: no sample with PV available and the battery not full")
    share = float((pc[eligible] <= p["charge_zero_w"]).mean())
    return Stat(share / p["charge_idle_share_max"], "1", [m], "L15_charge_availability",
                note=f"battery idle in {share:.0%} of {int(eligible.sum())} samples with PV and room to charge")


def l16_backup_supply(ctx, S, w, p, fallback=None) -> Stat:
    """Worst unmet share of the backup load during a grid outage with charge left, against the declared bound."""
    m = node_meter(ctx).meter_id
    ga, soc, dem, srv = (_own(ctx, S, w, p, x) for x in ("grid_available", "soc", "backup_demand", "backup_served"))
    eligible = (ga < p["grid_off_below"]) & (soc >= p["backup_min_soc"]) & (dem > 0)
    if not eligible.any():
        raise NotEvaluable("measurements: no outage sample with charge left and a backup demand")
    unmet = float(((dem - srv) / dem)[eligible].clip(lower=0).max())
    return Stat(unmet / p["backup_unmet_max"], "1", [m], "L16_backup_supply",
                note=f"up to {unmet:.0%} of the backup load unmet during the outage")


def l17_pv_neighbours(ctx, S, w, p, fallback=None) -> Stat:
    """Own PV per kWp minus the median of the PV neighbours' PV per kWp, daylight samples, median over the window."""
    a, m = ctx.asset, node_meter(ctx).meter_id
    own = _own(ctx, S, w, p, "pv") / (1000.0 * a.pv_kwp)                # a fraction of the rating
    if a.latitude is not None and a.longitude is not None:
        elev = sun_elevation(a.latitude, a.longitude, own.index - pd.Timedelta(seconds=p.get("replay_offset_s", 0.0)))
        day = np.asarray(elev > p["night_elevation_deg"])
    else:
        day = np.ones(len(own), dtype=bool)
    others, used = [], [m]
    for n in ctx.neighbours:
        if not (n.has_pv and n.meter_id and n.pv_kwp and not n.inferred) or S.total(n.meter_id, "pv") is None:
            continue
        try:
            others.append((_w(S.total(n.meter_id, "pv"), w, p, f"{n.meter_id} pv") / (1000.0 * n.pv_kwp)).reindex(own.index))
            used.append(n.meter_id)
        except NotEvaluable:
            continue
    if len(others) < p["min_neighbours"]:
        raise NotEvaluable(f"measurements: PV of {p['min_neighbours']} neighbours with a known rating")
    ref = pd.concat(others, axis=1).median(axis=1)
    diff = (ref - own)[day]
    if diff.notna().sum() == 0:
        raise NotEvaluable("measurements: no daylight sample in the window")
    # one-sided: only producing LESS than the neighbours speaks for this node's array (review 2026-11-14)
    return Stat(max(0.0, _median(diff)), "1", used, "L17_pv_neighbours",
                note=f"own PV {_median(own[day]):.2f} W/Wp vs neighbours' median {_median(ref[day]):.2f} W/Wp")


def l18_data_completeness(ctx, S, w, p, fallback=None) -> Stat:
    """Share of the expected samples of the node meter's channels that did not arrive, against the declared bound."""
    meter = node_meter(ctx)
    shares = []
    for chdef in meter.channels:
        s = S.get(meter.meter_id, chdef.channel, chdef.phase)
        if s is None:
            shares.append(1.0)                 # declared, never received: entirely missing
            continue
        x = cut(s, w.start, w.end)
        if len(x):
            shares.append(float(x.isna().mean()))
    if not shares:
        raise NotEvaluable("measurements: no series of the node meter in the window")
    share = max(shares)
    return Stat(share / p["missing_share_max"], "1", [meter.meter_id], "L18_data_completeness",
                note=f"up to {share:.0%} of a channel's samples missing")


LAW_FUNCS = {
    "L3_frequency": l3_frequency, "L8_energy_register": l8_energy_register, "L12_thermal_loading": l12_thermal_loading,
    "L1_meter_consistency": l1_meter_consistency, "L2_power_triangle": l2_power_triangle,
    "L4_zone_balance_p": l4_zone_balance_p, "L5_zone_balance_q": l5_zone_balance_q, "L6_branch_kvl": l6_branch_kvl,
    "L7_voltage_sensitivity": l7_voltage_sensitivity, "L10_pv_bounds": l10_pv_bounds,
    "L13_device_limits": l13_device_limits,
    "L14_battery_energy_balance": l14_battery_energy_balance, "L15_charge_availability": l15_charge_availability,
    "L16_backup_supply": l16_backup_supply, "L17_pv_neighbours": l17_pv_neighbours,
    "L18_data_completeness": l18_data_completeness,
}
ONE_SIDED = {"L1_meter_consistency", "L2_power_triangle", "L10_pv_bounds:night", "L10_pv_bounds:day", "L3_frequency",
             "L17_pv_neighbours"}
TOPOLOGICAL = {"L4_zone_balance_p", "L5_zone_balance_q", "L6_branch_kvl", "L7_voltage_sensitivity",
               "L7_voltage_sensitivity:no_impedance"}
RATING_LAWS = {"L13_device_limits", "L12_thermal_loading", "L15_charge_availability", "L16_backup_supply",
               "L18_data_completeness"}   # compared with a declared rating, never learned
