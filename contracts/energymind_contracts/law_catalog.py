"""The physical laws of the investigation and what each needs from a `NodeContext` (contract 2.2.0).

`law_requirements(ctx)` -> {law_id: (missing, fallback)}: an empty `missing` means the law can be evaluated from what the
context declares (the measurements may still turn out unusable: the physics service then says so). `fallback` names a
weaker way the law is evaluated when its best input is absent; the agent lets such a result support a cause, never rule
one out. Used by the agent (to plan) and by the physics service (to evaluate), so both agree on what is checkable.

Thresholds are never here: callers pass them (e.g. `min_neighbours` from their versioned configuration).
"""
from __future__ import annotations

from dataclasses import dataclass

from .context import NodeContext, NodeMeter, shared_path_impedance


@dataclass(frozen=True)
class LawSpec:
    title: str
    source: str            # physics_laws.md reference


LAWS: dict[str, LawSpec] = {
    "L1_meter_consistency": LawSpec("Apparent power equals voltage times current on each phase of the node's meter", "L1"),
    "L2_power_triangle": LawSpec("Active, reactive and apparent power are consistent (S >= sqrt(P^2 + Q^2))", "L2"),
    "L3_frequency": LawSpec("Every meter of one area reports the same frequency", "L3"),
    "L4_zone_balance_p": LawSpec("Active power at the boundary meter equals the zone's metered powers plus losses", "L4"),
    "L5_zone_balance_q": LawSpec("Reactive power balances the same way", "L5"),
    "L6_branch_kvl": LawSpec("Voltage drop from the boundary meter to the node matches the cable impedance and flows", "L6"),
    "L7_voltage_sensitivity": LawSpec("Neighbours' voltages move as the shared supply path predicts", "L7"),
    "L8_energy_register": LawSpec("The energy register advances as the integral of active power", "L8"),
    "L9_load_voltage_coupling": LawSpec("Consumption follows voltage as the declared load model predicts", "L9"),
    "L10_pv_bounds": LawSpec("PV output is zero at night and below the installation's rating and clear-sky bound", "L10"),
    "L12_thermal_loading": LawSpec("Flows on the node's supply path stay within the transformer and cable ratings", "L12"),
    "L13_device_limits": LawSpec("Current and power stay within the breaker and contracted power", "L13"),
    # 2.4.0: the customer's own equipment and the completeness of the data
    "L14_battery_energy_balance": LawSpec("The battery's state of charge changes as its charge minus discharge energy", "L14"),
    "L15_charge_availability": LawSpec("With PV available and the battery not full, the battery charges", "L15"),
    "L16_backup_supply": LawSpec("During a grid outage, a battery with charge left serves the backup load", "L16"),
    "L17_pv_neighbours": LawSpec("PV output per installed kWp follows the neighbours' PV per kWp", "L17"),
    "L18_data_completeness": LawSpec("The node's meter reports every expected sample", "L18"),
}


def _meter_of(ctx: NodeContext, asset_id: str) -> NodeMeter | None:
    return next((m for m in ctx.meters if m.location.asset_id == asset_id), None)


def _phases(m: NodeMeter | None, channel: str) -> set[str]:
    return {ch.phase for ch in (m.channels if m else []) if ch.channel == channel}


def _has(m: NodeMeter | None, channel: str) -> bool:
    return bool(_phases(m, channel))


def _derived_within(m: NodeMeter | None, channels: set[str]) -> list[str]:
    """Channels of the relation that the meter computes only from other channels of the same relation."""
    return sorted({ch.channel for ch in (m.channels if m else [])
                   if ch.channel in channels and ch.derived_from and set(ch.derived_from) <= channels})


def _same_phase(m: NodeMeter | None, *channels: str) -> bool:
    common = None
    for ch in channels:
        common = _phases(m, ch) if common is None else common & _phases(m, ch)
    return bool(common)


def _node_meter_missing(ctx: NodeContext) -> list[str]:
    return [] if _meter_of(ctx, ctx.asset.asset_id) else ["meters: the node's own meter"]


def _zone_balance(ctx: NodeContext, channel: str) -> list[str]:
    b = ctx.boundary
    if b is None:
        return ["boundary: the nearest upstream meter and its zone"]
    miss = []
    bm = next((m for m in ctx.meters if m.meter_id == b.meter_id), None)
    if not _has(bm, channel):
        miss.append(f"boundary meter {b.meter_id}: channel {channel}")
    if not b.zone_members:
        miss.append("boundary.zone_members")
    if b.fully_metered is not True:
        miss.append("boundary: zone fully metered (every member has its own meter)")
    for member in b.zone_members:
        if not _has(_meter_of(ctx, member), channel):
            miss.append(f"meter of zone member {member}: channel {channel}")
    return miss


def _path_to(ctx: NodeContext, bus: str) -> list | None:
    """Prefix of the supply path from the node up to `bus` (None if the path never reaches it)."""
    out = []
    for br in ctx.supply_path:
        out.append(br)
        if bus in (br.from_bus, br.to_bus):
            return out
    return None


def law_requirements(ctx: NodeContext, *, min_neighbours: int = 2) -> dict[str, tuple[list[str], str | None]]:
    node = _meter_of(ctx, ctx.asset.asset_id)
    own = _node_meter_missing(ctx)
    out: dict[str, tuple[list[str], str | None]] = {}

    def meter_law(chs: set[str]) -> list[str]:
        if own:
            return own
        if not _same_phase(node, *sorted(chs)):
            return [f"node meter: {', '.join(sorted(chs))} on the same phase"]
        derived = _derived_within(node, chs)
        return [f"node meter: {', '.join(derived)} computed from the other channels of this relation "
                "(the law cannot fail, so it is not evidence)"] if derived else []

    out["L1_meter_consistency"] = (meter_law({"v", "i", "s"}), None)
    out["L2_power_triangle"] = (meter_law({"p", "q", "s"}), None)
    others_f = [m for m in ctx.meters if m is not node and _has(m, "f")]
    out["L3_frequency"] = (own or [x for x, ok in (("node meter: channel f", _has(node, "f")),
                                                   ("a second meter with channel f", bool(others_f))) if not ok], None)
    out["L4_zone_balance_p"] = (_zone_balance(ctx, "p"), None)
    out["L5_zone_balance_q"] = (_zone_balance(ctx, "q"), None)

    kvl: list[str] = list(own)
    b = ctx.boundary
    bm = next((m for m in ctx.meters if b and m.meter_id == b.meter_id), None)
    if b is None or bm is None or bm.location.bus_id is None:
        kvl.append("boundary: a meter located on a bus")
    else:
        path = _path_to(ctx, bm.location.bus_id)
        if not path:
            kvl.append("supply_path: from the node to the boundary meter's bus")
        elif any(br.r_ohm is None or br.x_ohm is None for br in path):
            kvl.append("supply_path: r_ohm and x_ohm of every branch up to the boundary meter")
        if not _has(bm, "v"):
            kvl.append(f"boundary meter {bm.meter_id}: channel v")
    if node and not _has(node, "v"):
        kvl.append("node meter: channel v")
    if ctx.zone is None or not ctx.zone.asset_buses:
        kvl.append("zone: subgraph with the assets' buses (to compute branch flows)")
    kvl += [m for m in _zone_balance(ctx, "p") if not m.startswith("boundary:")]
    out["L6_branch_kvl"] = (kvl, None)

    usable, with_rx = 0, 0
    for n in ctx.neighbours:
        if n.inferred or not n.meter_id or n.has_independent_meter is False:
            continue
        nm = next((m for m in ctx.meters if m.meter_id == n.meter_id), None)
        if not _has(nm, "v"):
            continue
        usable += 1
        if (n.r_common_ohm is not None and n.x_common_ohm is not None) or shared_path_impedance(ctx, n.asset_id):
            with_rx += 1
    # L7 has two models (found 2026-11-11): the FULL LinDistFlow prediction needs exactly what L6 needs (boundary
    # voltage, zone impedances, the members' flows) and no neighbour; without it, the fallback compares the node's
    # voltage change with its neighbours' median and needs `min_neighbours` of them (tolerance key "no_impedance")
    l7: list[str] = list(own)
    if node and not _has(node, "v"):
        l7.append("node meter: channel v")
    if l7:
        out["L7_voltage_sensitivity"] = (l7, None)
    elif not kvl:
        out["L7_voltage_sensitivity"] = ([], None)
    elif usable >= min_neighbours:
        out["L7_voltage_sensitivity"] = ([], "no_impedance")
    else:
        out["L7_voltage_sensitivity"] = (
            [f"either the zone model ({'; '.join(kvl)}) or {min_neighbours} verified neighbours with a described "
             f"voltage meter (have {usable})"], None)

    reg = any(ch.kind == "register" and ch.channel.startswith("e_") for ch in (node.channels if node else []))
    out["L8_energy_register"] = (own or [x for x, ok in (("node meter: an energy register channel", reg),
                                                         ("node meter: channel p", _has(node, "p"))) if not ok], None)
    out["L9_load_voltage_coupling"] = (own or [x for x, ok in (("asset.load_model", ctx.asset.load_model is not None),
                                                               ("node meter: channels v and p",
                                                                _has(node, "v") and _has(node, "p"))) if not ok], None)
    a = ctx.asset
    pv_channel = _has(node, "pv") or (a.asset_type == "pv" and _has(node, "p"))
    out["L10_pv_bounds"] = (own or [x for x, ok in (
        ("asset.pv_kwp or asset.inverter_kva", a.pv_kwp is not None or a.inverter_kva is not None),
        ("asset.latitude and asset.longitude", a.latitude is not None and a.longitude is not None),
        ("node meter: a PV generation channel", pv_channel)) if not ok], None)
    thermal: list[str] = []
    if bm is not None and _has(bm, "loading"):
        pass                     # 2.4.0: the meter reports its loading as a fraction of the rating: nothing else needed
    elif b is None or bm is None:
        thermal.append("boundary: a meter whose flow can be compared with a rating")
    else:
        if not (_has(bm, "p") and _has(bm, "q")):
            thermal.append(f"boundary meter {bm.meter_id}: channels p and q")
        rated = [br for br in (ctx.zone.branches if ctx.zone else ctx.supply_path)
                 if br.branch_id == bm.location.branch_id and (br.sn_kva or br.max_i_a)]
        if not rated:
            thermal.append("the boundary meter's branch with its rating (sn_kva or max_i_a)")
        elif rated[0].max_i_a and not rated[0].sn_kva and not _has(bm, "v"):
            thermal.append(f"boundary meter {bm.meter_id}: channel v (to turn power into current)")
    out["L12_thermal_loading"] = (thermal, None)
    limits = (a.breaker_a is not None and _has(node, "i")) or (a.contracted_kw is not None and _has(node, "p"))
    out["L13_device_limits"] = (own or ([] if limits else
                                        ["asset.breaker_a with channel i, or asset.contracted_kw with channel p"]), None)
    # ---- 2.4.0: battery, PV neighbours, completeness
    def needs(*chs: str) -> list[str]:
        return own or [f"node meter: channel {ch}" for ch in chs if not _has(node, ch)]

    out["L14_battery_energy_balance"] = (needs("soc", "p_charge", "p_discharge")
                                         + ([] if own or a.battery_kwh is not None else ["asset.battery_kwh"]), None)
    out["L15_charge_availability"] = (needs("pv", "soc", "p_charge"), None)
    out["L16_backup_supply"] = (needs("grid_available", "soc", "backup_demand", "backup_served"), None)
    pv_neigh = [n for n in ctx.neighbours if n.has_pv and n.pv_kwp and n.meter_id and not n.inferred
                and _has(next((m for m in ctx.meters if m.meter_id == n.meter_id), None), "pv")]
    l17 = needs("pv") + ([] if own or a.pv_kwp else ["asset.pv_kwp"])
    if not own and len(pv_neigh) < min_neighbours:
        l17.append(f"{min_neighbours} verified PV neighbours with a pv channel and pv_kwp (have {len(pv_neigh)})")
    out["L17_pv_neighbours"] = (l17, None)
    out["L18_data_completeness"] = (own or ([] if node and node.channels else ["node meter: any channel"]), None)
    return out


__all__ = ["LAWS", "LawSpec", "law_requirements"]
