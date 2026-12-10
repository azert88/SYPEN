"""What each physical law needs from a node context, decided from the context alone (shared by the agent's planning and
the physics service, so they never disagree about what can be checked)."""
from __future__ import annotations

import json
from pathlib import Path

import energymind_contracts as c
from energymind_contracts.law_catalog import LAWS, law_requirements

EX = Path(__file__).resolve().parents[1] / "examples"


def _full() -> c.NodeContext:
    return c.NodeContext.model_validate(json.loads((EX / "26_node_context.json").read_text(encoding="utf-8")))


def _minimal() -> c.NodeContext:
    return c.LawRequest.model_validate(json.loads((EX / "29_law_request.json").read_text(encoding="utf-8"))).context


def test_every_law_is_judged():
    req = law_requirements(_full())
    assert set(req) == set(LAWS)


def test_full_context_unlocks_the_network_laws():
    req = law_requirements(_full())
    applicable = {law for law, (missing, _) in req.items() if not missing}
    assert {"L1_meter_consistency", "L2_power_triangle", "L4_zone_balance_p", "L5_zone_balance_q", "L6_branch_kvl",
            "L7_voltage_sensitivity", "L8_energy_register", "L9_load_voltage_coupling",
            "L13_device_limits"} <= applicable
    assert req["L10_pv_bounds"][0] and req["L3_frequency"][0]       # no PV, no frequency channel: not checkable


def test_minimal_context_still_allows_the_node_meter_laws_and_names_what_blocks_the_rest():
    req = law_requirements(_minimal())
    assert not req["L1_meter_consistency"][0] and not req["L2_power_triangle"][0]
    for law in ("L4_zone_balance_p", "L6_branch_kvl", "L7_voltage_sensitivity", "L13_device_limits"):
        assert req[law][0], law
    assert any("boundary" in m for m in req["L4_zone_balance_p"][0])


def test_identity_only_context_blocks_everything_with_a_reason():
    req = law_requirements(c.NodeContext(asset=c.NodeAsset(asset_id="H1", asset_type="house")))
    assert all(missing for missing, _ in req.values())


def test_a_zone_not_fully_metered_blocks_the_balance():
    ctx = _full()
    part = ctx.model_copy(update={"boundary": ctx.boundary.model_copy(update={"fully_metered": False})})
    assert any("fully metered" in m for m in law_requirements(part)["L4_zone_balance_p"][0])


def test_voltage_sensitivity_falls_back_without_impedances():
    ctx = _full()
    stripped = ctx.model_copy(update={"zone": None, "neighbours": [
        n.model_copy(update={"r_common_ohm": None, "x_common_ohm": None}) for n in ctx.neighbours]})
    missing, fallback = law_requirements(stripped)["L7_voltage_sensitivity"]
    assert missing == [] and fallback == "no_impedance"


def test_inferred_neighbours_never_count():
    ctx = _full().model_copy(update={"zone": None})        # the neighbour fallback (the zone model needs no neighbour)
    inferred = ctx.model_copy(update={"neighbours": [n.model_copy(update={"inferred": True}) for n in ctx.neighbours]})
    assert law_requirements(inferred)["L7_voltage_sensitivity"][0]


def test_the_minimum_neighbour_count_is_the_callers_choice():
    no_zone = _full().model_copy(update={"zone": None})     # the neighbour fallback (the zone model needs no neighbour)
    assert law_requirements(no_zone, min_neighbours=3)["L7_voltage_sensitivity"][0]


def test_a_relation_between_a_channel_and_its_own_sources_is_not_evidence():
    ctx = _full()
    node = next(m for m in ctx.meters if m.meter_id == "meter:H12")
    chans = [ch.model_copy(update={"derived_from": ["p", "q"]}) if ch.channel == "s" else ch for ch in node.channels]
    derived = ctx.model_copy(update={"meters": [node.model_copy(update={"channels": chans}) if m is node else m
                                                for m in ctx.meters]})
    req = law_requirements(derived)
    assert any("cannot fail" in m for m in req["L2_power_triangle"][0])       # s computed from p, q
    assert req["L1_meter_consistency"][0] == []                                 # s vs v*i: v, i are not its sources


# ---------------------------------------------------------------- L7 follows what its model needs (found 2026-11-11)
def _two_house_zone(with_zone=True):
    """House A behind junction meter J with one neighbour B: a small zone the full L7 model handles without neighbours."""
    vpq = [c.MeasuredChannel(channel=ch, phase="total", unit=u) for ch, u in (("v", "V"), ("p", "W"), ("q", "var"))]
    br = lambda bid, f, t: c.Branch(branch_id=bid, type="line", from_bus=f, to_bus=t, r_ohm=0.05, x_ohm=0.01)  # noqa: E731
    zone = c.ZoneSubgraph(buses=[c.BusRef(bus_id=b) for b in ("lv", "j", "ha", "hb")],
                          branches=[br("LJ", "lv", "j"), br("LA", "j", "ha"), br("LB", "j", "hb")],
                          ext_grids=[c.ExternalGrid(bus_id="lv")], asset_buses={"A": "ha", "B": "hb"})
    meters = [c.NodeMeter(meter_id="meter:A", location=c.MeterLocation(asset_id="A"), channels=vpq),
              c.NodeMeter(meter_id="meter:B", location=c.MeterLocation(asset_id="B"), channels=vpq),
              c.NodeMeter(meter_id="meter:J", location=c.MeterLocation(bus_id="j", branch_id="LJ"), channels=vpq)]
    return c.NodeContext(asset=c.NodeAsset(asset_id="A", asset_type="house"), meters=meters,
                         boundary=c.Boundary(meter_id="meter:J", zone_members=["A", "B"], fully_metered=True),
                         supply_path=[b for b in zone.branches if b.branch_id in ("LA", "LJ")],
                         neighbours=[c.NodeNeighbour(asset_id="B", meter_id="meter:B", relation="SAME_SECTION",
                                                     has_independent_meter=True)],
                         zone=zone if with_zone else None)


def test_the_full_l7_model_needs_the_zone_not_two_neighbours():
    missing, fallback = law_requirements(_two_house_zone(), min_neighbours=2)["L7_voltage_sensitivity"]
    assert missing == [] and fallback is None


def test_without_the_zone_l7_falls_back_to_neighbours_or_names_both_ways_to_unlock_it():
    ctx = _two_house_zone(with_zone=False)
    missing, _ = law_requirements(ctx, min_neighbours=2)["L7_voltage_sensitivity"]
    assert any("neighbours" in m for m in missing) and any("zone" in m for m in missing)
    missing, fallback = law_requirements(ctx, min_neighbours=1)["L7_voltage_sensitivity"]
    assert missing == [] and fallback == "no_impedance"
