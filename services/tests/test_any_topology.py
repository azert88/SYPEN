"""Plan item 5: the law engine works on a topology it has never seen (NODE_CONTEXT_CONTRACT: "any topology").

A hand-built grid, not SimBench: one external grid, two transformers, a junction meter J that bounds house A's zone
(A and B behind it), and a second LV network (house C) the paths must ignore. The measured series are generated from
the same physics the laws check (LinDistFlow voltage drops, Kirchhoff at the junction), so on consistent data every
network law must hold, and a meter that lies must break the law that compares it with the others.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import energymind_contracts as c
from energymind_physics import load_law_params
from energymind_physics.engine import evaluate
from energymind_physics.series import SeriesSet

LAWS = load_law_params()
IDX = pd.date_range("2026-07-14T17:00:00Z", periods=12, freq="15min")       # 8 baseline steps + 3-step window + 1
SNAP = c.sha256_of({"grid": "two-transformer test"})
R = {"LJ": 0.020, "LA": 0.060, "LB": 0.045, "LC": 0.030}                    # line resistances, ohm
X = {"LJ": 0.010, "LA": 0.012, "LB": 0.010, "LC": 0.008}


def _ch(name, unit):
    return c.MeasuredChannel(channel=name, phase="total", unit=unit)


VPQ = [_ch("v", "V"), _ch("p", "W"), _ch("q", "var")]


def _ctx() -> c.NodeContext:
    br = lambda bid, t, f, to, **kw: c.Branch(branch_id=bid, type=t, from_bus=f, to_bus=to, **kw)   # noqa: E731
    zone = c.ZoneSubgraph(
        buses=[c.BusRef(bus_id=b, vn_kv=kv) for b, kv in (("mv", 20.0), ("lv1", 0.4), ("j", 0.4), ("ha", 0.4),
                                                            ("hb", 0.4), ("lv2", 0.4), ("hc", 0.4))],
        branches=[br("T1", "trafo", "mv", "lv1", r_ohm=0.01, x_ohm=0.04, sn_kva=250),
                  br("T2", "trafo", "mv", "lv2", r_ohm=0.01, x_ohm=0.04, sn_kva=160),
                  br("LJ", "line", "lv1", "j", r_ohm=R["LJ"], x_ohm=X["LJ"], max_i_a=200),
                  br("LA", "line", "j", "ha", r_ohm=R["LA"], x_ohm=X["LA"], max_i_a=60),
                  br("LB", "line", "j", "hb", r_ohm=R["LB"], x_ohm=X["LB"], max_i_a=60),
                  br("LC", "line", "lv2", "hc", r_ohm=R["LC"], x_ohm=X["LC"], max_i_a=60)],
        ext_grids=[c.ExternalGrid(bus_id="mv", vm_pu=1.0)],
        asset_buses={"A": "ha", "B": "hb", "C": "hc"})
    meters = [c.NodeMeter(meter_id="meter:A", location=c.MeterLocation(asset_id="A"), channels=VPQ),
              c.NodeMeter(meter_id="meter:B", location=c.MeterLocation(asset_id="B"), channels=VPQ),
              c.NodeMeter(meter_id="meter:J", location=c.MeterLocation(bus_id="j", branch_id="LJ"), role="junction",
                          channels=VPQ)]
    return c.NodeContext(
        asset=c.NodeAsset(asset_id="A", asset_type="house", bus_id="ha"), meters=meters,
        boundary=c.Boundary(meter_id="meter:J", zone_members=["A", "B"], fully_metered=True),
        supply_path=[b for b in zone.branches if b.branch_id in ("LA", "LJ", "T1")],
        neighbours=[c.NodeNeighbour(asset_id="B", meter_id="meter:B", relation="SAME_SECTION", same_zone=True,
                                    has_independent_meter=True)],
        zone=zone, topology_snapshot_id="G-two", snapshot_hash=SNAP)


def _series(*, lie=None, seed=5) -> dict:
    """Consistent measurements from the physics: Kirchhoff at J, LinDistFlow drop from J to each house."""
    rng = np.random.default_rng(seed)
    pa, pb = 2500 + 1500 * rng.random(len(IDX)), 1800 + 1200 * rng.random(len(IDX))
    qa, qb = 0.2 * pa, 0.25 * pb
    vj = 229.0 + rng.normal(0, 0.3, len(IDX))
    va = vj - (R["LA"] * pa + X["LA"] * qa) / (3 * vj)
    vb = vj - (R["LB"] * pb + X["LB"] * qb) / (3 * vj)
    s = {("meter:A", "v", "total"): va, ("meter:A", "p", "total"): pa, ("meter:A", "q", "total"): qa,
         ("meter:B", "v", "total"): vb, ("meter:B", "p", "total"): pb, ("meter:B", "q", "total"): qb,
         ("meter:J", "v", "total"): vj, ("meter:J", "p", "total"): pa + pb, ("meter:J", "q", "total"): qa + qb}
    if lie == "a_power_halved":                        # A's meter reports half its power from the window onwards
        s[("meter:A", "p", "total")] = np.where(np.arange(len(IDX)) >= 8, pa * 0.5, pa)
    if lie == "a_voltage_bias":                        # A's voltage sensor reads 6 V high from the window onwards
        s[("meter:A", "v", "total")] = np.where(np.arange(len(IDX)) >= 8, va + 6.0, va)
    return {k: pd.Series(v, index=IDX) for k, v in s.items()}


def _tol() -> dict:
    t = lambda h: {"*": {"center": 0.0, "lo": -h, "hi": h, "half_width": h}}   # noqa: E731
    return {"snapshot_hash": SNAP, "laws": {"L4_zone_balance_p": t(0.01), "L5_zone_balance_q": t(0.01),
                                            "L6_branch_kvl": t(0.3), "L7_voltage_sensitivity": t(0.3)}}


def _run(series, tol=None) -> dict[str, c.LawResult]:
    class Src:
        def series(self, meters, start, end):
            return SeriesSet(series)
    ctx = _ctx()
    req = c.LawRequest(asset_id="A", window_id="W", start=IDX[8].to_pydatetime(), end=IDX[11].to_pydatetime(),
                       context=ctx, scope_token="t", idempotency_key="k")
    return {r.law_id: r for r in evaluate(req, Src(), tol if tol is not None else _tol(), LAWS).results}


NETWORK_LAWS = ("L4_zone_balance_p", "L5_zone_balance_q", "L6_branch_kvl", "L7_voltage_sensitivity")


def test_on_consistent_data_every_network_law_holds_on_a_new_topology():
    out = _run(_series())
    assert {law: out[law].status for law in NETWORK_LAWS} == dict.fromkeys(NETWORK_LAWS, "verified"), \
        {law: (out[law].status, out[law].missing, out[law].check.note) for law in NETWORK_LAWS}


def test_a_meter_under_reporting_power_breaks_kirchhoff_at_the_junction():
    out = _run(_series(lie="a_power_halved"))
    assert out["L4_zone_balance_p"].status == "violated"


def test_a_biased_voltage_sensor_breaks_the_cable_drop_and_the_sensitivity_laws():
    out = _run(_series(lie="a_voltage_bias"))
    assert out["L6_branch_kvl"].status == "violated" and out["L7_voltage_sensitivity"].status == "violated"
    assert out["L4_zone_balance_p"].status == "verified"          # its power is honest: Kirchhoff still holds


def test_tolerances_of_another_topology_are_never_used_here():
    other = {**_tol(), "snapshot_hash": c.sha256_of({"grid": "somewhere else"})}
    out = _run(_series(), other)
    assert all(out[law].status == "not_applicable" for law in NETWORK_LAWS)
