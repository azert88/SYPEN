"""Laws the published dataset cannot exercise (no frequency, no energy register) and the thermal rating law, tested on
synthetic meters that declare what they measure. A law on data it does not have is not applicable, never 'passed'."""
from __future__ import annotations

import numpy as np
import pandas as pd

import energymind_contracts as c
from energymind_physics import load_law_params
from energymind_physics.engine import evaluate
from energymind_physics.series import SeriesSet

LAWS = load_law_params()
IDX = pd.date_range("2026-07-14T17:00:00Z", periods=5, freq="15min")


def _run(ctx, series, tol=None):
    class Src:
        def series(self, meters, start, end):
            return SeriesSet(series)
    req = c.LawRequest(asset_id=ctx.asset.asset_id, window_id="W", start=IDX[1].to_pydatetime(),
                       end=IDX[4].to_pydatetime(), context=ctx, scope_token="t", idempotency_key="k")
    return {r.law_id: r for r in evaluate(req, Src(), tol or {"laws": {}}, LAWS).results}


def _ch(name, unit, kind="mean", phase="total"):
    return c.MeasuredChannel(channel=name, phase=phase, unit=unit, kind=kind)


def _ctx(node_channels, *, others=(), boundary=None, branches=()):
    meters = [c.NodeMeter(meter_id="meter:X", location=c.MeterLocation(asset_id="X"), channels=node_channels,
                          cadence_s=900), *others]
    return c.NodeContext(asset=c.NodeAsset(asset_id="X", asset_type="house"), meters=meters, boundary=boundary,
                         supply_path=list(branches))


def test_frequency_mismatch_between_two_meters_breaks_l3():
    other = c.NodeMeter(meter_id="meter:Y", location=c.MeterLocation(asset_id="Y"), channels=[_ch("f", "Hz")])
    ctx = _ctx([_ch("f", "Hz")], others=[other])
    tol = {"laws": {"L3_frequency": {"*": {"center": 0.0, "lo": 0.0, "hi": 0.02, "half_width": 0.02}}}}
    same = {("meter:X", "f", "total"): pd.Series(50.0, index=IDX), ("meter:Y", "f", "total"): pd.Series(50.0, index=IDX)}
    assert _run(ctx, same, tol)["L3_frequency"].status == "verified"
    stuck = {**same, ("meter:X", "f", "total"): pd.Series(7.688, index=IDX)}          # the bench meter of physics_laws.md
    assert _run(ctx, stuck, tol)["L3_frequency"].status == "violated"


def _register_case(e_values, p_w=1000.0):
    ctx = _ctx([_ch("p", "W"), _ch("e_import", "Wh", kind="register")])
    series = {("meter:X", "p", "total"): pd.Series(p_w, index=IDX),
              ("meter:X", "e_import", "total"): pd.Series(e_values, index=IDX, dtype=float)}
    tol = {"laws": {"L8_energy_register": {"*": {"center": 0.0, "lo": -0.05, "hi": 0.05, "half_width": 0.05}}}}
    return _run(ctx, series, tol)["L8_energy_register"]


def test_an_energy_register_must_follow_the_integral_of_power():
    honest = np.cumsum([0, 250, 250, 250, 250]) + 10_000            # 1 kW for 15 min = 250 Wh per step
    assert _register_case(honest).status == "verified"
    stuck = [10_000] * 5                                              # the register does not move while power flows
    assert _register_case(stuck).status == "violated"


def test_an_energy_register_going_backwards_is_violated_without_a_number():
    r = _register_case([10_000, 10_250, 10_100, 10_350, 10_600])
    assert r.status == "violated" and r.check.observed is None and "BACKWARDS" in r.check.note


def _thermal(p_w):
    bm = c.NodeMeter(meter_id="meter:T", location=c.MeterLocation(bus_id="b1", branch_id="TR"), role="transformer",
                     channels=[_ch("p", "W"), _ch("q", "var")])
    tr = c.Branch(branch_id="TR", type="trafo", from_bus="b0", to_bus="b1", sn_kva=160)
    ctx = _ctx([_ch("v", "V")], others=[bm], boundary=c.Boundary(meter_id="meter:T", zone_members=["X"]), branches=[tr])
    series = {("meter:T", "p", "total"): pd.Series(p_w, index=IDX), ("meter:T", "q", "total"): pd.Series(0.0, index=IDX)}
    return _run(ctx, series)["L12_thermal_loading"]


def test_an_overloaded_transformer_breaks_the_thermal_law_against_its_rating():
    assert _thermal(120_000.0).status == "verified"                   # 120 kVA on 160 kVA
    over = _thermal(190_000.0)
    assert over.status == "violated" and over.check.observed > 1.0     # rating, never a learned tolerance


def test_without_a_rating_the_thermal_law_is_not_applicable():
    bm = c.NodeMeter(meter_id="meter:T", location=c.MeterLocation(bus_id="b1", branch_id="TR"),
                     channels=[_ch("p", "W"), _ch("q", "var")])
    ctx = _ctx([], others=[bm], boundary=c.Boundary(meter_id="meter:T", zone_members=["X"]),
               branches=[c.Branch(branch_id="TR", type="trafo", from_bus="b0", to_bus="b1")])
    r = _run(ctx, {})["L12_thermal_loading"]
    assert r.status == "not_applicable" and any("rating" in m for m in r.missing)
