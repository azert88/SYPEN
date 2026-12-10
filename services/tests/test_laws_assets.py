"""Contract 2.4.0 laws in the law engine: battery energy balance (L14), charge availability (L15), backup supply (L16),
PV against the neighbours (L17), data completeness (L18), and the transformer's own loading channel (L12)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import energymind_contracts as c
from energymind_physics import load_law_params
from energymind_physics.engine import _decide, evaluate_stats
from energymind_physics.laws import Window
from energymind_physics.series import SeriesSet

P = load_law_params()
TZ = "Africa/Tunis"
T0 = pd.Timestamp("2018-07-14 12:00", tz=TZ)          # daylight in Tunis
IDX = pd.date_range(T0, periods=4, freq="15min")
W = Window(IDX[0], IDX[-1] + pd.Timedelta(minutes=15), IDX[0] - pd.Timedelta(hours=2))


def ch(name, unit="W"):
    return c.MeasuredChannel(channel=name, phase="total", unit=unit)


def ctx(channels, *, battery_kwh=10.0, pv_kwp=5.0, neighbours=(), boundary=()) -> c.NodeContext:
    meters = [c.NodeMeter(meter_id="meter:h1", location=c.MeterLocation(asset_id="h1"), channels=[ch(x) for x in channels])]
    neigh = []
    for n, kwp in neighbours:
        meters.append(c.NodeMeter(meter_id=f"meter:{n}", location=c.MeterLocation(asset_id=n), channels=[ch("pv")]))
        neigh.append(c.NodeNeighbour(asset_id=n, meter_id=f"meter:{n}", relation="SAME_SECTION", has_pv=True,
                                     has_independent_meter=True, inferred=False, pv_kwp=kwp))
    bnd = None
    if boundary:
        meters.append(c.NodeMeter(meter_id="meter:T", location=c.MeterLocation(bus_id="b0", branch_id="t0"),
                                  channels=[ch(x, "1") for x in boundary]))
        bnd = c.Boundary(meter_id="meter:T", zone_members=["h1"])
    asset = c.NodeAsset(asset_id="h1", asset_type="house", battery_kwh=battery_kwh, pv_kwp=pv_kwp, latitude=36.81,
                        longitude=10.18)
    return c.NodeContext(asset=asset, meters=meters, neighbours=neigh, boundary=bnd)


def series(**by_channel) -> SeriesSet:
    out = {}
    for key, vals in by_channel.items():
        meter, chan = key.split("__") if "__" in key else ("meter:h1", key)
        out[(meter, chan, "total")] = pd.Series(vals, index=IDX, dtype=float)
    return SeriesSet(out)


def law(context, S, law_id, tol=None):
    got = evaluate_stats(context, S, W, P)[law_id]
    return got if isinstance(got, list) else _decide(law_id, got, tol, "h1", context)


BATT = ["v", "p", "pv", "soc", "p_charge", "p_discharge", "grid_available", "backup_demand", "backup_served"]


def test_charge_availability_is_violated_when_pv_is_there_and_the_battery_does_not_charge():
    k = ctx(BATT)
    bad = series(pv=[3000] * 4, soc=[0.5] * 4, p_charge=[0] * 4)
    good = series(pv=[3000] * 4, soc=[0.5, 0.55, 0.6, 0.65], p_charge=[2000] * 4)
    assert law(k, bad, "L15_charge_availability").status == "violated"
    assert law(k, good, "L15_charge_availability").status == "verified"
    assert any("PV" in m for m in law(k, series(pv=[0] * 4, soc=[0.5] * 4, p_charge=[0] * 4),
                                      "L15_charge_availability"))      # nothing eligible: not evaluable, reason given


def test_backup_supply_is_violated_when_an_outage_leaves_the_backup_load_unmet():
    k = ctx(BATT)
    out = dict(grid_available=[0] * 4, soc=[0.8] * 4, backup_demand=[500] * 4)
    assert law(k, series(**out, backup_served=[0] * 4), "L16_backup_supply").status == "violated"
    assert law(k, series(**out, backup_served=[500] * 4), "L16_backup_supply").status == "verified"
    no_outage = law(k, series(**{**out, "grid_available": [1] * 4}, backup_served=[0] * 4), "L16_backup_supply")
    assert isinstance(no_outage, list) and "outage" in no_outage[0]


def test_battery_energy_balance_measures_soc_against_the_energy_that_flowed():
    k = ctx(BATT, battery_kwh=10.0)
    soc = [0.50, 0.55, 0.60, 0.65]                                     # +1.5 kWh over three intervals of 15 min
    st = evaluate_stats(k, series(soc=soc, p_charge=[2000] * 4, p_discharge=[0] * 4), W, P)["L14_battery_energy_balance"]
    assert abs(st.value) < 1e-9
    st0 = evaluate_stats(k, series(soc=soc, p_charge=[0] * 4, p_discharge=[0] * 4), W, P)["L14_battery_energy_balance"]
    assert st0.value == pytest.approx(0.15)                            # 15 % of capacity unaccounted for


def test_pv_neighbours_compares_output_per_kwp_with_the_neighbours():
    k = ctx(["pv"], pv_kwp=5.0, neighbours=[("h2", 5.0), ("h3", 10.0)])
    S = series(pv=[1000] * 4, **{"meter:h2__pv": [3000] * 4, "meter:h3__pv": [6000] * 4})
    st = evaluate_stats(k, S, W, P)["L17_pv_neighbours"]
    assert st.value == pytest.approx(0.6 - 0.2) and set(st.meters) >= {"meter:h2", "meter:h3"}   # the shortfall
    assert isinstance(evaluate_stats(ctx(["pv"], neighbours=[("h2", 5.0)]), S, W, P)["L17_pv_neighbours"], list)


def test_data_completeness_counts_missing_samples():
    k = ctx(["v", "p"])
    assert law(k, series(v=[230] * 4, p=[100] * 4), "L18_data_completeness").status == "verified"
    gap = law(k, series(v=[230, np.nan, np.nan, 230], p=[100, np.nan, np.nan, 100]), "L18_data_completeness")
    assert gap.status == "violated"


def test_a_transformer_loading_channel_is_compared_with_its_rating():
    k = ctx(["p"], boundary=("loading",))
    assert law(k, series(**{"meter:T__loading": [0.9, 1.2, 1.1, 0.8]}), "L12_thermal_loading").status == "violated"
    assert law(k, series(**{"meter:T__loading": [0.4] * 4}), "L12_thermal_loading").status == "verified"


def test_a_house_without_a_battery_gets_not_applicable_naming_the_channel():
    got = evaluate_stats(ctx(["v", "p"]), series(v=[230] * 4, p=[1] * 4), W, P)
    for k in ("L14_battery_energy_balance", "L15_charge_availability", "L16_backup_supply"):
        assert isinstance(got[k], list) and any("soc" in m for m in got[k]), k


# ---------------------------------------------------------------- on the ML owner's injected source
from energymind_services.settings import CONFIGS, load_dataset_config, measured_path  # noqa: E402

INJ = load_dataset_config(str(CONFIGS / "dataset_injected.yaml"))


@pytest.mark.skipif(not measured_path(INJ).exists(), reason="the injected table is not on this machine")
def test_on_the_injected_source_a_battery_house_can_be_checked_and_a_plain_one_says_why_not():
    from energymind_contracts.law_catalog import law_requirements
    from energymind_services.data.feeder_data import FeederData
    from energymind_services.lawdata.adapters import SimbenchContextSource
    d = FeederData.load(INJ)
    src = SimbenchContextSource(d, INJ)
    plain, battery = src.context("house_01"), src.context("house_02")
    assert battery.asset.battery_kwh == 10.24 and plain.asset.battery_kwh is None
    rp, rb = law_requirements(plain), law_requirements(battery)
    for law_id in ("L14_battery_energy_balance", "L15_charge_availability", "L16_backup_supply"):
        assert any("soc" in m for m in rp[law_id][0]) and rb[law_id][0] == [], law_id
    assert rb["L17_pv_neighbours"][0] == [] and rb["L12_thermal_loading"][0] == []


def test_laws_with_a_declared_bound_are_never_learned_and_a_learned_width_has_its_floor(monkeypatch):
    import energymind_services.lawdata.calibrate as cal
    from energymind_physics.laws import RATING_LAWS, Stat
    stats = {"L18_data_completeness": Stat(0.5, "1", ["m"], "L18_data_completeness"),
             "L14_battery_energy_balance": Stat(0.0, "1", ["m"], "L14_battery_energy_balance")}
    monkeypatch.setattr(cal, "evaluate_stats", lambda ctx, S, w, p: stats)

    class Src:
        def series(self, meters, a, b):
            return SeriesSet()

    k = ctx(["v"])
    t = cal.learn_tolerances_from({"h1": k}, Src(), IDX[0], IDX[0] + pd.Timedelta(days=3), pd.Timedelta(minutes=15),
                                  {**P, "windows_per_node": 30})
    assert not set(t["laws"]) & RATING_LAWS
    assert t["laws"]["L14_battery_energy_balance"]["*"]["half_width"] >= P["min_half_width"]["L14_battery_energy_balance"]


# ---------------------------------------------------------------- review fixes (2026-11-14)
def test_a_declared_channel_with_no_series_at_all_counts_as_missing():
    k = ctx(["v", "p"])
    got = law(k, series(v=[230] * 4), "L18_data_completeness")             # p declared, never received
    assert got.status == "violated"


def test_pv_neighbours_measures_only_a_shortfall():
    k = ctx(["pv"], pv_kwp=5.0, neighbours=[("h2", 5.0), ("h3", 5.0)])
    above = series(pv=[3000] * 4, **{"meter:h2__pv": [1000] * 4, "meter:h3__pv": [1000] * 4})
    below = series(pv=[1000] * 4, **{"meter:h2__pv": [3000] * 4, "meter:h3__pv": [3000] * 4})
    assert evaluate_stats(k, above, W, P)["L17_pv_neighbours"].value == 0.0      # shaded neighbours say nothing here
    assert evaluate_stats(k, below, W, P)["L17_pv_neighbours"].value == pytest.approx(0.4)
