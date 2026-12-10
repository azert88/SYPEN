"""Physical laws on any node context (plan 2026-11-10, sections 4-5; physics_laws.md).

Each law reads only a NodeContext and measured series. Tolerances are learned on the clean training slice. Every test
window is in the TEST part of the year (after the 60 % training slice), and faults come from the published generator,
which re-solves the power flow for real events (so a real sag moves every meter consistently).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import energymind_contracts as c
from energymind_contracts.law_catalog import law_requirements
from energymind_physics import load_law_params
from energymind_physics.engine import evaluate
from energymind_physics.solar import sun_elevation_deg
from energymind_services.benchmark.scenarios import Generator, Incident
from energymind_services.data.feeder_data import FeederData
from energymind_services.lawdata.adapters import DatasetSeriesSource, SimbenchContextSource
from energymind_services.lawdata.calibrate import learn_tolerances
from energymind_services.settings import load_dataset_config, load_yaml

CFG = load_dataset_config()
LAWS = load_law_params()
EVENING = "2018-10-20T18:00:00+01:00"        # test part of the year (day 293 > 60 % of 365)
NODE = "house_07"


@pytest.fixture(scope="module")
def data():
    return FeederData.load(CFG)


@pytest.fixture(scope="module")
def ctxs(data):
    return SimbenchContextSource(data, CFG)


@pytest.fixture(scope="module")
def tol(data, ctxs):
    return learn_tolerances(data, ctxs, {**LAWS, "windows_per_node": 60})


def _req(ctx, start, minutes=45):
    s = pd.Timestamp(start).to_pydatetime()
    return c.LawRequest(asset_id=ctx.asset.asset_id, window_id="W-test", start=s, end=s + timedelta(minutes=minutes),
                        context=ctx, scope_token="t", idempotency_key="k")


def _run(data, ctxs, tol, start=EVENING, node=NODE, minutes=45, ctx=None):
    ctx = ctx or ctxs.context(node)
    report = evaluate(_req(ctx, start, minutes), DatasetSeriesSource(data, CFG), tol, LAWS)
    return {r.law_id: r for r in report.results}, report


def _faulted(data, subtype, node=NODE, start=EVENING, minutes=60, **params):
    gen = Generator(data, load_yaml("scenarios.yaml"))
    end = (pd.Timestamp(start) + timedelta(minutes=minutes)).isoformat()
    ap = gen.apply(Incident(incident_id="T", subtype=subtype, node=node, start=start, end=end, severity=1.0, seed=7,
                            params=dict(params)))
    return data.with_frames(ap.frames, ap.upstream)


# ---------------------------------------------------------------- building blocks
def test_sun_elevation_is_physical():
    noon = datetime(2018, 6, 21, 11, 15, tzinfo=timezone.utc)                 # ~ solar noon in Tunis
    assert 74 < sun_elevation_deg(36.81, 10.18, noon) < 78                       # 90 - 36.8 + 23.4
    assert sun_elevation_deg(36.81, 10.18, datetime(2018, 6, 21, 23, 0, tzinfo=timezone.utc)) < -20


def test_the_adapter_context_is_a_valid_contract_and_unlocks_the_network_laws(ctxs):
    ctx = ctxs.context(NODE)
    assert ctx.boundary is not None and ctx.boundary.fully_metered is True and NODE in ctx.boundary.zone_members
    req = law_requirements(ctx)
    for law in ("L4_zone_balance_p", "L5_zone_balance_q", "L6_branch_kvl", "L7_voltage_sensitivity"):
        assert req[law][0] == [], (law, req[law][0])
    assert req["L13_device_limits"][0]                     # the dataset publishes no breaker or contracted power


def test_the_dataset_computes_s_and_i_so_the_meter_laws_are_not_evidence_on_it(ctxs):
    """Measured, not assumed: S = sqrt(P^2+Q^2) to 1e-7 and S = V*I to 1e-5 on clean data, while the dataset's own meter
    model has 1e-3 noise. A law between a channel and its own sources can never fail (Phase 1 report 4.1)."""
    req = law_requirements(ctxs.context(NODE))
    for law in ("L1_meter_consistency", "L2_power_triangle"):
        assert any("cannot fail" in m for m in req[law][0]), law


def test_neighbour_impedances_are_the_ones_the_zone_implies(ctxs):
    ctx = ctxs.context(NODE)
    for n in ctx.neighbours:
        assert (n.r_common_ohm, n.x_common_ohm) == c.shared_path_impedance(ctx, n.asset_id)


def test_tolerances_are_learned_and_tied_to_the_snapshot(tol, ctxs):
    assert tol["snapshot_hash"] == ctxs.context(NODE).snapshot_hash
    assert tol["laws"]["L4_zone_balance_p"]["*"]["half_width"] > 0


# ---------------------------------------------------------------- clean data: the laws hold
def test_clean_evening_verifies_the_laws(data, ctxs, tol):
    res, report = _run(data, ctxs, tol)
    for law in ("L4_zone_balance_p", "L5_zone_balance_q", "L6_branch_kvl", "L7_voltage_sensitivity"):
        assert res[law].status == "verified", (law, res[law].check)
    assert res["L13_device_limits"].status == "not_applicable"
    assert report.topology_snapshot_id and "meter:house_07" in report.source_lineage


# ---------------------------------------------------------------- faults: each law catches its own
def test_voltage_bias_breaks_the_cable_laws(data, ctxs, tol):
    res, _ = _run(_faulted(data, "bias", channel="v"), ctxs, tol)
    assert "violated" in (res["L6_branch_kvl"].status, res["L7_voltage_sensitivity"].status)
    assert res["L4_zone_balance_p"].status == "verified"                 # powers untouched


def test_a_real_sag_respects_every_law(data, ctxs, tol):
    res, _ = _run(_faulted(data, "voltage_sag"), ctxs, tol)
    for law in ("L7_voltage_sensitivity", "L4_zone_balance_p", "L6_branch_kvl"):
        assert res[law].status == "verified", (law, res[law].check)


def _under_report(data, node, start, minutes, factor):
    """Report 4.3 'falsified': current and powers lowered together, voltage unchanged (own relations kept)."""
    f = data.frame(node).copy()
    rows = (f.index >= pd.Timestamp(start)) & (f.index < pd.Timestamp(start) + timedelta(minutes=minutes))
    for col in [x for x in f.columns if x.split("_")[0] in ("i", "p", "q", "s")]:
        f.loc[rows, col] = f.loc[rows, col] * factor
    return data.with_frames({node: f})


def test_falsified_reporting_breaks_the_zone_balance(data, ctxs, tol):
    res, _ = _run(_under_report(data, NODE, EVENING, 45, 0.2), ctxs, tol)
    assert res["L4_zone_balance_p"].status == "violated"
    assert res["L7_voltage_sensitivity"].status == "verified"           # the voltage was not touched


def test_small_falsification_is_below_what_the_zone_balance_can_see(data, ctxs, tol):
    """Documented limit (physics_laws.md L4): one house is ~5 % of this zone's load; a falsification ramping over two
    hours moves the zone residual less than the noise of 14 meters, so the balance stays verified."""
    res, _ = _run(_faulted(data, "falsified", minutes=120), ctxs, tol, minutes=60)
    assert res["L4_zone_balance_p"].status == "verified"


def test_night_generation_breaks_the_pv_law(data, ctxs, tol):
    pv_house = next(n for n in data.nodes if bool(data.house(n)["has_pv"]))
    night = "2018-10-20T02:00:00+01:00"
    f = data.frame(pv_house).copy()
    rows = (f.index >= pd.Timestamp(night)) & (f.index < pd.Timestamp(night) + timedelta(minutes=45))
    f.loc[rows, "pv"] = 1000.0 * float(data.house(pv_house)["pv_kwp"]) * 0.5
    res, _ = _run(data.with_frames({pv_house: f}), ctxs, tol, start=night, node=pv_house)
    assert res["L10_pv_bounds"].status == "violated"
    clean, _ = _run(data, ctxs, tol, start=night, node=pv_house)
    assert clean["L10_pv_bounds"].status == "verified"


def test_replayed_daytime_generation_is_judged_on_the_suns_own_clock(data, ctxs, tol):
    """Found 2026-11-12 with the ML owner's rows: a 2018 afternoon replayed onto this evening was read as "PV at
    night". The sun's position belongs to the DATA's instant; the replay offset is passed to the law."""
    pv_house = next(n for n in data.nodes if bool(data.house(n)["has_pv"]))
    noon = pd.Timestamp("2018-10-20T12:00:00+01:00")
    offset = timedelta(days=2945, hours=11)                       # that noon lands at 23:00 on a later day
    live = (noon + offset).isoformat()
    src = DatasetSeriesSource(data, CFG, offset=offset)
    ctx = ctxs.context(pv_house)
    replayed = evaluate(_req(ctx, live, 45), src, tol, {**LAWS, "replay_offset_s": offset.total_seconds()})
    assert {r.law_id: r for r in replayed.results}["L10_pv_bounds"].status == "verified"


# ---------------------------------------------------------------- partial context: honest, never guessed
def test_a_minimal_context_evaluates_what_it_can_and_names_the_rest(data, ctxs, tol):
    full = ctxs.context(NODE)
    minimal = c.NodeContext(asset=full.asset, meters=[m for m in full.meters if m.location.asset_id == NODE])
    res, report = _run(data, ctxs, tol, ctx=minimal)
    assert any("cannot fail" in m for m in res["L1_meter_consistency"].missing)
    for law in ("L4_zone_balance_p", "L6_branch_kvl", "L7_voltage_sensitivity"):
        assert res[law].status == "not_applicable" and res[law].missing
    assert c.LawReport.model_validate(report.model_dump()) == report


def test_grid_tolerances_learned_on_another_topology_are_never_borrowed(data, ctxs, tol):
    other = {**tol, "snapshot_hash": c.sha256_of({"another": "grid"})}
    res, _ = _run(data, ctxs, other)
    for law in ("L4_zone_balance_p", "L5_zone_balance_q", "L6_branch_kvl", "L7_voltage_sensitivity"):
        assert res[law].status == "not_applicable" and any("tolerance" in m for m in res[law].missing), law


# ---------------------------------------------------------------- meter laws on a meter that measures V, I, P, Q
def _synthetic(i_gain=1.0, s_from_pq=False):
    idx = pd.date_range("2026-07-14T17:00:00Z", periods=4, freq="15min")
    rng = np.random.default_rng(3)
    v = pd.Series(230 + rng.normal(0, 0.3, 4), index=idx)
    i = pd.Series(5 + rng.normal(0, 0.05, 4), index=idx)
    s = v * i * (1 + rng.normal(0, 0.001, 4))
    pf = 0.95
    S = {("meter:X", "v", "L1"): v, ("meter:X", "i", "L1"): i * i_gain, ("meter:X", "s", "L1"): s,
         ("meter:X", "p", "L1"): s * pf, ("meter:X", "q", "L1"): s * np.sqrt(1 - pf ** 2)}
    chans = [c.MeasuredChannel(channel=ch, phase="L1", unit=u, derived_from=["p", "q"] if (ch == "s" and s_from_pq) else [])
             for ch, u in (("v", "V"), ("i", "A"), ("s", "VA"), ("p", "W"), ("q", "var"))]
    ctx = c.NodeContext(asset=c.NodeAsset(asset_id="X", asset_type="house"), meters=[c.NodeMeter(
        meter_id="meter:X", location=c.MeterLocation(asset_id="X"), channels=chans, cadence_s=900,
        meter_class=c.MeterClass(q_pf_usable=True))])
    from energymind_physics.series import SeriesSet

    class Src:
        def series(self, meters, start, end):
            return SeriesSet(S)
    tolx = {"snapshot_hash": None, "laws": {
        "L1_meter_consistency": {"*": {"center": 0.0, "lo": 0.0, "hi": 0.01, "half_width": 0.01}},
        "L2_power_triangle": {"*": {"center": 0.0, "lo": 0.0, "hi": 0.01, "half_width": 0.01}}}}
    req = c.LawRequest(asset_id="X", window_id="W", start=idx[1].to_pydatetime(), end=idx[3].to_pydatetime(),
                       context=ctx, scope_token="t", idempotency_key="k")
    return {r.law_id: r for r in evaluate(req, Src(), tolx, LAWS).results}


def test_meter_laws_hold_on_an_honest_meter_and_break_on_a_current_gain_error():
    assert _synthetic()["L1_meter_consistency"].status == "verified"
    assert _synthetic()["L2_power_triangle"].status == "verified"
    broken = _synthetic(i_gain=1.08)["L1_meter_consistency"]
    assert broken.status == "violated" and broken.check.observed > broken.check.expected_hi


def test_a_meter_law_on_its_own_derived_channel_is_not_evaluated():
    assert _synthetic(s_from_pq=True)["L2_power_triangle"].status == "not_applicable"
    assert _synthetic(s_from_pq=True)["L1_meter_consistency"].status == "verified"   # v, i are not s's sources
