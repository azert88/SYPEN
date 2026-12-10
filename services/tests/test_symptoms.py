"""The symptom screen (contract 2.4.0 LawReport.symptoms): what deviates on each channel of the node's own meter
against its own recent baseline. Evidence from the suspect's meter: it supports, it never rules out."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import energymind_contracts as c
from energymind_physics import load_law_params
from energymind_physics.laws import Window
from energymind_physics.series import SeriesSet
from energymind_physics.symptoms import screen

P = load_law_params()
TZ = "Africa/Tunis"
IDX = pd.date_range(pd.Timestamp("2018-07-14 10:00", tz=TZ), periods=11, freq="15min")   # 8 baseline + 3 window
W = Window(IDX[8], IDX[10] + pd.Timedelta(minutes=15), IDX[0])


def ctx(*chans) -> c.NodeContext:
    m = c.NodeMeter(meter_id="meter:h1", location=c.MeterLocation(asset_id="h1"),
                    channels=[c.MeasuredChannel(channel=x, phase="total", unit="W") for x in chans])
    return c.NodeContext(asset=c.NodeAsset(asset_id="h1", asset_type="house"), meters=[m])


def run(**by_channel):
    S = SeriesSet({("meter:h1", k, "total"): pd.Series(v, index=IDX, dtype=float) for k, v in by_channel.items()})
    return {(f.channel, f.finding) for f in screen(ctx(*by_channel), S, W, P)}


BASE_V = [230.0, 231.0, 229.5, 230.5, 230.2, 229.8, 230.9, 230.1]


def test_a_dead_voltage_is_zero():
    assert run(v=BASE_V + [0.0, 0.0, 0.0]) == {("v", "zero")}


def test_missing_samples_are_missing():
    assert run(v=BASE_V + [np.nan, np.nan, 230.0]) == {("v", "missing")}


def test_a_stuck_register_repeats():
    assert run(v=BASE_V + [231.7, 231.7, 231.7]) == {("v", "repeats")}


def test_a_sag_is_a_level_shift():
    assert run(v=BASE_V + [200.0, 199.0, 201.0]) == {("v", "level_shift")}


def test_a_steady_climb_is_a_ramp():
    assert run(v=BASE_V + [233.0, 240.0, 247.0]) == {("v", "ramp")}


def test_a_normal_window_and_a_flat_night_pv_give_nothing():
    assert run(v=BASE_V + [230.4, 229.9, 230.6], pv=[0.0] * 11) == set()


def test_clean_windows_of_the_published_data_rarely_raise_a_symptom():
    from energymind_services.data.feeder_data import FeederData
    from energymind_services.lawdata.adapters import DatasetSeriesSource, SimbenchContextSource
    from energymind_services.settings import load_dataset_config
    cfg = load_dataset_config()
    d = FeederData.load(cfg)
    src, ser = SimbenchContextSource(d, cfg), DatasetSeriesSource(d, cfg)
    idx = d.frame("house_01").index
    rng = np.random.default_rng(5)
    hits, n = 0, 0
    for pos in rng.integers(100, len(idx) - 10, size=40):
        house = d.nodes[int(rng.integers(0, len(d.nodes)))]
        w = Window(idx[pos], idx[pos + 3], idx[pos - 8])
        k = src.context(house)
        S = ser.series([f"meter:{house}"], w.base_start, w.end)
        hits += bool(screen(k, S, w, P))
        n += 1
    assert hits / n <= P["symptoms"]["clean_hit_rate_max"], hits / n


def test_a_dropout_on_the_injected_source_reaches_the_law_report_as_missing(tmp_path):
    from datetime import timedelta
    from energymind_services.data.feeder_data import FeederData
    from energymind_services.data.timeline import ReplayTimeline
    from energymind_services.feeder.calibrate import load_current
    from energymind_services.feeder.service import FeederService
    from energymind_services.settings import CONFIGS, calibration_dir, load_dataset_config, measured_path
    inj = load_dataset_config(str(CONFIGS / "dataset_injected.yaml"))
    if not measured_path(inj).exists() or not (calibration_dir(inj) / "current.json").exists():
        pytest.skip("the injected table or its calibration is not on this machine")
    d = FeederData.load(inj)
    f = d.frame("house_01")
    t = f.index[f["v_l1"].isna()][0]                        # the first dropout, found in the data itself
    live = pd.Timestamp.now(tz="UTC").floor("15min").to_pydatetime()
    svc = FeederService(d, load_current(calibration_dir(inj)), tmp_path, timeline=ReplayTimeline(t.to_pydatetime(), live))
    req = c.LawRequest(asset_id="house_01", window_id="W-s", start=live, end=live + timedelta(minutes=15),
                       context=svc.node_context("house_01"), scope_token="x", idempotency_key="sym-1")
    rep = svc.laws(req)
    assert any(s.finding == "missing" and s.channel == "v" for s in rep.symptoms)


def test_a_declared_channel_that_never_arrives_is_missing():
    S = SeriesSet({("meter:h1", "v", "total"): pd.Series(BASE_V + [230.0, 230.1, 229.9], index=IDX, dtype=float)})
    found = {(f.channel, f.finding) for f in screen(ctx("v", "p"), S, W, P)}
    assert found == {("p", "missing")}
