"""The boundary (transformer) meter declares only the channels its source holds: the default config keeps the simulated
v, p, q of the power flow; a source with no transformer voltage or power declares none, and everything that needs them
says so instead of failing."""
from __future__ import annotations

import copy
from datetime import timedelta

import pandas as pd
import pytest

import energymind_contracts as c
from energymind_services.data.feeder_data import ChannelUnavailable, FeederData
from energymind_services.data.timeline import ReplayTimeline
from energymind_services.feeder.calibrate import build_topology, fit_calibration, load_current
from energymind_services.feeder.service import FeederService
from energymind_services.settings import load_dataset_config, load_yaml

CFG = load_dataset_config()
LIVE0 = pd.Timestamp.now(tz="UTC").floor("15min").to_pydatetime()
DATA0 = pd.Timestamp("2018-07-14T18:15:00+01:00").to_pydatetime()


@pytest.fixture(scope="module")
def full() -> FeederData:
    return FeederData.load(CFG)


@pytest.fixture(scope="module")
def bare() -> FeederData:
    cfg = copy.deepcopy(CFG)
    cfg["boundary"] = {"simulated": [], "map": {}}
    return FeederData.load(cfg)


@pytest.fixture(scope="module")
def bare_service(bare, tmp_path_factory) -> FeederService:
    return FeederService(bare, load_current(), tmp_path_factory.mktemp("bare"), timeline=ReplayTimeline(DATA0, LIVE0))


def test_default_config_declares_v_p_q(full):
    assert set(full.boundary_channels) == {"v", "p", "q"} and full.has_upstream
    assert full.boundary_channels["p"].unit == "W" and full.boundary_channels["v"].unit == "V"


def test_an_undeclared_boundary_channel_is_unavailable(bare):
    assert not bare.has_upstream and bare.boundary_channels == {}
    with pytest.raises(ChannelUnavailable, match="v"):
        bare.upstream("v")


def test_the_service_lists_the_upstream_checks_as_not_runnable(bare_service):
    assert bare_service.upstream_enabled is False
    caps = {x.check_id: x for x in bare_service.capabilities("house_01").checks}
    assert caps["upstream_voltage_consistency"].missing == ["upstream meter"]
    assert "upstream meter" in caps["feeder_power_balance"].missing
    assert caps["frozen_run"].runnable


def test_running_an_upstream_check_anyway_answers_unsupported_not_an_error(bare_service):
    end = LIVE0 - timedelta(minutes=5)
    req = c.CheckRequest.model_validate({
        "check_id": "upstream_voltage_consistency", "window_id": "W-b", "target_asset_id": "house_01",
        "scope_token": "x", "idempotency_key": "bare-1",
        "parameters": {"start": (end - timedelta(minutes=45)).isoformat(), "end": end.isoformat(), "channel": "v"}})
    res = bare_service.run(req)
    assert res.check.supported is False and res.outcome == "unsupported"


def test_check_calibration_skips_what_needs_the_boundary(bare):
    small = {**load_yaml("checks_calibration.yaml"), "windows_per_house": 6}
    b = fit_calibration(bare, build_topology(bare), small)
    assert "upstream_voltage_consistency" not in b["thresholds"] and "feeder_power_balance" not in b["thresholds"]
    assert b["params"]["loss_per_w"] is None
    assert "frozen_run" in b["thresholds"] and "neighbour_voltage_consistency" in b["thresholds"]


def test_a_mount_cannot_switch_the_upstream_meter_back_on(bare_service, bare):
    bare_service.mount(bare, mount_id="m", timeline=ReplayTimeline(DATA0, LIVE0), upstream=True)
    assert bare_service.upstream_enabled is False


# ---------------------------------------------------------------- node context and measurements follow the registry
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from energymind_services.lawdata.adapters import DatasetSeriesSource, SimbenchContextSource  # noqa: E402

GOLDEN = Path(__file__).parent / "golden"
STEPS = 96


def injected_like(tmp_path: Path) -> FeederData:
    """A wide table over the REAL 13-house topology (the first STEPS rows of each house) with extra channels: house_01
    has a battery column that never reports, house_02 reports soc, charge power and a PV register; the transformer
    column is a percentage, and the boundary meter declares it and nothing else."""
    base = FeederData.load(CFG)
    frames = []
    for h in base.nodes:
        raw = pd.read_csv(FeederData.measured_path(CFG, h), nrows=STEPS, parse_dates=["timestamp"])
        raw = raw[[col for col in raw.columns if not col.startswith("app_")]]
        raw["house_id"] = h
        raw["battery_soc_percent"] = np.nan if h == "house_01" else 50.0
        raw["battery_charge_power_w"] = np.nan if h == "house_01" else 120.0
        raw["E_PV_kWh"] = 2.0
        raw["transformer_loading_percent"] = 40.0
        frames.append(raw)
    path = tmp_path / "injected_like.parquet"
    pd.concat(frames).to_parquet(path)
    cfg = copy.deepcopy(CFG)
    cfg["measured"] = {"format": "wide_table", "path": str(path), "node_column": "house_id", "time_column": "timestamp"}
    cfg["channels"]["map"].update({
        "soc": {"column": "battery_soc_percent", "channel": "soc", "phase": "total", "unit": "1",
                "kind": "instantaneous", "scale": 0.01},
        "p_charge": ["battery_charge_power_w", "p_charge", "total", "W"],
        "e_pv": {"column": "E_PV_kWh", "channel": "e_pv", "phase": "total", "unit": "Wh", "kind": "register",
                 "scale": 1000}})
    cfg["boundary"] = {"simulated": [], "map": {"loading": {"column": "transformer_loading_percent",
                                                            "channel": "loading", "phase": "total", "unit": "1",
                                                            "scale": 0.01}}}
    return FeederData(cfg, base.root, base.inventory)


def channels_of(meter: c.NodeMeter) -> set[str]:
    return {ch.channel for ch in meter.channels}


def own_meter(ctx: c.NodeContext) -> c.NodeMeter:
    return next(m for m in ctx.meters if m.location.asset_id == ctx.asset.asset_id)


def test_default_contexts_are_unchanged(full):
    src = SimbenchContextSource(full, CFG)
    golden = json.loads((GOLDEN / "node_contexts.json").read_text())
    for h in full.nodes:
        assert json.loads(json.dumps(src.context(h).model_dump(mode="json"))) == golden[h], h


def test_default_measurement_batch_is_unchanged(full):
    q = c.MeasurementQuery(meter_ids=["meter:house_02", "meter:TRAFO_LV"], channels=[], scope_token="x",
                           start=pd.Timestamp("2018-07-14T12:00:00+01:00").to_pydatetime(),
                           end=pd.Timestamp("2018-07-14T15:00:00+01:00").to_pydatetime())
    got = json.loads(json.dumps(DatasetSeriesSource(full, CFG).batch(q).model_dump(mode="json")))
    assert got == json.loads((GOLDEN / "measurement_batch.json").read_text())


@pytest.fixture(scope="module")
def inj(tmp_path_factory) -> FeederData:
    return injected_like(tmp_path_factory.mktemp("inj"))


def test_a_house_declares_no_channel_it_never_reports(inj):
    src = SimbenchContextSource(inj, inj.cfg)
    assert "soc" not in channels_of(own_meter(src.context("house_01")))
    assert {"soc", "p_charge", "e_pv"} <= channels_of(own_meter(src.context("house_02")))


def test_a_boundary_with_only_loading_declares_only_loading(inj):
    from energymind_contracts.law_catalog import law_requirements
    ctx = SimbenchContextSource(inj, inj.cfg).context("house_02")
    boundary = next(m for m in ctx.meters if m.meter_id == ctx.boundary.meter_id)
    assert channels_of(boundary) == {"loading"}
    missing = law_requirements(ctx, min_neighbours=2)
    assert missing["L4_zone_balance_p"][0] and missing["L6_branch_kvl"][0]      # not checkable, the reason is named


def test_a_source_held_boundary_channel_is_served_scaled(inj):
    q = c.MeasurementQuery(meter_ids=["meter:TRAFO_LV"], channels=[], scope_token="x",
                           start=pd.Timestamp("2018-01-01T00:00:00+01:00").to_pydatetime(),
                           end=pd.Timestamp("2018-01-01T03:00:00+01:00").to_pydatetime())
    batch = DatasetSeriesSource(inj, inj.cfg).batch(q)
    assert [s.channel for s in batch.series] == ["loading"]
    assert batch.series[0].unit == "1" and set(batch.series[0].values) == {0.4}


def test_a_register_channel_keeps_its_kind_unit_and_scale(inj):
    ch = next(x for x in own_meter(SimbenchContextSource(inj, inj.cfg).context("house_02")).channels
              if x.channel == "e_pv")
    assert ch.kind == "register" and ch.unit == "Wh"
    q = c.MeasurementQuery(meter_ids=["meter:house_02"], channels=["e_pv"], scope_token="x",
                           start=pd.Timestamp("2018-01-01T00:00:00+01:00").to_pydatetime(),
                           end=pd.Timestamp("2018-01-01T01:00:00+01:00").to_pydatetime())
    s = DatasetSeriesSource(inj, inj.cfg).batch(q).series[0]
    assert s.kind == "register" and set(s.values) == {2000.0}


def test_a_switched_off_upstream_meter_is_reported_unavailable_as_before(full):
    w = (pd.Timestamp("2018-07-14T12:00:00+01:00"), pd.Timestamp("2018-07-14T13:00:00+01:00"))
    off = DatasetSeriesSource(full, CFG, upstream=False).series(["meter:TRAFO_LV"], *w)
    assert off.unavailable == ["meter:TRAFO_LV/*"]
    on = DatasetSeriesSource(full, CFG, upstream=True).series(["meter:TRAFO_LV"], *w)
    assert on.unavailable == []
    q = c.MeasurementQuery(meter_ids=["meter:TRAFO_LV"], channels=[], scope_token="x", start=w[0].to_pydatetime(),
                           end=w[1].to_pydatetime())
    assert DatasetSeriesSource(full, CFG, upstream=False).batch(q).unavailable == ["meter:TRAFO_LV/*"]


def test_the_replay_offset_reaches_the_laws_only_when_the_series_are_replayed(bare_service, monkeypatch):
    from types import SimpleNamespace
    seen = {}
    monkeypatch.setattr("energymind_services.feeder.service.evaluate_laws",
                        lambda req, src, tol, params: seen.update(params) or "report")
    monkeypatch.setattr(bare_service, "_law_series_source", lambda scope_token: None)
    req = SimpleNamespace(scope_token="x")
    monkeypatch.delenv("EMS_MEASUREMENTS_URL", raising=False)
    bare_service.laws(req)
    assert seen["replay_offset_s"] == bare_service.timeline.offset.total_seconds() != 0           # replayed files
    monkeypatch.setenv("EMS_MEASUREMENTS_URL", "http://store")
    bare_service.laws(req)
    assert seen["replay_offset_s"] == 0                                    # a real store speaks live time (sun is right)


def test_a_simulation_without_an_upstream_meter_still_answers(bare_service):
    from energymind_services.feeder.simulate import evaluate
    end = LIVE0 - timedelta(hours=2)
    req = c.SimulationRequest(
        template_id="upstream_sag", hypothesis="grid_voltage_event", target_asset_id="house_01",
        bounded_parameters={"window_start_ts": (end - timedelta(minutes=45)).timestamp(), "window_end_ts": end.timestamp()},
        topology_snapshot_id=bare_service.snapshot_id, scope_token="x")
    res = evaluate(bare_service, req)                          # used to raise ChannelUnavailable (a 500 at the API)
    assert isinstance(res, c.SimulationResult)
