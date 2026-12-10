"""The ML owner's injected table as a declared measurement source (configs/dataset_injected.yaml): no code names it.
Skipped, with the reason, when the table is not on this machine."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

import energymind_contracts as c
from energymind_services.data.feeder_data import FeederData
from energymind_services.data.sources import GroundTruthRefused, guard_path
from energymind_services.data.timeline import ReplayTimeline
from energymind_services.feeder.calibrate import load_current
from energymind_services.feeder.service import FeederService
from energymind_services.lawdata.adapters import DatasetSeriesSource, SimbenchContextSource
from energymind_services.settings import CONFIGS, calibration_dir, load_dataset_config, measured_path

CFG = load_dataset_config()
CFG_INJ = load_dataset_config(str(CONFIGS / "dataset_injected.yaml"))
TABLE = measured_path(CFG_INJ)

pytestmark = pytest.mark.skipif(not TABLE.exists(), reason=f"the injected table is not at {TABLE}")


@pytest.fixture(scope="module")
def inj() -> FeederData:
    return FeederData.load(CFG_INJ)


@pytest.fixture(scope="module")
def clean() -> FeederData:
    return FeederData.load(CFG)


def own(ctx: c.NodeContext) -> set[str]:
    return {ch.channel for m in ctx.meters if m.location.asset_id == ctx.asset.asset_id for ch in m.channels}


def test_thirteen_houses_a_full_year(inj):
    assert len(inj.nodes) == 13 and len(inj.frame("house_01")) == CFG_INJ["grid"]["steps"] == 35040


def test_no_engineered_feature_or_label_is_served(inj):
    served = set(inj.frame("house_02").columns)
    assert not {"P_expected_W", "P_residual_rel", "hour_sin", "is_anomaly", "network_P_sum_W"} & served


def test_a_plain_house_declares_no_battery_and_a_pv_house_does(inj):
    src = SimbenchContextSource(inj, CFG_INJ)
    assert "soc" not in own(src.context("house_01"))
    assert {"soc", "p_charge", "p_discharge", "pv_energy", "grid_available"} <= own(src.context("house_02"))


def test_the_boundary_declares_loading_only_and_peaks_above_one(inj):
    assert set(inj.boundary_channels) == {"loading"} and not inj.has_upstream
    peak = float(inj.boundary("loading").max())
    assert 1.0 < peak < 1.5


def test_a_dropout_is_null_with_quality_missing(inj):
    f = inj.frame("house_01")
    t = f.index[f["v_l1"].isna()][0]
    q = c.MeasurementQuery(meter_ids=["meter:house_01"], channels=["v"], scope_token="x",
                           start=(t - timedelta(hours=1)).to_pydatetime(), end=(t + timedelta(hours=1)).to_pydatetime())
    s = next(x for x in DatasetSeriesSource(inj, CFG_INJ).batch(q).series if x.phase == "L1")
    i = s.timestamps.index(t.to_pydatetime())
    assert s.values[i] is None and s.quality[i] == "missing"


def test_it_agrees_with_the_clean_source_where_nothing_was_injected(inj, clean):
    for h in ("house_01", "house_09"):
        same = np.isclose(inj.frame(h)["p"], clean.frame(h)["p"], atol=1e-2, equal_nan=False).mean()
        assert same >= 0.95, (h, same)         # about 2.35 % of rows are injected; no label is read


def test_the_label_file_next_to_the_table_is_refused():
    with pytest.raises(GroundTruthRefused):
        guard_path(TABLE.with_name("labels_all_houses.parquet"), CFG_INJ)


def test_calibrations_of_two_sources_never_share_a_directory():
    assert calibration_dir(CFG_INJ) != calibration_dir(CFG)


def test_the_service_starts_and_screens_laws_on_the_injected_source(inj, tmp_path):
    live0 = pd.Timestamp.now(tz="UTC").floor("15min").to_pydatetime()
    data0 = pd.Timestamp("2018-07-14T11:00:00+01:00").to_pydatetime()
    svc = FeederService(inj, load_current(calibration_dir(CFG_INJ)), tmp_path, timeline=ReplayTimeline(data0, live0))
    ctx = svc.node_context("house_02")
    req = c.LawRequest(asset_id="house_02", window_id="W-inj", start=live0, end=live0 + timedelta(minutes=45),
                       context=ctx, scope_token="x", idempotency_key="inj-1")
    got = {x.law_id: x.status for x in svc.laws(req).results}
    assert got["L4_zone_balance_p"] == "not_applicable" and got["L6_branch_kvl"] == "not_applicable"
    assert got["L10_pv_bounds"] in ("verified", "violated")


# ---------------------------------------------------------------- the tolerance guard (laws.yaml relearn_max_ratio)
from energymind_services.lawdata.calibrate import compare_tolerances, learn_tolerances  # noqa: E402
from energymind_physics import load_law_params  # noqa: E402


def tol(**half_widths):
    return {"laws": {k: {"*": {"half_width": v}} for k, v in half_widths.items()}}


def test_a_wider_tolerance_is_named():
    out = compare_tolerances(tol(L7=2.0), tol(L7=1.0), 1.25)
    assert len(out) == 1 and "L7" in out[0] and "2.0" in out[0] and "1.0" in out[0]


def test_within_the_bound_is_silent():
    assert compare_tolerances(tol(L7=1.2, L10=0.5), tol(L7=1.0, L10=0.9), 1.25) == []


def test_a_law_on_one_side_only_is_skipped():
    assert compare_tolerances(tol(L7=9.0), tol(L10=1.0), 1.25) == []


def test_a_zero_reference_flags_any_nonzero_learned_value():
    assert compare_tolerances(tol(L10=0.0), tol(L10=0.0), 1.25) == []
    assert len(compare_tolerances(tol(L10=0.3), tol(L10=0.0), 1.25)) == 1


def test_the_injected_tolerances_pass_the_guard_against_the_clean_source(inj):
    import copy
    import json
    learned_path = calibration_dir(CFG_INJ) / "laws.json"
    if not learned_path.exists():
        pytest.skip(f"learn the injected tolerances first ({learned_path} is missing)")
    ref_cfg = copy.deepcopy(CFG)
    ref_cfg["boundary"] = {"simulated": list(CFG_INJ["boundary"]["simulated"]), "map": {}}     # clean files hold no boundary column
    ref = FeederData.load(ref_cfg)
    reference = learn_tolerances(ref, SimbenchContextSource(ref, ref_cfg), load_law_params())
    learned = json.loads(learned_path.read_text(encoding="utf-8"))
    assert compare_tolerances(learned, reference, load_law_params()["relearn_max_ratio"]) == []


def test_contamination_trim_ignores_injected_outliers_and_leaves_clean_samples_alone():
    from energymind_services.lawdata.calibrate import _tol
    rng = np.random.default_rng(1)
    clean = list(rng.normal(0.0, 0.3, 3000))
    dirty = clean + [236.0, -150.0, 80.0, 40.0] * 12                      # ~1.6 % windows hit by injected events
    p = load_law_params()
    assert _tol(dirty, False, p)["half_width"] > 3 * _tol(clean, False, p)["half_width"]      # the problem
    assert _tol(dirty, False, {**p, "trim_mad_k": 10})["half_width"] < 1.1 * _tol(clean, False, p)["half_width"]
    assert _tol(clean, False, {**p, "trim_mad_k": 10}) == _tol(clean, False, p)            # nothing clean is clipped


def test_the_injected_source_asks_for_the_trim_and_the_clean_one_does_not():
    assert CFG_INJ["calibration"]["trim_mad_k"] and not CFG["calibration"].get("trim_mad_k")


def test_the_trim_never_touches_a_one_sided_statistic():
    from energymind_services.lawdata.calibrate import _tol
    rng = np.random.default_rng(2)
    skewed = list(np.abs(rng.normal(0.0, 3.0, 800)) * (rng.random(800) < 0.51))          # 49 % zeros, a long positive tail
    p = {**load_law_params(), "trim_mad_k": 10}
    assert _tol(skewed, False, p) != _tol(skewed, False, load_law_params())         # the trim WOULD bite on this data
    assert _tol(skewed, True, p) == _tol(skewed, True, load_law_params())           # ... but not on a one-sided law


# ---------------------------------------------------------------- review fixes: the guard compares what the engine USES
def test_the_guard_compares_the_per_node_tolerance_the_engine_uses():
    learned = {"laws": {"L7": {"*": {"half_width": 0.76}, "house_02": {"half_width": 1.5}}}}
    reference = {"laws": {"L7": {"*": {"half_width": 0.71}, "house_02": {"half_width": 0.52}}}}
    out = compare_tolerances(learned, reference, 1.25)
    assert len(out) == 1 and "house_02" in out[0] and "L7" in out[0]


def test_a_node_with_no_entry_of_its_own_is_judged_on_the_pooled_value_it_falls_back_to():
    learned = {"laws": {"L7": {"*": {"half_width": 0.76}}}}
    reference = {"laws": {"L7": {"*": {"half_width": 0.71}, "house_02": {"half_width": 0.52}}}}
    assert any("house_02" in line for line in compare_tolerances(learned, reference, 1.25))      # 0.76 vs 0.52 = 1.46x


def test_the_guard_runs_before_anything_is_written(tmp_path):
    from energymind_services.lawdata.calibrate import write_unless_wider
    out = tmp_path / "laws.json"
    wide = {"laws": {"L7": {"*": {"half_width": 2.0}}}}
    ref = {"laws": {"L7": {"*": {"half_width": 1.0}}}}
    assert write_unless_wider(wide, out, ref, 1.25) and not out.exists()          # refused: nothing on disk
    assert write_unless_wider(ref, out, ref, 1.25) == [] and out.exists()


def test_no_boundary_does_not_double_count_the_no_impedance_samples(tmp_path):
    import copy
    cfg = copy.deepcopy(CFG)
    cfg["boundary"] = {"simulated": [], "map": {}}
    d = FeederData.load(cfg)
    p = {**load_law_params(), "windows_per_node": 15}
    t = learn_tolerances(d, SimbenchContextSource(d, cfg), p, nodes=["house_01", "house_02", "house_03"])
    assert t["laws"]["L7_voltage_sensitivity:no_impedance"]["*"]["n"] <= 45          # 3 houses x 15 windows, not twice that (MIN_SAMPLES is 20)


def test_a_one_sided_statistic_gets_an_outlier_fence_when_the_source_asks():
    from energymind_services.lawdata.calibrate import _tol
    rng = np.random.default_rng(3)
    clean = list(np.abs(rng.normal(0.0, 0.01, 2000)))                    # a shortfall that is small when all is well
    dirty = clean + [0.4, 0.5, 0.3] * 20                                 # injected shading inside the learning slice
    p = load_law_params()
    assert _tol(dirty, True, p)["half_width"] > 3 * _tol(clean, True, p)["half_width"]      # the problem
    assert _tol(dirty, True, {**p, "trim_mad_k": 5})["half_width"] < 1.25 * _tol(clean, True, p)["half_width"]
