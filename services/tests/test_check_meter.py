"""check_meter_agreement (v4 plan Task 4): the house's second, independent meter against its main meter. A real grid
event moves both; a fault of the main meter moves only the main one."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from energymind_services.feeder.checks import decide, stat_check_meter

T = pd.date_range("2018-02-12 10:00", periods=8, freq="15min", tz="Europe/Berlin")
PARAMS = {"min_samples": 3, "check_meter_floor_w": 200}
CALIB = {"gate_factor": 2.0, "thresholds": {"check_meter_agreement": {"*": 0.05}}}


def ctx(p, meter2, base_p=None):
    w = pd.DataFrame({"p": p, "meter2": meter2}, index=T)
    b = pd.DataFrame({"p": base_p if base_p is not None else [500.0] * 8, "meter2": [500.0] * 8}, index=T)
    return SimpleNamespace(w=lambda: w, b=lambda: b, params=PARAMS, node="house_05", channels=["p"],
                           data=SimpleNamespace(upstream_meter_id="TR-1"))


def run(c):
    return decide("check_meter_agreement", stat_check_meter(c), CALIB, c)


def test_a_main_meter_reporting_less_than_the_second_one_disagrees():
    real = np.array([900.0, 950, 1000, 980, 1020, 990, 960, 1010])
    o = run(ctx(real * 0.6, real))
    assert o.outcome == "meters_disagree" and o.supported and "check_meter:house_05" in o.lineage


def test_a_real_change_seen_by_both_meters_agrees():
    real = np.array([1500.0, 1520, 1480, 1510, 1490, 1500, 1530, 1470])
    o = run(ctx(real + np.random.default_rng(1).normal(0, 5, 8), real))
    assert o.outcome == "meters_agree" and o.supported


def test_agreement_on_a_change_too_small_to_see_is_not_claimed():
    real = np.array([505.0, 498, 502, 500, 501, 499, 503, 500])          # the house barely moved
    o = run(ctx(real, real))
    assert o.outcome == "unsupported" and not o.supported


def test_a_silent_main_meter_while_the_second_reads_disagrees():
    o = run(ctx([np.nan] * 8, [800.0] * 8))
    assert o.outcome == "meters_disagree"


def test_a_frozen_main_meter_disagrees_with_a_moving_second_one():
    real = np.array([400.0, 900, 1500, 700, 300, 1200, 800, 600])
    o = run(ctx([700.0] * 8, real))
    assert o.outcome == "meters_disagree"


def test_no_second_meter_cannot_be_evaluated():
    c = ctx([500.0] * 8, [np.nan] * 8)
    assert stat_check_meter(c) is None and run(c).outcome == "unsupported"
    w = pd.DataFrame({"p": [500.0] * 8}, index=T)
    c2 = SimpleNamespace(w=lambda: w, b=lambda: w, params=PARAMS)
    assert stat_check_meter(c2) is None


def test_the_check_is_offered_only_where_the_house_has_a_second_meter(tmp_path):
    from energymind_services.data.feeder_data import FeederData
    from energymind_services.feeder.calibrate import load_current
    from energymind_services.feeder.service import FeederService
    from energymind_services.settings import load_dataset_config
    svc = FeederService(FeederData.load(load_dataset_config()), load_current(), tmp_path)   # the default source: none
    row = next(x for x in svc.capabilities("house_01").checks if x.check_id == "check_meter_agreement")
    assert not row.runnable and row.missing == ["a second meter at the house"]


def test_two_meters_that_never_read_the_same_steps_cannot_be_compared():
    p = [500.0] * 4 + [np.nan] * 4
    m2 = [np.nan] * 4 + [500.0] * 4
    c = ctx(p, m2)
    assert stat_check_meter(c) is None and run(c).outcome == "unsupported"


def test_on_v4_a_house_with_a_second_meter_is_offered_the_check(tmp_path):
    import pytest
    from pathlib import Path
    from energymind_services.data.feeder_data import FeederData
    from energymind_services.feeder.calibrate import load_current
    from energymind_services.feeder.service import FeederService
    from energymind_services.settings import CONFIGS, calibration_dir, load_dataset_config
    cfg = load_dataset_config(str(CONFIGS / "dataset_v4.yaml"))
    if not (Path(cfg["layout"]["root_abs"]) / "references").exists():
        pytest.skip("services/data/v4 not set up")
    svc = FeederService(FeederData.load(cfg), load_current(calibration_dir(cfg)), tmp_path)
    row = next(x for x in svc.capabilities("house_05").checks if x.check_id == "check_meter_agreement")
    assert row.runnable


def test_a_learned_threshold_never_goes_below_the_meter_s_resolution():
    from energymind_services.settings import load_yaml
    assert load_yaml("checks_calibration.yaml")["min_threshold"]["check_meter_agreement"] == 0.1
