"""Measured sources: the same FeederData over a CSV-per-house dataset (today) or one wide table (any other source)."""
from __future__ import annotations

import copy
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energymind_services.data.feeder_data import FeederData, GroundTruthRefused
from energymind_services.data.sources import SourceError, guard_path
from energymind_services.settings import load_dataset_config
from test_channel_registry import old_canonical_frame

CFG = load_dataset_config()
T0 = pd.Timestamp("2018-07-14 00:00")
STEP = pd.Timedelta(minutes=15)
MAP = {"v_l1": ["U_1", "v", "L1", "V"], "v_l2": ["U_2", "v", "L2", "V"], "v_l3": ["U_3", "v", "L3", "V"],
       "p": ["P_TOT", "p", "total", "W"]}


def table(nodes=("n1", "n2", "n3"), steps=8) -> pd.DataFrame:
    rows = [{"timestamp": T0 + k * STEP, "house_id": n, "U_1": 230.0 + k, "U_2": 231.0, "U_3": 229.0,
             "P_TOT": 100.0 * (k + 1), "engineered_x": 7.0} for n in nodes for k in range(steps)]
    return pd.DataFrame(rows)


def build(tmp_path: Path, df: pd.DataFrame, *, inventory=("n1", "n2", "n3"), extra_map=None) -> FeederData:
    path = tmp_path / "wide.parquet"
    df.to_parquet(path)
    cfg = copy.deepcopy(CFG)
    cfg["measured"] = {"format": "wide_table", "path": str(path), "node_column": "house_id",
                       "time_column": "timestamp"}
    cfg["channels"] = {"map": {**MAP, **(extra_map or {})},
                       "derived": {"v": {"from": ["v_l1", "v_l2", "v_l3"], "how": "mean", "unit": "V"}},
                       "net_of_pv": ["p"], "unused_prefixes": [], "unused": []}
    cfg["boundary"] = {"simulated": [], "map": {}}
    inv = pd.DataFrame({"house_id": list(inventory), "has_pv": [0] * len(inventory)})
    return FeederData(cfg, tmp_path, inv)


def test_csv_source_gives_todays_frames():
    data = FeederData.load(CFG)
    raw = pd.read_csv(FeederData.measured_path(CFG, "house_05"), parse_dates=["timestamp"]).set_index("timestamp")
    expected = old_canonical_frame(raw)
    expected.index = expected.index.tz_localize("Africa/Tunis")
    pd.testing.assert_frame_equal(data.frame("house_05"), expected)


def test_wide_table_serves_each_node_with_only_mapped_columns(tmp_path):
    data = build(tmp_path, table())
    f = data.frame("n1")
    assert list(f.columns) == ["v_l1", "v_l2", "v_l3", "p", "v"] and "engineered_x" not in f
    assert len(f) == 8 and str(f.index.tz) == "Africa/Tunis" and f["v_l1"].iloc[2] == 232.0


def test_missing_values_stay_missing(tmp_path):
    df = table()
    df.loc[(df.house_id == "n2") & (df.timestamp == T0 + 3 * STEP), "P_TOT"] = np.nan
    assert pd.isna(build(tmp_path, df).frame("n2")["p"].iloc[3])


def test_duplicate_rows_are_refused(tmp_path):
    df = pd.concat([table(), table().iloc[[0]]])
    with pytest.raises(SourceError, match="1 duplicate"):
        build(tmp_path, df)


def test_unsorted_rows_are_sorted_and_a_skipped_step_is_missing_at_its_own_time(tmp_path):
    df = table()
    df = df[~((df.house_id == "n3") & (df.timestamp == T0 + 5 * STEP))].sample(frac=1, random_state=3)
    f = build(tmp_path, df).frame("n3")
    t5 = (T0 + 5 * STEP).tz_localize("Africa/Tunis")
    assert f.index.is_monotonic_increasing and len(f) == 8 and pd.isna(f["p"].loc[t5])
    assert f["p"].loc[t5 + STEP] == 700.0          # the next step kept its own value: nothing shifted


def test_a_text_column_is_refused_by_name(tmp_path):
    df = table().assign(inverter_status_code="OK")
    with pytest.raises(SourceError, match="inverter_status_code"):
        build(tmp_path, df, extra_map={"inv": ["inverter_status_code", "inverter_status", "total", "1"]})


def test_a_mapped_column_absent_from_the_table_is_refused_by_name(tmp_path):
    with pytest.raises(SourceError, match="P_TOT"):
        build(tmp_path, table().drop(columns=["P_TOT"]))


def test_an_inventory_house_absent_from_the_table_is_refused_by_name(tmp_path):
    with pytest.raises(SourceError, match="n4"):
        build(tmp_path, table(), inventory=("n1", "n2", "n3", "n4"))


def test_a_table_node_absent_from_the_inventory_is_ignored(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        data = build(tmp_path, table(nodes=("n1", "n2", "n3", "n9")))
    assert "n9" not in data.nodes and "n9" in caplog.text


@pytest.mark.parametrize("p", ["x/labels_all_houses.parquet", "x/events/anomaly_events.csv",
                               "x/physical_state/house_01.csv", "x/ground_truth/h.csv", "ground_truth/h.csv"])
def test_never_read_paths_are_refused(p):
    with pytest.raises(GroundTruthRefused):
        guard_path(Path(p), CFG)


def test_ordinary_paths_pass_the_guard():
    guard_path(Path("lightgbm_ready/features_all_houses.parquet"), CFG)
    guard_path(Path("clean/measured/house_01.csv"), CFG)


# ---------------------------------------------------------------- review fix: the R10 guard never fails open
def test_the_guard_refuses_ground_truth_even_when_the_config_lists_nothing():
    for p in ("C:/x/ground_truth/h.csv", "ground_truth/sub/x.csv", "x/house_ground_truth.csv"):
        with pytest.raises(GroundTruthRefused):
            guard_path(Path(p), {})


def test_a_child_config_can_add_never_read_patterns_but_not_drop_the_base_ones(tmp_path):
    from energymind_services.settings import load_dataset_config as load
    (tmp_path / "base.yaml").write_text("layout: {root: x}\nnever_read: ['*label*']\n", encoding="utf-8")
    (tmp_path / "child.yaml").write_text("extends: base.yaml\nnever_read: ['*secret*']\n", encoding="utf-8")
    assert set(load(str(tmp_path / "child.yaml"))["never_read"]) == {"*label*", "*secret*"}


def test_rows_off_the_cadence_are_refused_with_a_count_not_dropped(tmp_path):
    df = table()
    df.loc[df.house_id == "n1", "timestamp"] += pd.Timedelta(minutes=7)           # one house's clock is 7 minutes off
    with pytest.raises(SourceError, match=r"8 rows? .*off the 15-minute grid"):
        build(tmp_path, df)


def test_a_finer_cadence_table_is_refused_too(tmp_path):
    rows = [{"timestamp": T0 + k * pd.Timedelta(minutes=5), "house_id": n, "U_1": 230.0, "U_2": 231.0, "U_3": 229.0,
             "P_TOT": 1.0, "engineered_x": 0.0} for n in ("n1", "n2", "n3") for k in range(24)]
    with pytest.raises(SourceError, match="off the 15-minute grid"):
        build(tmp_path, pd.DataFrame(rows))
