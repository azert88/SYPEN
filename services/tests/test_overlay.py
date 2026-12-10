"""Overlays of raw rows (jury platform plan Task 1): an injected fault is written once and read by both the feeder (what
the agent's checks and laws see) and the detector runtime."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from energymind_services.data.overlay import OverlayStore
from energymind_services.settings import CONFIGS, load_dataset_config

TZ = "Africa/Tunis"
V3 = load_dataset_config(str(CONFIGS / "dataset_v3.yaml"))
HAVE_V3 = (Path(V3["layout"]["root_abs"]) / "house_inventory.csv").exists()


def frame(steps: int, p: float) -> pd.DataFrame:
    idx = pd.date_range("2018-02-12", periods=steps, freq="15min", tz=TZ)
    return pd.DataFrame({"P_TOT": [p] * steps, "U_1": [230.0] * steps}, index=idx)


def rows(raw: pd.DataFrame, steps: list[int], p: float) -> pd.DataFrame:
    part = raw.iloc[steps].copy()
    part["P_TOT"] = p
    return part.rename_axis("timestamp").reset_index().assign(timestamp=lambda d: d["timestamp"].dt.tz_localize(None))


def test_overlay_rows_replace_only_their_timestamps(tmp_path):
    store = OverlayStore(tmp_path)
    raw = frame(8, 1000.0)
    store.write("house_02", rows(raw, [3, 4], 0.0), "inj-20260126T100000-aaaa")
    out = store.apply("house_02", raw)
    assert out["P_TOT"].tolist() == [1000, 1000, 1000, 0, 0, 1000, 1000, 1000]
    assert out["U_1"].tolist() == [230.0] * 8
    assert store.apply("house_01", raw).equals(raw)


def test_newest_overlay_wins_on_overlap(tmp_path):
    store = OverlayStore(tmp_path)
    raw = frame(8, 1000.0)
    store.write("house_02", rows(raw, [2, 3], 1.0), "inj-20260126T100000-aaaa")
    store.write("house_02", rows(raw, [3, 4], 2.0), "inj-20260126T110000-bbbb")
    assert store.apply("house_02", raw)["P_TOT"].tolist()[2:5] == [1.0, 2.0, 2.0]


def test_the_version_changes_when_an_overlay_is_written(tmp_path):
    store = OverlayStore(tmp_path)
    v0 = store.version()
    store.write("house_02", rows(frame(4, 1.0), [1], 0.0), "inj-20260126T100000-aaaa")
    assert store.version() != v0


@pytest.mark.skipif(not HAVE_V3, reason="services/data/v3 not set up")
def test_feeder_and_detector_see_a_new_overlay(tmp_path, monkeypatch):
    monkeypatch.setenv("EMS_OVERLAY_DIR", str(tmp_path))
    from energymind_services.data.feeder_data import FeederData
    from energymind_services.detector.runtime.raw_stream import RawStreamSource
    fd = FeederData.load(V3)
    det = RawStreamSource(fd, None, 2688, {})                  # the detector's reader (the model is not needed here)
    before = fd.frame("house_02")["p"].copy()
    det_before = det._house("house_02").copy()
    t = before.index[(before.abs() > 50).to_numpy().nonzero()[0][100]]      # a step with real power
    raw = fd.source.raw("house_02")
    one = raw.loc[[t]].copy()
    one["P_TOT"], one["P_1"], one["P_2"], one["P_3"] = 0.0, 0.0, 0.0, 0.0
    OverlayStore(tmp_path).write("house_02", one.rename_axis("timestamp").reset_index()
                                 .assign(timestamp=lambda d: d["timestamp"].dt.tz_localize(None)),
                                 "inj-20260126T100000-cccc")
    assert before.loc[t] != 0.0 and fd.frame("house_02")["p"].loc[t] == 0.0
    naive = t.tz_localize(None)
    h = det._house("house_02").set_index("timestamp")
    assert det_before.set_index("timestamp").loc[naive, "P_TOT"] != 0.0 and h.loc[naive, "P_TOT"] == 0.0
