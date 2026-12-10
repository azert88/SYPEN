"""The published dataset, as the checks see it (FINISH_PLAN Task 3). Runs on the real downloaded data."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from energymind_services.data.channels import CANONICAL, canonical_frame, is_unused
from energymind_services.data.feeder_data import FeederData, GroundTruthRefused
from energymind_services.data.meter import MeterModel
from energymind_services.data.timeline import ReplayTimeline
from energymind_services.data.windows import WindowStore
from energymind_services.settings import load_dataset_config

CFG = load_dataset_config()


@pytest.fixture(scope="module")
def data() -> FeederData:
    return FeederData.load(CFG)


def test_feeder_data_refuses_ground_truth():
    with pytest.raises(GroundTruthRefused):
        FeederData.load(CFG, view="ground_truth")


def test_measured_view_never_opens_a_ground_truth_file(data):
    assert all("ground_truth" not in str(p) for p in data.opened_files)


def test_published_shape(data):
    assert len(data.nodes) == CFG["grid"]["houses"] == 13
    frame = data.frame(data.nodes[0])
    assert len(frame) == CFG["grid"]["steps"] == 35040
    step = (frame.index[1] - frame.index[0]).total_seconds()
    assert step == CFG["grid"]["step_minutes"] * 60
    assert frame.index.tz is not None and str(frame.index.tz) == "Africa/Tunis"


def test_channel_map_covers_all_columns_or_lists_them_as_unused():
    raw = pd.read_csv(FeederData.measured_path(CFG, "house_01"), nrows=2)
    cols = set(raw.columns) - {"timestamp"}
    unmapped = {c for c in cols if c not in set(CANONICAL.values()) and not is_unused(c)}
    assert unmapped == set(), sorted(unmapped)
    frame = canonical_frame(raw.assign(timestamp=pd.to_datetime(raw.timestamp)).set_index("timestamp"))
    for ch in ("v", "i", "p", "q", "s", "pf", "v_l1", "p_l3"):
        assert ch in frame.columns


def test_derived_v_is_the_mean_of_phases(data):
    f = data.frame(data.nodes[0]).iloc[:50]
    assert np.allclose(f["v"], f[["v_l1", "v_l2", "v_l3"]].mean(axis=1))


def test_upstream_meter_has_gain_and_noise_and_is_reproducible(data):
    a = data.upstream("v")
    b = FeederData.load(CFG).upstream("v")
    true_v = data.true_transformer_voltage_v()
    assert a.equals(b)                                     # seeded
    rel = (a - true_v) / true_v
    assert 0 < rel.abs().mean() < 0.01                     # a meter: close to truth, never equal
    assert not np.allclose(a.values, true_v.values)


def test_window_hash_is_the_hash_of_the_bytes(tmp_path, data):
    ws = WindowStore(tmp_path)
    node = data.nodes[0]
    start = data.frame(node).index[1000]
    m1 = ws.commit(data, node, start, start + timedelta(minutes=45))
    m2 = ws.commit(data, node, start, start + timedelta(minutes=45))
    assert m1.content_hash == m2.content_hash and m1.window_id == m2.window_id
    m3 = ws.commit(data.with_edit(node, "v_l1", start, 1.5), node, start, start + timedelta(minutes=45))
    assert m3.content_hash != m1.content_hash             # one changed value changes the hash
    assert ws.read(m1.window_id).shape[0] == 3            # three 15-minute steps


def test_timeline_keeps_evidence_fresh_on_a_real_clock(data):
    node = data.nodes[0]
    data_t = data.frame(node).index[20000].to_pydatetime()
    now = datetime.now(timezone.utc)
    tl = ReplayTimeline(data_t0=data_t, live_t0=now)
    live = tl.to_live(data_t + timedelta(minutes=15))
    assert abs((live - now).total_seconds() - 900) < 1
    assert tl.to_data(live) == data_t + timedelta(minutes=15)


def test_meter_model_matches_the_published_calibration():
    m = MeterModel.from_calibration(CFG)
    assert 0 < m.sigma_u < 0.01 and 0 < m.gain_sd < 0.01
