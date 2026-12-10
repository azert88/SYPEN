"""The v3 label reader (v3 plan Task 7): labels opened in the benchmark package only, in the long format the studies
and the impact scoring already use."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from energymind_services.benchmark.injected_study import CELLS
from energymind_services.benchmark.v3_labels import V3_SUBTYPE, read_v3_labels, v3_events
from energymind_services.detector.v3_verdict import DERIVED, TYPES
from energymind_services.settings import CONFIGS, load_dataset_config

V3 = load_dataset_config(str(CONFIGS / "dataset_v3.yaml"))
pytestmark = pytest.mark.skipif(not (Path(V3["layout"]["root_abs"]) / "2_labels").exists(),
                                reason="services/data/v3 not set up")


def test_every_v3_type_has_a_study_cell_and_a_check_subtype():
    model_types = set(TYPES) - DERIVED                 # the labels are the model's 14; sensor_fault is derived by the merge
    assert model_types <= set(CELLS)
    assert set(V3_SUBTYPE) == model_types


def test_v3_events_match_the_published_count():
    ev = v3_events(V3, after=None)
    assert len({e["event_id"] for e in ev}) == 492
    many = [e for e in ev if e["event_id"] == 9]                      # an undervoltage on all 13 houses
    assert len(many) == 13 and all(e["type"] == "sustained_undervoltage" for e in many)
    e = many[0]
    assert str(e["start"].tz) == "Africa/Tunis" and e["end"] - e["start"] == pd.Timedelta(hours=2.25) - pd.Timedelta(minutes=15)


def test_v3_events_after_a_time_are_filtered():
    after = pd.Timestamp("2018-08-07", tz="Africa/Tunis")
    assert all(e["start"] >= after for e in v3_events(V3, after=after))


def test_v3_labels_long_format():
    lab = read_v3_labels(V3)
    assert set(lab.columns) >= {"timestamp", "house_id", "is_anomaly", "anomaly_type", "event_id"}
    assert (lab.is_anomaly == 1).all() and lab.anomaly_type.isin(TYPES).all()
    one = lab[(lab.event_id == 443)]
    assert set(one.house_id) == {"house_04"} and set(one.anomaly_type) == {"falsified_under_report"}
