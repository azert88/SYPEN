"""The ML teammate's v3 detector in sypen (v3 plan Task 2): a byte copy of their detector_xgboost/, features free of
simulator truth, and batch scoring over a history window equal to streaming (detect_latest) on the same readings."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / "detector" / "bundle"
TEAMMATE = Path(r"C:\Users\user\OneDrive\Bureau\PES-energymindv3_teammate")
V3 = REPO / "services" / "data" / "v3" / "1_data_with_anomalies"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def det():
    pytest.importorskip("xgboost")
    sys.path.insert(0, str(BUNDLE))
    try:
        from predict import Detector
        yield Detector()
    finally:
        sys.path.remove(str(BUNDLE))


@pytest.mark.skipif(not TEAMMATE.exists(), reason="the teammate's repo is not on this machine")
def test_bundle_is_the_teammates_copy():
    for f in ("predict.py", "energymind_features.py", "explain.py", "labels.json", "model/model.json",
              "model/model_config.json"):
        assert sha256(BUNDLE / f) == sha256(TEAMMATE / "detector_xgboost" / f), f


def test_model_features_hold_no_simulator_truth_and_no_appliance():
    sys.path.insert(0, str(BUNDLE))
    try:
        from energymind_features import SIMULATOR_TRUTH_FEATURES
    finally:
        sys.path.remove(str(BUNDLE))
    feats = json.loads((BUNDLE / "model" / "model_config.json").read_text())["features"]
    assert not set(feats) & set(SIMULATOR_TRUTH_FEATURES)
    assert not [f for f in feats if f.startswith("app_")]


@pytest.mark.skipif(not V3.exists(), reason="services/data/v3 not set up")
def test_batch_over_history_equals_detect_latest(det):
    house = pd.read_csv(V3 / "houses" / "house_02.csv", parse_dates=["timestamp"])
    house = house[[c for c in house.columns if not c.startswith("app_")]]
    trafo = pd.read_csv(V3 / "transformer.csv", parse_dates=["timestamp"])
    end = int(house.index[house.timestamp == pd.Timestamp("2018-02-12 12:00")][0]) + 1     # test block 3
    lo = end - 2688 - 8
    batch = det.detect(house[lo:end], trafo[lo:end], "house_02", 5.0).iloc[-3:].reset_index(drop=True)
    stream = [det.detect_latest(house[lo:end - k], trafo[lo:end - k], "house_02", 5.0).iloc[0] for k in (2, 1, 0)]
    assert [r.anomalies for r in stream] == list(batch.anomalies)
    for col in [c for c in batch.columns if c.startswith("p_")]:
        assert np.allclose([r[col] for r in stream], batch[col], atol=1e-6), col
