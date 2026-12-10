"""The v4 detector bundle (v4 plan Task 2): the teammate's improve_xgb final model, exported without pickle, scored
from raw readings with 28 days of history, gives what their own code gives on the whole year."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energymind_contracts import ExplanationArtifact, VerdictV1
from energymind_services.settings import CONFIGS, load_dataset_config, load_yaml

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / "detector" / "bundle_v4"
V4CFG = str(CONFIGS / "dataset_v4.yaml")
HAVE_V4 = (Path(load_dataset_config(V4CFG)["layout"]["root_abs"]) / "house_inventory.csv").exists()
FINAL = Path(os.environ.get("EMS_IMPROVE_XGB", r"C:\Users\user\Downloads\PES_PES-main\PES_PES-main\improve_xgb")) \
    / "models" / "final.joblib"
needs_v4 = pytest.mark.skipif(not HAVE_V4, reason="services/data/v4 not set up (energymind_services.data.v4_setup)")


@pytest.fixture(scope="module")
def v4():
    pytest.importorskip("xgboost")
    from energymind_services.detector.runtime.open import open_runtime
    return open_runtime(load_yaml("detector_runtime.yaml"), load_dataset_config(V4CFG))


@pytest.fixture(scope="module")
def year_02():
    """house_02 (PV + battery) over the whole year, featurized by the bundle as their Detector.featurize does."""
    from energymind_services.detector.v4_export import house_inputs
    sys.path.insert(0, str(BUNDLE))
    import v4_features
    m, tm, refs = house_inputs(load_dataset_config(V4CFG), "house_02")
    return v4_features.build_single_house_features(m, tm, "house_02", refs=refs)


def test_the_runtime_config_runs_the_v4_bundle():
    rt = load_yaml("detector_runtime.yaml")["plugin"]
    assert rt["dir"].endswith("bundle_v4") and rt["modules"]["predict"] == "v4_predict"
    assert rt["history_steps"] >= 21 * 96                 # the teammate: at least 21 days of history
    v3 = load_yaml("detector_runtime_v3.yaml")["plugin"]
    assert v3["dir"].endswith("detector/bundle") and "modules" not in v3


@needs_v4
@pytest.mark.skipif(not FINAL.exists(), reason="the teammate's final.joblib is not on this machine")
def test_the_exported_weights_give_the_teammates_probabilities(year_02):
    import joblib
    sys.path.insert(0, str(BUNDLE))
    import v4_predict
    b = joblib.load(FINAL)
    X = year_02.reindex(columns=b["features"]).to_numpy(np.float32)[5000:5400]
    theirs = b["model"].predict_proba(X)
    ours = v4_predict.Detector().predict_proba_full(X)
    assert np.abs(theirs - ours).max() < 1e-5
    assert v4_predict.CFG["thresholds"] == pytest.approx(list(b["thresholds"]), abs=1e-6)


@needs_v4
def test_a_window_with_28_days_of_history_equals_the_whole_year(v4, year_02):
    sys.path.insert(0, str(BUNDLE))
    import v4_predict
    _, source = v4
    rows = source.rows(pd.Timestamp("2018-02-12"), pd.Timestamp("2018-02-13"), nodes=["house_02"])
    assert len(rows) == 96
    det = v4_predict.Detector()
    year = year_02[(year_02.timestamp >= "2018-02-12") & (year_02.timestamp < "2018-02-13")].reset_index(drop=True)
    P = det.predict_proba_full(det._matrix(year))[:, 1:]
    got = rows[[f"p_{t}" for t in v4_predict.LABELS]].to_numpy(float)
    assert np.abs(np.round(P, 4) - got).max() <= 1e-4


@needs_v4
def test_alarms_are_valid_verdicts_with_the_review_band_and_shap(v4):
    plugin, source = v4
    rows = source.rows(pd.Timestamp("2018-02-12"), pd.Timestamp("2018-02-14"))
    out = plugin.score(rows)
    alarms = [(r, v) for (_, r), v in zip(rows.iterrows(), out) if v["label"] != "normal"]
    assert alarms, "two days of a test block with no alarm on 13 houses"
    r, v = alarms[0]
    VerdictV1.model_validate(v)
    assert v["model_version"].startswith("xgb-v4-") and "review" in v["window"]["detector"]
    assert set(v["window"]["cause_probs"]) >= {"normal", "frozen_or_dropout"}
    art = plugin.explain(r.to_frame().T, ["shap"])[0]
    ExplanationArtifact.model_validate(art)
    assert art["fidelity"] == 1.0


@needs_v4
def test_lime_uses_the_v4_background(v4):
    plugin, source = v4
    rows = source.rows(pd.Timestamp("2018-02-12"), pd.Timestamp("2018-02-14"))
    flagged = rows[rows["anomalies"] != "normal"].head(1)
    art = plugin.explain(flagged, ["lime"])[0]
    ExplanationArtifact.model_validate(art)
    assert art["method"] == "lime" and art["attributions"]

@needs_v4
def test_the_live_verdict_reports_the_four_sensor_types_as_sensor_fault(v4):
    """The platform config merges meter_drift, meter_noise, meter_bias_current and voltage_sensor_fault: what is posted
    and what SHAP explains is `sensor_fault`; the label, confidence and probabilities are the model's, unchanged."""
    plugin, source = v4
    four = ("meter_drift", "meter_noise", "meter_bias_current", "voltage_sensor_fault")
    assert plugin.merge == {"sensor_fault": four}
    rows = source.rows(pd.Timestamp("2018-02-12"), pd.Timestamp("2018-02-14"))
    alarms = rows[rows["anomalies"] != "normal"]
    for _, x in alarms.iterrows():                                  # no posted verdict names one of the four
        assert not set(plugin.score(x.to_frame().T)[0]["window"]["detector"]["types"]) & set(four)
    r = alarms.iloc[0].copy()                                       # a real row, its flags set to two sensor types
    r["anomalies"], r["primary_anomaly"] = "meter_drift|meter_noise", "meter_drift"
    v = plugin.score(r.to_frame().T)[0]
    VerdictV1.model_validate(v)
    assert v["window"]["detector"]["types"] == ["sensor_fault"] and v["label"] == "measurement_problem"
    merged, plugin.merge = plugin.merge, {}
    try:
        old = plugin.score(r.to_frame().T)[0]
    finally:
        plugin.merge = merged
    assert old["window"]["detector"]["types"] == ["meter_drift", "meter_noise"]
    assert (v["label"], v["confidence"], v["probs"]) == (old["label"], old["confidence"], old["probs"])
    assert plugin.explain(r.to_frame().T, ["shap"])[0]["target"].startswith("sensor_fault (")
