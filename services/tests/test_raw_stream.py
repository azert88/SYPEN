"""The raw_stream runtime (v3 plan Task 4): the v3 detector scored from raw readings of the measurement source, with
28 days of history, through the existing StreamDriver."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from energymind_contracts import ExplanationArtifact, VerdictV1
from energymind_services.detector.runtime.raw_stream import align_transformer
from energymind_services.settings import CONFIGS, load_dataset_config, load_yaml

V3CFG = str(CONFIGS / "dataset_v3.yaml")
HAVE_V3 = (Path(load_dataset_config(V3CFG)["layout"]["root_abs"]) / "house_inventory.csv").exists()
needs_v3 = pytest.mark.skipif(not HAVE_V3, reason="services/data/v3 not set up")
STEP = pd.Timedelta(minutes=15)


@pytest.fixture(scope="module")
def v3():
    pytest.importorskip("xgboost")
    from energymind_services.detector.runtime.open import open_runtime
    plugin, source = open_runtime(load_yaml("detector_runtime_v3.yaml"), load_dataset_config(V3CFG))
    return plugin, source


def test_missing_transformer_step_is_nan_not_shifted():
    t = pd.date_range("2018-02-12", periods=4, freq=STEP)
    house = pd.DataFrame({"timestamp": t, "P_TOT": [1.0, 2.0, 3.0, 4.0]})
    trafo = pd.DataFrame({"timestamp": t.delete(2), "transformer_P_kw": [10.0, 20.0, 40.0]})
    out = align_transformer(house, trafo)
    assert list(out.timestamp) == list(t)
    assert out.transformer_P_kw.tolist()[:2] == [10.0, 20.0] and pd.isna(out.transformer_P_kw.iat[2])
    assert out.transformer_P_kw.iat[3] == 40.0


@needs_v3
def test_rows_cover_only_the_asked_range_with_full_history(v3):
    _, source = v3
    rows = source.rows(pd.Timestamp("2018-02-12"), pd.Timestamp("2018-02-12 06:00"), nodes=["house_02"])
    assert len(rows) == 24 and rows.timestamp.min() == pd.Timestamp("2018-02-12")
    assert rows.timestamp.max() == pd.Timestamp("2018-02-12 05:45") and set(rows.house_id) == {"house_02"}


@needs_v3
def test_short_history_is_skipped_and_reported(v3):
    _, source = v3
    rows = source.rows(pd.Timestamp("2018-01-05"), pd.Timestamp("2018-01-06"), nodes=["house_01"])
    assert rows.empty and "history shorter than 28 days" in source.report[-1]


@needs_v3
def test_one_verdict_per_row_and_valid_shap_artifacts(v3):
    plugin, source = v3
    rows = source.rows(pd.Timestamp("2018-02-12"), pd.Timestamp("2018-02-14"))
    out = plugin.score(rows)
    assert len(out) == len(rows)
    alarms = [(r, v) for (_, r), v in zip(rows.iterrows(), out) if v["label"] != "normal"]
    assert alarms, "two days of a test block with no alarm on 13 houses"
    r, v = alarms[0]
    VerdictV1.model_validate(v)
    art = plugin.explain(r.to_frame().T, ["shap"])[0]
    ExplanationArtifact.model_validate(art)
    assert art["method"] == "shap" and art["fidelity"] == 1.0 and art["node_id"] == v["node_id"]
    assert art["incident_id"] == v["incident_id"]


@needs_v3
def test_dry_run_over_one_test_day_posts_valid_verdicts(tmp_path, monkeypatch):
    monkeypatch.setenv("EMS_DATASET_CONFIG", V3CFG)
    monkeypatch.setenv("EMS_DETECTOR_RUNTIME", "detector_runtime_v3.yaml")
    load_dataset_config.cache_clear()
    from energymind_services.detector.runtime.__main__ import main
    try:
        main(["--from", "2018-02-12T00:00", "--to", "2018-02-13T00:00", "--dry-run", str(tmp_path)])
    finally:
        load_dataset_config.cache_clear()
    sent = json.loads((tmp_path / "verdicts.json").read_text())
    assert sent and all(VerdictV1.model_validate(b["verdict"]) for b in sent)
    assert all(b["verdict"]["label"] != "normal" for b in sent)


@needs_v3
def test_an_artifact_names_the_verdict_it_explains(v3):
    # the agent attaches an explanation to the verdict whose content_hash equals the artifact's input_hash
    # (coordinator.attach_attribution): both are the hash of the features the model scored
    plugin, source = v3
    rows = source.rows(pd.Timestamp("2018-02-12"), pd.Timestamp("2018-02-14"))
    out = plugin.score(rows)
    r, v = next((r, v) for (_, r), v in zip(rows.iterrows(), out) if v["label"] != "normal")
    for art in plugin.explain(r.to_frame().T, ["shap"]):
        assert art["input_hash"] == v["content_hash"] and art["model_run_id"] == v["model_run_id"]


def test_a_minted_run_id_reaches_verdict_and_artifact_alike():
    from energymind_services.detector.runtime.stream import RunIdentity
    ident = RunIdentity(constant="run-1", token="t0", model_version="xgb-v3")
    v = ident.apply({"model_run_id": "run-1", "probs": [0.1, 0.9, 0.0], "window": {}})
    a = ident.apply({"model_run_id": "run-1", "method": "shap"})
    assert v["model_run_id"] == a["model_run_id"] != "run-1"


@needs_v3
def test_normal_verdicts_keep_their_probability(v3):
    plugin, source = v3
    v = next(x for x in plugin.score(source.rows(pd.Timestamp("2018-02-12"), pd.Timestamp("2018-02-12 06:00")))
             if x["label"] == "normal")
    assert abs(sum(v["probs"]) - 1) < 1e-6 and v["confidence"] == v["probs"][0] > 0.5


@needs_v3
def test_a_flagged_verdict_carries_the_models_cause_probabilities(v3):
    plugin, source = v3
    v = next(x for x in plugin.score(source.rows(pd.Timestamp("2018-02-12"), pd.Timestamp("2018-02-14")))
             if x["label"] != "normal")
    cp = v["window"]["cause_probs"]
    assert abs(sum(cp.values()) - 1) < 1e-6 and "normal" in cp
    lead = v["hypotheses"][0].split(":")[0]
    assert max((k for k in cp if k != "normal"), key=cp.get) == lead


def test_demo_mode_investigates_only_the_most_confident_houses_of_an_event():
    # SYPEN_DEMO_FAST: 11 houses in one event ran 11 investigations at once and exhausted every Groq key's minute
    from energymind_services.detector.runtime.stream import _top_nodes
    per_node = {"h1": [{"confidence": 0.2}], "h2": [{"confidence": 0.9}, {"confidence": 0.1}], "h3": [{"confidence": 0.5}]}
    assert list(_top_nodes(per_node, 2)) == ["h2", "h3"]
    assert _top_nodes(per_node, 0) == per_node
