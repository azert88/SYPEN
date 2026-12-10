"""A new delivery of the ML teammate's bundle is a folder swap, never a code change (sypen design 5.7)."""
from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest

from energymind_services.detector.runtime.plugin import DetectorPlugin, PluginError
from test_detector_runtime import FOLDER, RUNTIME, TZ, needs_folder


@needs_folder
def test_a_new_bundle_folder_is_picked_up_from_the_environment(tmp_path, monkeypatch):
    new = tmp_path / "bundle-v2"
    shutil.copytree(FOLDER, new, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setenv("EMS_DETECTOR_DIR", str(new))
    plugin = DetectorPlugin.load(RUNTIME["plugin"], TZ)
    assert plugin.folder == new.resolve()
    rows = pd.read_csv(FOLDER / "examples" / "sample_inputs.csv")
    expected = json.loads((FOLDER / "examples" / "sample_verdicts.json").read_text(encoding="utf-8"))
    got = plugin.score(rows)
    assert [v["label"] for v in got] == [v["label"] for v in expected]


@needs_folder
def test_a_bundle_that_needs_new_feature_columns_is_refused_with_their_names(tmp_path, monkeypatch):
    new = tmp_path / "bundle-v3"
    shutil.copytree(FOLDER, new, ignore=shutil.ignore_patterns("__pycache__"))
    fc = json.loads((new / "feature_columns.json").read_text(encoding="utf-8"))
    fc["feature_columns"] = [*fc["feature_columns"], "U_harmonic_thd_new"]
    (new / "feature_columns.json").write_text(json.dumps(fc), encoding="utf-8")
    monkeypatch.setenv("EMS_DETECTOR_DIR", str(new))
    plugin = DetectorPlugin.load(RUNTIME["plugin"], TZ)
    with pytest.raises(PluginError, match="U_harmonic_thd_new"):
        plugin.score(pd.read_csv(FOLDER / "examples" / "sample_inputs.csv"))
