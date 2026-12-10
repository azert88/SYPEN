"""The law study on the ML owner's injected dataset: their labels are read by the benchmark only, events are taken after
the tolerance-learning slice, and the rows merge with law_power.json."""
from __future__ import annotations

import pytest

from energymind_services.benchmark import injected_study as s
from energymind_services.settings import CONFIGS, calibration_dir, load_dataset_config, measured_path

INJ = load_dataset_config(str(CONFIGS / "dataset_injected.yaml"))
pytestmark = pytest.mark.skipif(
    not s.labels_path(INJ).exists() or not (calibration_dir(INJ) / "laws.json").exists(),
    reason="the injected table, its labels or its learned tolerances are not on this machine")


@pytest.fixture(scope="module")
def report(monkeypatch_module):
    monkeypatch_module.setenv("EMS_DATASET_CONFIG", str(CONFIGS / "dataset_injected.yaml"))
    load_dataset_config.cache_clear()
    try:
        return s.run(clean_windows=10, seed=1, limit=40)
    finally:
        load_dataset_config.cache_clear()


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_every_anomaly_type_maps_to_an_agent_cause():
    import energymind_contracts as c
    assert {k for k, _ in s.CELLS.values()} <= set(c.HYPOTHESIS_FAMILY)


def test_rows_have_the_law_power_format_and_clean_cells(report):
    r0 = report["rows"][0]
    assert {"law", "incident", "kind", "channel", "severity", "n"} <= set(r0)
    assert any(r["kind"] == "none" for r in report["rows"]) and report["events"] == 40
    assert all(r["kind"] != "none" or r["incident"] == "clean" for r in report["rows"])


def test_events_are_taken_after_the_learning_slice(report):
    import pandas as pd
    assert pd.Timestamp(report["after"]).month >= 8
