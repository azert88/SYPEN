"""The ML teammate's v3 dataset as a declared measurement source (v3 plan Task 1). Needs services/data/v3 (built once
by `python -m energymind_services.data.v3_setup --from <dataset dir>`); skipped when it is absent."""
from __future__ import annotations

from pathlib import Path

import pytest

from energymind_services.data.feeder_data import FeederData
from energymind_services.data.sources import GroundTruthRefused, guard_path
from energymind_services.settings import CONFIGS, load_dataset_config

V3 = load_dataset_config(str(CONFIGS / "dataset_v3.yaml"))
pytestmark = pytest.mark.skipif(not (Path(V3["layout"]["root_abs"]) / "house_inventory.csv").exists(),
                                reason="services/data/v3 not set up (energymind_services.data.v3_setup)")


@pytest.fixture(scope="module")
def fd():
    return FeederData.load(V3)


def test_v3_source_serves_13_houses_and_the_measured_transformer(fd):
    assert fd.nodes == [f"house_{i:02d}" for i in range(1, 14)]
    assert fd.house("house_02")["pv_kwp"] == 5.0 and fd.house("house_04")["battery_kwh"] == 5.12
    assert fd.house("house_01")["pv_kwp"] == 0.0 and not fd.house("house_01")["has_pv"]
    v = fd.boundary("v")
    assert len(v) == 35040 and 200 < v.median() < 260          # transformer_U_pu * 230
    # the transformer also feeds other feeders: this feeder's boundary power is the transformer's minus theirs
    import pandas as pd
    t = pd.read_csv(Path(V3["layout"]["root_abs"]) / V3["layout"]["boundary_file"])
    own_kw = (t.transformer_P_kw - t.other_feeders_P_kw).median()
    assert fd.boundary("p").median() == pytest.approx(own_kw * 1000, rel=1e-6)
    from energymind_services.data.feeder_data import ChannelUnavailable
    with pytest.raises(ChannelUnavailable):                       # no other-feeders Q: not declared, never guessed
        fd.boundary("q")
    assert 0 < fd.boundary("loading").median() < 2                # percent -> fraction


def test_v3_source_never_serves_appliances_or_text_columns(fd):
    f = fd.frame("house_02")
    assert not [c for c in f.columns if c.startswith("app_")]
    assert "soc" in f.columns and "transfer_switch" not in f.columns and "inverter_status" not in f.columns


def test_v3_labels_are_refused():
    labels = Path(V3["layout"]["root_abs"]) / "2_labels"
    for name in ("anomaly_events.csv", "labels_test.csv", "split_calendar.csv"):
        with pytest.raises(GroundTruthRefused):
            guard_path(labels / name, V3)


def test_clean_view_is_the_same_feeder_without_anomalies():
    clean = FeederData.load(load_dataset_config(str(CONFIGS / "dataset_v3_clean.yaml")))
    assert clean.nodes == [f"house_{i:02d}" for i in range(1, 14)]
    assert len(clean.boundary("v")) == 35040


def test_truth_load_adds_pv_back_on_v3():
    import pandas as pd
    from energymind_services.benchmark.truth import TruthData
    t = TruthData(V3)
    ts = pd.Timestamp("2018-06-01 12:00", tz="Africa/Tunis")
    p, q, pv = t.loads_at(ts, ["house_02", "house_01"])
    assert pv["house_01"] == 0.0 and pv["house_02"] > 0
    raw = t.frame("house_02").loc[ts]
    assert p["house_02"] == pytest.approx(float(raw.P_TOT) + float(raw.P_PV_W))


def test_v3_context_states_each_houses_own_battery(fd):
    from energymind_services.lawdata.adapters import SimbenchContextSource
    src = SimbenchContextSource(fd, V3)
    assert src.context("house_04").asset.battery_kwh == 5.12
    assert src.context("house_02").asset.battery_kwh == 10.24 and src.context("house_02").asset.pv_kwp == 5.0
    assert src.context("house_01").asset.battery_kwh is None


def test_v3_graph_has_four_pv_battery_houses():
    import os
    if not (os.environ.get("NEO4J_URI") and os.environ.get("NEO4J_PASSWORD")):
        pytest.skip("NEO4J_URI / NEO4J_PASSWORD not set")
    from energymind_knowledge.graph import GraphContextSource
    from neo4j import GraphDatabase
    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ.get("NEO4J_USER", "neo4j"),
                                                              os.environ["NEO4J_PASSWORD"])) as d:
        src = GraphContextSource(d, None)
        ctx = {h: src.context(h) for h in [f"house_{i:02d}" for i in range(1, 14)]}
    assert sorted(h for h, c in ctx.items() if c.asset.pv_kwp) == ["house_02", "house_04", "house_09", "house_11"]
    assert ctx["house_04"].asset.battery_kwh == 5.12
