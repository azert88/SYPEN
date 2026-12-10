"""The alarm footprint (case layer, 2026-11-13): how many houses of the node's zone alarm in the same incident. One
house alone points at that house (its meter or its own equipment); most of the zone points at the shared grid. It is
evidence from other houses' detections: it SUPPORTS causes, never rules one out, and never counts as an independent
source toward automation (the alarms are model outputs, not measurements)."""
from __future__ import annotations

import copy

import energymind_contracts as c
from energymind_agent.infra.runtime_config import default_config

from env import Env
from helpers import verdict
from test_law_screen import FULL, Ctx, Laws, _law

LAWS = [_law("L18_data_completeness", "verified", unit="1")]


def run(tmp_path, nodes, ctx=FULL):
    vs = [verdict(n, label="physical_event", conf=0.6 + 0.01 * i, hypotheses=()) for i, n in enumerate(nodes)]
    env = Env(tmp_path, verdicts=vs)
    eng = env.engine(node_context=Ctx(ctx), laws=Laws(LAWS))
    res = eng.investigate(env.request)
    assert res.proposal is not None and c.proposal_violations(res.proposal, env.request) == []
    return eng.snapshot(res.investigation_id)


def supported_by_footprint(st) -> set[str]:
    fp = [e for e in st["evidence"] if e.startswith("E-FP-")]
    return {h["kind"] for h in st["hyps"] if set(fp) & set(h["supporting_evidence_ids"])}


def test_one_house_alone_supports_its_own_meter_and_equipment(tmp_path):
    st = run(tmp_path, ["H12"])
    assert st["footprint"] == "footprint_single"
    assert {"sensor_bias", "outage"} <= supported_by_footprint(st) and "grid_voltage_event" not in supported_by_footprint(st)


def test_most_of_the_zone_together_supports_a_grid_cause(tmp_path):
    assert default_config().footprint.zone_share <= 1.0
    st = run(tmp_path, ["H12", "H11", "H13"])
    assert st["footprint"] == "footprint_zone"
    assert "grid_voltage_event" in supported_by_footprint(st)


def test_the_footprint_never_rules_out_and_never_counts_as_a_source(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    single = run(tmp_path / "a", ["H12"])
    zone = run(tmp_path / "b", ["H12", "H11", "H13"])
    for st in (single, zone):
        fp = [e for e in st["evidence"] if e.startswith("E-FP-")]
        assert fp and not any(set(fp) & set(h["contradicting_evidence_ids"]) for h in st["hyps"])
        assert not any(t.startswith("meter:") for t in st["evidence"][fp[0]]["source_lineage"])


def test_without_a_zone_there_is_no_footprint_and_the_gap_is_named(tmp_path):
    bare = {"asset": copy.deepcopy(FULL["asset"])}
    st = run(tmp_path, ["H12"], ctx=bare)
    assert st.get("footprint") is None and any("footprint" in g for g in st["data_gaps"])
