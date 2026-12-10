"""The contract is the best case: the agent investigates with whatever arrives (plan 2026-11-10, section 2).

Strict producer, tolerant consumer: a broken part is dropped and recorded as a gap, the rest is used. Numbers are never
invented: a verdict whose probabilities are unusable is rejected visibly, everything else is salvaged.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import energymind_contracts as c
from energymind_agent.case.context_intake import from_grid_context, from_verdict, parse_node_context
from energymind_agent.coordination.coordinator import salvage_verdict

from env import Env
from helpers import verdict

EX = Path(__file__).resolve().parents[2] / "contracts" / "examples"
FULL = json.loads((EX / "26_node_context.json").read_text(encoding="utf-8"))


def _raw_verdict(**kw) -> dict:
    d = verdict(label="measurement_problem", conf=0.9).model_dump(mode="json")
    d.update(kw)
    return d


# ---------------------------------------------------------------- verdict salvage
def test_a_valid_verdict_has_no_gap():
    v, gaps = salvage_verdict(_raw_verdict(), source_tz="UTC")
    assert gaps == [] and v.label == "measurement_problem"


def test_unknown_fields_and_hypotheses_are_dropped_not_fatal():
    v, gaps = salvage_verdict(_raw_verdict(hypotheses=["sensor_bias:v", "gremlins"], firmware="x1"), source_tz="UTC")
    assert v.hypotheses == ["sensor_bias:v"]
    assert any("gremlins" in g for g in gaps) and any("firmware" in g for g in gaps)


def test_a_malformed_physics_check_is_dropped_the_good_one_kept():
    raw = _raw_verdict(physics_checks=[{"check_id": "s_equals_vi_l1", "supported": True, "passed": True},
                                       {"check_id": "x", "supported": False, "passed": True}])
    v, gaps = salvage_verdict(raw, source_tz="UTC")
    assert [p.check_id for p in v.physics_checks] == ["s_equals_vi_l1"] and gaps


def test_confidence_inconsistent_with_probs_becomes_unresolved_from_its_own_probs():
    raw = _raw_verdict(probs=[0.1, 0.6, 0.3], label="physical_event", confidence=0.95)
    v, gaps = salvage_verdict(raw, source_tz="UTC")
    assert v.label == "unresolved" and v.confidence == 0.6           # max(probs): nothing invented
    assert any("unresolved" in g for g in gaps)


def test_unusable_probabilities_are_rejected_never_invented():
    with pytest.raises(ValueError, match="probabilit"):
        salvage_verdict(_raw_verdict(probs=[0.5, 0.9]), source_tz="UTC")


def test_no_node_or_no_window_is_rejected():
    with pytest.raises(ValueError, match="node"):
        salvage_verdict(_raw_verdict(node_id=""), source_tz="UTC")
    raw = _raw_verdict()
    raw.pop("end")
    with pytest.raises(ValueError, match="window"):
        salvage_verdict(raw, source_tz="UTC")


# ---------------------------------------------------------------- node context intake
def test_full_context_is_taken_as_is():
    ctx, gaps = parse_node_context(FULL)
    assert gaps == [] and ctx.boundary.meter_id == "meter:J1" and len(ctx.supply_path) == 4


def test_a_broken_meter_drops_with_it_the_boundary_that_needs_it():
    raw = json.loads(json.dumps(FULL))
    j1 = next(m for m in raw["meters"] if m["meter_id"] == "meter:J1")
    j1["location"] = {"asset_id": "H12", "bus_id": "b4"}               # invalid location
    ctx, gaps = parse_node_context(raw)
    assert ctx is not None and "meter:J1" not in {m.meter_id for m in ctx.meters}
    assert ctx.boundary is None and any("boundary" in g for g in gaps)
    assert ctx.neighbours and ctx.supply_path                          # the rest is kept


def test_a_broken_branch_keeps_the_connected_part_of_the_path():
    raw = json.loads(json.dumps(FULL))
    raw["supply_path"][2]["r_ohm"] = -1                                # invalid third branch
    ctx, gaps = parse_node_context(raw)
    assert [b.branch_id for b in ctx.supply_path] == ["L9-6", "L6-4"] and gaps


def test_self_and_garbage_neighbours_are_dropped():
    raw = json.loads(json.dumps(FULL))
    raw["neighbours"] += [{"asset_id": "H12", "relation": "SAME_FEEDER"}, {"relation": "nonsense"}]
    ctx, gaps = parse_node_context(raw)
    assert {n.asset_id for n in ctx.neighbours} == {"H11", "H13", "P7"} and len(gaps) == 2


def test_no_identity_means_no_context():
    ctx, gaps = parse_node_context({"meters": []})
    assert ctx is None and gaps
    assert parse_node_context("not json at all")[0] is None


def test_grid_context_becomes_a_node_context_without_inventing_anything():
    g = c.GridContext.model_validate(json.loads((EX / "21_grid_context.json").read_text(encoding="utf-8")))
    ctx = from_grid_context(g)
    assert ctx.asset.asset_id == g.asset_id and ctx.topology_snapshot_id == g.topology_snapshot_id
    assert {n.asset_id for n in ctx.neighbours} == {n.asset_id for n in g.neighbours}
    assert all(m.channels == [] for m in ctx.meters)                   # channels unknown: not guessed
    assert ctx.boundary is None and ctx.supply_path == []


def test_verdict_alone_gives_an_identity_context():
    ctx = from_verdict(verdict())
    assert ctx.asset.asset_id == "H12" and ctx.meters == []


# ---------------------------------------------------------------- the engine plans with what it has
class NodeContextPort:
    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def get_node_context(self, asset_id, scope_token, snapshot=None):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _run(tmp_path, **ports):
    env = Env(tmp_path, label="measurement_problem", conf=0.93, hypotheses=("sensor_bias:v",))
    eng = env.engine(**ports)
    res = eng.investigate(env.request)
    assert res.proposal is not None and c.proposal_violations(res.proposal, env.request) == []
    return eng.snapshot(res.investigation_id), res


def test_full_node_context_is_used_and_unlocks_the_network_laws(tmp_path):
    st, _ = _run(tmp_path, node_context=NodeContextPort(FULL))
    assert st["context_source"] == "node_context" and st["topology_snapshot_id"] == "G44"
    assert st["inventory"]["laws"]["L6_branch_kvl"]["missing"] == []


def test_junk_node_context_falls_back_and_still_proposes(tmp_path):
    from doubles import FakeGrid
    st, _ = _run(tmp_path, node_context=NodeContextPort({"asset": {"asset_type": "spaceship"}}), grid=FakeGrid())
    assert st["context_source"] == "grid_context" and st["context_gaps"]


def test_no_context_service_at_all_still_proposes(tmp_path):
    class Down:
        def get_grid(self, *a, **k):
            raise ConnectionError("graph down")
    st, res = _run(tmp_path, node_context=NodeContextPort(ConnectionError("down")), grid=Down())
    assert st["context_source"] == "verdict_only" and st["degraded"] is True
    assert all(v["missing"] for v in st["inventory"]["laws"].values())
    assert res.proposal.status in ("unresolved", "fallback", "proposed")


def test_the_proposal_says_what_data_would_let_it_check_more(tmp_path):
    """Found by the stripped-context benchmark (2026-11-10): with no context the proposal's `missing` was empty."""
    class Down:
        def get_grid(self, *a, **k):
            raise ConnectionError("graph down")
    st, res = _run(tmp_path, node_context=NodeContextPort(ConnectionError("down")), grid=Down())
    missing = res.proposal.missing
    assert any(m.startswith("L6_branch_kvl:") for m in missing)               # the law and what it needs
    assert any("node context unavailable" in m for m in missing)              # the context gap itself
    assert len(missing) == len(set(missing))
    # audit 2026-11-10: law requirements are a data request, never the recommended next check, and the explanation
    # already shows them in its law table (no second copy in its "missing" line)
    rec = res.proposal.recommended_check or ""
    assert not any(rec == m for m in missing if m.startswith("L") and ":" in m)
    assert "L6_branch_kvl: " not in res.proposal.explanation.text


def test_a_full_context_asks_only_for_what_it_still_lacks(tmp_path):
    full = json.loads((EX / "26_node_context.json").read_text(encoding="utf-8"))
    st, res = _run(tmp_path, node_context=NodeContextPort(full))
    checkable = {k for k, v in st["inventory"]["laws"].items() if not v["missing"]}
    assert checkable and not any(m.split(":")[0] in checkable for m in res.proposal.missing)


def test_salvaged_input_gaps_reach_the_investigation(tmp_path):
    from energymind_agent.coordination.coordinator import LocalIncidentCoordinator
    env = Env(tmp_path)
    coord = LocalIncidentCoordinator(env.store, env.clock, env.scope, env.policy)
    raw = _raw_verdict(hypotheses=["sensor_bias:v", "gremlins"])
    req = coord.ingest_raw(raw, source_tz="UTC", feeder_id="F1")
    eng = env.engine(coordinator=coord)
    res = eng.investigate(req)
    st = eng.snapshot(res.investigation_id)
    assert any("gremlins" in g for g in st["input_gaps"])


# ---------------------------------------------------------------- found live 2026-11-10: a relation on computed channels
def _meter_with_derived(derived: bool) -> dict:
    raw = json.loads(json.dumps(FULL))
    for m in raw["meters"]:
        if m["meter_id"] == "meter:H12":
            for ch in m["channels"]:
                if ch["channel"] == "i" and derived:
                    ch["derived_from"] = ["s", "v"]
    return raw


def _violated_relation_run(tmp_path, ctx_raw):
    bad = c.PhysicsCheckV1(check_id="s_equals_vi_l1", supported=True, passed=False, normalized_residual=0.4)
    env = Env(tmp_path, verdicts=[verdict(label="measurement_problem", conf=0.93, hypotheses=("sensor_bias:v",),
                                          checks=[bad])])
    eng = env.engine(node_context=NodeContextPort(ctx_raw))
    res = eng.investigate(env.request)
    return eng.snapshot(res.investigation_id)


def test_a_verdict_relation_on_computed_channels_never_eliminates_grid_causes(tmp_path):
    st = _violated_relation_run(tmp_path, _meter_with_derived(True))
    verdict_evidence = "E92"                                   # what apply_physics_evidence would cite
    assert all(verdict_evidence not in h["contradicting_evidence_ids"] for h in st["hyps"])
    assert any(h["kind"] == "service_connection_fault" and h["status"] != "eliminated" for h in st["hyps"])
    assert any("s_equals_vi_l1" in g for g in st["context_gaps"])


def test_a_verdict_relation_on_measured_channels_supports_sensor_causes_and_rules_nothing_out(tmp_path):
    # review 2026-11-11: still evidence (support), never an elimination: one source, never studied on real data
    st = _violated_relation_run(tmp_path, _meter_with_derived(False))
    assert all("E92" not in h["contradicting_evidence_ids"] for h in st["hyps"])
    assert any(h["kind"] == "sensor_bias" and "E92" in h["supporting_evidence_ids"] for h in st["hyps"])
