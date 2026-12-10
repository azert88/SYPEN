"""The grid context is authoritative, and retrieval results are used with care (plan §3b)."""
from __future__ import annotations

from datetime import timedelta

import pytest

import energymind_contracts as c
from energymind_agent.coordination.coordinator import LocalIncidentCoordinator
from energymind_agent.engine import EngineError
from energymind_agent.case.hypotheses import count_independent_sources

from doubles import FakeGrid
from env import Env
from helpers import NOW, rec, verdict


def coordinator(env, grid):
    return LocalIncidentCoordinator(env.store, env.clock, env.scope, env.policy, grid=grid)


def test_feeder_comes_from_the_grid_not_the_caller(tmp_path):
    env = Env(tmp_path)
    coord = coordinator(env, FakeGrid(feeder="FDR-9"))
    req = coord.ingest(verdict(label="measurement_problem", conf=0.9))
    assert req.incident.feeder_id == "FDR-9"
    with pytest.raises(ValueError, match="grid says"):
        coord.ingest(verdict("H13", label="measurement_problem", conf=0.9), feeder_id="F-wrong")


def test_without_a_grid_service_the_feeder_must_be_given(tmp_path):
    env = Env(tmp_path)
    with pytest.raises(ValueError):
        coordinator(env, None).ingest(verdict(label="measurement_problem", conf=0.9))


def test_section_outage_is_one_incident(tmp_path):
    env = Env(tmp_path)
    grid = FakeGrid(sections={"H11": "FDR-9-S2", "H12": "FDR-9-S2", "H13": "FDR-9-S2"})
    coord = coordinator(env, grid)
    reqs = [coord.ingest(verdict(n, label="physical_event", conf=0.8)) for n in ("H11", "H12", "H13")]
    assert len({r.incident.incident_id for r in reqs}) == 1
    assert reqs[-1].incident.node_ids == ["H11", "H12", "H13"]
    assert env.store.incident_get(reqs[-1].incident.incident_id)["sections"] == ["FDR-9-S2"]


def test_inferred_edge_never_eliminates(tmp_path):
    # no upstream meter: the only remote evidence rests on the two neighbour edges, both unverified
    env = Env(tmp_path, truth="sensor_bias", label="measurement_problem", conf=0.95, hypotheses=("sensor_bias:v",),
              has_upstream=False)
    res = env.engine(grid=FakeGrid(inferred={"H11", "H13"})).investigate(env.request)
    grid_causes = [h for h in res.proposal.hypotheses if h.kind in ("grid_voltage_event", "outage")]
    assert grid_causes and all(h.status != "eliminated" for h in grid_causes)


def test_verified_edges_do_eliminate(tmp_path):
    env = Env(tmp_path, truth="sensor_bias", label="measurement_problem", conf=0.95, hypotheses=("sensor_bias:v",))
    res = env.engine(grid=FakeGrid()).investigate(env.request)
    assert any(h.kind == "grid_voltage_event" and h.status == "eliminated" for h in res.proposal.hypotheses)


def test_two_houses_one_meter_count_once():
    records = [rec("meter:M7", eid="E1"), rec("meter:M7", eid="E2"), rec("meter:H12", eid="E3")]
    assert count_independent_sources(records, suspect_meter="meter:H12") == 1


def test_inferred_meters_are_not_sources():
    records = [rec("meter:H11", "meter:H13", eid="E1")]
    assert count_independent_sources(records, suspect_meter="meter:H12", inferred_meters=["meter:H13"]) == 1


def test_new_topology_snapshot_invalidates_approval(tmp_path):
    env = Env(tmp_path, version=3)
    grid = FakeGrid(snapshot="S1")
    eng = env.engine(grid=grid)
    res = eng.investigate(env.request)
    h = env.action(res, "request_inspection").action_hash
    grid.snapshot = "S2"
    with pytest.raises(EngineError) as e:
        eng.resume(env.thread, env.resume_request(h))
    assert e.value.code == "PRECONDITION_FAILED" and "topology" in e.value.message


def test_signature_is_computed_and_not_empty(tmp_path):
    env = Env(tmp_path, label="measurement_problem", conf=0.9)
    env.engine(grid=FakeGrid()).investigate(env.request)
    q = env.world.last_case_query
    assert q.signature and "confidence_bucket" in q.signature and q.equipment_class == "smart-1ph"
    assert not any(k in str(q.signature) for k in ("H12", "2026", "I17"))


def test_expired_certificate_is_ignored(tmp_path):
    env = Env(tmp_path, label="measurement_problem", conf=0.9)
    env.world.cases = [_hit()]
    env.world.cert_extra = {"expires_at": NOW - timedelta(minutes=1)}
    res = env.engine().investigate(env.request)
    assert res.proposal.retrieved_case_ids == []
    assert any(e["type"] == "certificate_ignored" for e in env.audit.read())


def test_certificate_for_old_version_is_ignored(tmp_path):
    env = Env(tmp_path, label="measurement_problem", conf=0.9, version=3)
    env.world.cases = [_hit()]
    env.world.cert_extra = {"incident_version": 2}
    res = env.engine().investigate(env.request)
    assert res.proposal.retrieved_case_ids == []


def test_missing_facts_reach_recommended_check(tmp_path):
    env = Env(tmp_path, version=3, hypotheses=("sensor_drift:v", "grid_voltage_event"))
    env.world.cert_extra = {"missing_facts": ["terminal_voltage_at_meter"], "contradictions": ["C99"]}
    res = env.engine().investigate(env.request)
    assert "terminal_voltage_at_meter" in res.proposal.missing
    assert "C99" in res.proposal.contradiction_ids


def _hit():
    return c.CaseHit(case_id="C09", case_version=1, similarity=0.8, verified_cause="sensor_bias",
                     equipment_class="smart-1ph", supported_checks=[], review_status="approved",
                     valid_until=NOW + timedelta(days=1), source_hash=c.sha256_of("C09"), staged_gate_passed=True,
                     summary="biais de capteur confirmé par inspection")


class _ScopedGrid(FakeGrid):
    """The graph service checks the scope token, as the real one does: an expired token is refused."""

    def __init__(self, scope, **kw):
        super().__init__(**kw)
        self.scope = scope

    def get_grid(self, asset_id, scope_token, snapshot=None):
        if not self.scope.check(scope_token, asset_id):
            raise PermissionError("scope token does not cover the asset (expired)")
        return super().get_grid(asset_id, scope_token, snapshot)


def test_late_approval_rechecks_the_topology_with_a_fresh_token(tmp_path):
    # the case's own token lives deadline + 600 s; an operator may approve long after that and must not get a
    # permanent 503: the agent re-reads the topology with a short token of its own for that one node
    env = Env(tmp_path, version=3)
    eng = env.engine(grid=_ScopedGrid(env.scope))
    res = eng.investigate(env.request)
    h = env.action(res, "request_inspection").action_hash
    env.clock.advance(25 * 60)
    try:
        eng.resume(env.thread, env.resume_request(h))
    except EngineError as e:
        assert e.code != "DEPENDENCY_UNAVAILABLE", e.message
