"""Defects found in the live H12 walkthrough (plan W2). Each test failed before its fix."""
from __future__ import annotations

import energymind_contracts as c
from energymind_agent.case.claim_checker import check_draft
from energymind_agent.case.hypotheses import count_independent_sources

from env import Env, effect_actions
from helpers import rec


# ---- 1. the suspect meter never vouches for itself (report 8.3, user decision 2026-11-07) ----
def test_suspect_meter_never_counts_as_independent():
    records = [rec("meter:H12", "window:W44", eid="E92", kind="model_run"),
               rec("meter:H11", "meter:H12", eid="E101")]
    assert count_independent_sources(records, suspect_meter="meter:H12") == 1


def test_two_neighbours_are_two_sources():
    records = [rec("meter:H12", eid="E92", kind="model_run"), rec("meter:H11", "meter:H13", eid="E101")]
    assert count_independent_sources(records, suspect_meter="meter:H12") == 2


def test_suspect_plus_one_neighbour_cannot_auto_quarantine(tmp_path):
    env = Env(tmp_path, label="measurement_problem", conf=0.95, hypotheses=("sensor_bias:v",), neighbours=("H11",),
              has_upstream=False)
    res = env.engine().investigate(env.request)
    assert "quarantine_channel" not in effect_actions(env)
    assert res.proposal.escalation_reason != "none" or \
        "quarantine_channel" not in [a.action for a in res.proposal.proposed_actions]


# ---- 2. an explanation must say what is still open, not only what was ruled out ----
def _draft(text):
    return check_draft(text, [], allowed_numbers=[0.93, 229.4], evidence_ids={"E92", "E101"},
                       evidence_values={"E92": [0.93], "E101": [229.4]}, aliases={"N1"},
                       must_mention=["sensor_bias", "service_connection_fault"])


def test_explanation_omitting_open_causes_is_rejected():
    text = ("The neighbour voltage consistency check (E101) showed neighbours normal (229.4). Grid voltage event and "
            "outage were ruled out. Confidence 0.93 (E92).")
    reasons = _draft(text)
    assert any("sensor_bias" in r for r in reasons) and any("service_connection_fault" in r for r in reasons)


def test_explanation_naming_open_causes_passes():
    text = ("The neighbour check (E101) showed normal neighbours (229.4), so grid causes were ruled out. Still open: "
            "sensor bias and service connection fault. Confidence 0.93 (E92).")
    assert _draft(text) == []


# ---- 3. an inspection is a ticket, not a data flag ----
def test_inspection_result_is_a_ticket_not_a_data_flag(tmp_path):
    env = Env(tmp_path, version=3)
    eng = env.engine()
    res = eng.investigate(env.request)
    h = env.action(res, "request_inspection").action_hash
    eng.resume(env.thread, env.resume_request(h))
    states = [env.executor.status(k) for k in env.effects()]
    inspection = [s for s in states if s.action_hash == h][0]
    assert "ticket" in inspection.detail and "raw value" not in inspection.detail
    tickets = env.store.inspections()
    assert len(tickets) == 1 and tickets[0]["action_hash"] == h and tickets[0]["node_id"] == "H12"
    assert tickets[0]["reason_code"]
    flag = [s for s in states if s.action_hash != h][0]
    assert "raw value kept" in flag.detail
    assert isinstance(flag, c.ExecutionState)


# ---- 4. found by the test bench on real data: an unevaluated check is never a source ----
def test_unsupported_check_lineage_is_never_counted_as_a_source(tmp_path):
    from doubles import FakeWorld
    env = Env(tmp_path, label="measurement_problem", conf=0.99, hypotheses=("sensor_bias:v",))

    class Unsupported(FakeWorld):
        def run_check(self, req):
            res = super().run_check(req)
            # a service that lists every meter it LOOKED at, although it could not evaluate anything
            return res.model_copy(update={
                "outcome": "unsupported", "source_lineage": ["meter:H11", "meter:H13", "meter:TR1-M"],
                "check": c.PhysicsCheckV1(check_id=req.check_id, supported=False, note="gate")})
    world = Unsupported(truth="sensor_bias", clock=env.clock)
    res = env.engine(context=world, evidence=world, checks=world).investigate(env.request)
    state = env.engine().snapshot(res.investigation_id)
    assert state["sources"] == 0
    assert "quarantine_channel" not in effect_actions(env)


# ---- 5. the grid service down never loses a verdict ----
def test_grid_down_accepts_the_callers_feeder_visibly_unverified(tmp_path):
    from energymind_agent.coordination.coordinator import LocalIncidentCoordinator
    from helpers import verdict as mk

    class DownGrid:
        def get_grid(self, *a, **k):
            raise ConnectionError("graph service down")
    env = Env(tmp_path)
    coord = LocalIncidentCoordinator(env.store, env.clock, env.scope, env.policy, grid=DownGrid())
    req = coord.ingest(mk(label="measurement_problem", conf=0.9), feeder_id="FDR-7")
    assert req.incident.feeder_id == "FDR-7"
    assert env.store.incident_get(req.incident.incident_id)["feeder_unverified"] == ["H12"]
    import pytest
    with pytest.raises(ValueError, match="unreachable"):
        coord.ingest(mk("H13", label="measurement_problem", conf=0.9))


# ---- 6. found by the benchmark: an accepted investigation is readable before its first checkpoint ----
def test_accepted_investigation_is_readable_at_once(tmp_path):
    env = Env(tmp_path)
    eng = env.engine()
    thread = eng.accept(env.request)
    res = eng.resource(thread)
    assert res.state == "evidence_received" and res.proposal is None and res.incident_id == "I17"
