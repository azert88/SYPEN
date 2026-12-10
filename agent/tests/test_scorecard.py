"""The scorecard (design 5.6): measured in the open from the audit trail, plus the inspection service's after-the-fact
evaluation as counts. Never a per-case truth."""
from __future__ import annotations

from energymind_agent.service.scorecard import scorecard


def _case(inc, outcomes, reason="none", seconds=100.0, inspect=False):
    rows = [{"type": "proposal", "incident_id": inc, "escalation_reason": reason, "status": "proposed"}]
    rows += [{"type": "policy_decision", "incident_id": inc, "action": a, "outcome": o} for a, o in outcomes]
    rows += [{"type": "investigation_timing", "incident_id": inc, "seconds": seconds}]
    if inspect:
        rows += [{"type": "execution_result", "incident_id": inc, "action": "request_inspection", "state": "succeeded"}]
    return rows


def test_an_empty_run_scores_zeros():
    s = scorecard([], None)
    assert s["cases"] == 0 and s["closed_by_agent"] == 0 and s["to_a_person"]["total"] == 0
    assert s["seconds_to_decision"] == {"median": None, "n": 0} and s["evaluation"] is None


def test_counts_from_a_recorded_trail():
    rows = [*_case("I-1", [("flag_sample", "allow")], seconds=120),
            *_case("I-2", [("flag_sample", "allow"), ("request_inspection", "review")], reason="model_disagrees",
                   seconds=300, inspect=True),
            *_case("I-3", [("flag_sample", "allow"), ("request_inspection", "review")], reason="ambiguous_hypotheses",
                   seconds=200, inspect=True),
            {"type": "model_lead_tested", "incident_id": "I-1", "result": "confirmed"},
            {"type": "model_lead_tested", "incident_id": "I-2", "result": "contradicted"},
            {"type": "inspection_reported", "incident_id": "I-2", "confirmed": True}]
    s = scorecard(rows, {"closed_by_agent": 1, "correct": 1, "wrong": 0, "unknown": 0})
    assert s["cases"] == 3 and s["closed_by_agent"] == 1
    assert s["to_a_person"] == {"total": 2, "by_reason": {"model_disagrees": 1, "ambiguous_hypotheses": 1}}
    assert s["inspections"] == {"confirmed": 1, "contradicted": 0, "pending": 1}
    assert s["model"] == {"tested": 2, "confirmed": 1, "contradicted": 1}
    assert s["seconds_to_decision"] == {"median": 200.0, "n": 3}
    assert s["evaluation"]["correct"] == 1


def test_a_later_version_of_a_case_replaces_the_earlier_one():
    rows = [*_case("I-1", [("request_inspection", "review")], reason="low_confidence"),
            *_case("I-1", [("flag_sample", "allow")])]
    s = scorecard(rows, None)
    assert s["cases"] == 1 and s["closed_by_agent"] == 1 and s["to_a_person"]["total"] == 0


def test_the_route_survives_the_inspection_service_down(tmp_path):
    from test_platform import OPR
    from test_service import build
    client, *_ = build(tmp_path, operator_api_key="k-operator", inspector_api_key="k-ins",
                       inspection_url="http://127.0.0.1:9")
    got = client.get("/v1/platform/scorecard", headers=OPR)
    assert got.status_code == 200 and got.json()["evaluation"] is None and got.json()["evaluation_why"]


def test_the_replay_answers_the_scorecard(tmp_path):
    from fastapi.testclient import TestClient
    from test_replay_platform import FakeTime, app_for
    got = TestClient(app_for(tmp_path, FakeTime())).get("/v1/platform/scorecard")
    assert got.status_code == 200 and "cases" in got.json()


def test_a_case_where_every_action_was_refused_was_handled_by_no_one():
    # found on the live walk: cases resumed hours after a restart had every action denied (evidence too old)
    rows = [*_case("I-1", [("flag_sample", "deny"), ("request_inspection", "deny")]),
            *_case("I-2", [("flag_sample", "allow")])]
    s = scorecard(rows, None)
    assert s["closed_by_agent"] == 1 and s["not_acted"] == 1 and s["to_a_person"]["total"] == 0


def test_closures_on_the_weighing_are_counted():
    rows = [*_case("I-1", [("flag_sample", "allow")]),
            {"type": "outcome_reviewed", "incident_id": "I-1", "source": "weighed"}]
    assert scorecard(rows, None)["closed_by_weighing"] == 1
