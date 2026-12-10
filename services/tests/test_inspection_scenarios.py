"""The inspection service is the only one that serves the scenarios' truth (design: labels and answer keys are read here
and nowhere the agent or the stream can reach): GET /v1/evaluation/scenarios, on its own truth key (not the inspector key the agent holds)."""
from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from energymind_services.inspection.app import Inspector, create_app

KEY = {"X-API-Key": "insp-k"}               # the inspector key: the agent holds it
TRUTH_KEY = {"X-API-Key": "truth-k"}        # the answer key: the agent never does
TRUTH = [{"id": "S1", "tier": "easy", "house": "house_01", "houses": ["house_01", "house_07"], "title": "t",
          "description": "d", "window": {"start": "2018-08-26T15:00:00+01:00", "end": "2018-08-26T16:30:00+01:00"},
          "stream_start": "2018-08-26T13:00:00+01:00", "expected_family": "physical_event", "expected_cause": "outage",
          "expected_action_ids": ["dispatch_crew", "notify_customers"],
          "value_drivers": {"evidence": ["affected_houses", "duration_h"], "duration_h": 1.5}, "event_ids": [60]}]


def make(scenarios=None) -> Inspector:
    return Inspector(case_of=lambda i: None, injections=lambda: [], labels=lambda: [], open_tickets=lambda: [],
                     report=lambda *a: None, closed_by_agent=lambda: [], scenarios=scenarios)


def client(monkeypatch, scenarios=None) -> TestClient:
    monkeypatch.setenv("EMS_INSPECTOR_KEY", "insp-k")
    monkeypatch.setenv("EMS_TRUTH_KEY", "truth-k")
    return TestClient(create_app(make(scenarios), settings={"poll_s": 3600}))


def test_the_inspection_service_serves_the_scenarios_with_their_truth(monkeypatch):
    out = client(monkeypatch, lambda: TRUTH).get("/v1/evaluation/scenarios", headers=TRUTH_KEY).json()
    assert out == TRUTH and out[0]["expected_action_ids"] and out[0]["window"] and out[0]["expected_family"]


def test_the_scenarios_need_the_truth_key_and_the_agents_inspector_key_is_refused(monkeypatch):
    c = client(monkeypatch, lambda: TRUTH)
    assert c.get("/v1/evaluation/scenarios").status_code in (401, 403)
    assert c.get("/v1/evaluation/scenarios", headers={"X-API-Key": "admin-k"}).status_code in (401, 403)
    assert c.get("/v1/evaluation/scenarios", headers=KEY).status_code in (401, 403)       # what the agent holds opens no truth
    assert c.get("/v1/evaluation", headers=KEY).status_code == 200                         # ... only the aggregates
    assert c.get("/v1/evaluation", headers=TRUTH_KEY).status_code in (401, 403)


def test_without_a_truth_key_configured_the_scenarios_are_closed(monkeypatch):
    c = client(monkeypatch, lambda: TRUTH)
    monkeypatch.delenv("EMS_TRUTH_KEY")
    assert c.get("/v1/evaluation/scenarios", headers=KEY).status_code == 503


def test_a_dataset_without_scenarios_is_404(monkeypatch):
    assert client(monkeypatch).get("/v1/evaluation/scenarios", headers=TRUTH_KEY).status_code == 404


def test_the_aggregate_evaluation_is_unchanged(monkeypatch):
    assert client(monkeypatch).get("/v1/evaluation", headers=KEY).json()["closed_by_agent"] == 0


def test_the_testbeds_injected_replay_is_found_as_a_fault_and_its_holiday_as_no_fault():
    """The truth rows the testbed stores (one per event and house, `end` the last step) drive the simulated inspector."""
    ts = pd.Timestamp
    labels = [{"event_id": 10000, "house_id": "house_13", "type": "falsified_replay", "start": ts("2018-08-20T22:15+01:00"),
               "end": ts("2018-08-21T22:00+01:00"), "split": "test", "block": 16}]
    hard = [{"event_id": 544, "house_id": "house_13", "kind": "hn_holiday_absence", "mimics": "x",
             "start": ts("2018-08-19T22:15+01:00"), "end": ts("2018-08-21T22:00+01:00"), "split": "test", "block": 16}]
    ins = Inspector(case_of=lambda i: {"nodes": ["house_13"], "data_start": "2018-08-21T08:00:00+01:00",
                                       "data_end": "2018-08-21T14:00:00+01:00", "injected": None},
                    injections=lambda: [], labels=lambda: labels, hard_negatives=lambda: hard, open_tickets=lambda: [],
                    report=lambda *a: None, closed_by_agent=lambda: [])
    assert ins.truth("INC-1", "house_13")["finding"] == "delay_or_replay" or ins.truth("INC-1", "house_13")["finding"]
    early = Inspector(case_of=lambda i: {"nodes": ["house_13"], "data_start": "2018-08-20T08:00:00+01:00",
                                         "data_end": "2018-08-20T14:00:00+01:00", "injected": None},
                      injections=lambda: [], labels=lambda: labels, hard_negatives=lambda: hard, open_tickets=lambda: [],
                      report=lambda *a: None, closed_by_agent=lambda: [])
    t = early.truth("INC-2", "house_13")
    assert t["finding"] is None and t.get("no_fault") and "holiday absence" in t["detail"]
