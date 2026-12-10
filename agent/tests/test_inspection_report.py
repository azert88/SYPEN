"""The simulated inspector's reports reach the agent on its own key (design 5.5): the ticket closes, the finding is
audited as simulated with whether it confirms the agent, and a cause becomes a marked candidate card."""
from __future__ import annotations

import pytest

from test_service import DET, build, verdict_body

INS = {"X-API-Key": "k-inspector"}


@pytest.fixture()
def opened(tmp_path):
    client, app, *_ = build(tmp_path, inspector_api_key="k-inspector")
    client.post("/v1/verdicts", json=verdict_body(), headers=DET)
    inc = app.state.store.incidents_all()[0]["incident_id"]
    app.state.store.inspection_open("INSP-1", inc, 1, "sha256:" + "b" * 64, "H12", "unspecified",
                                    "2026-07-14T17:15:30+00:00")
    return client, app, inc


def test_the_inspector_lists_open_tickets(opened):
    client, _, inc = opened
    got = client.get("/v1/inspections?status=open", headers=INS).json()
    assert [t["ticket_id"] for t in got] == ["INSP-1"] and got[0]["incident_id"] == inc


def test_a_report_needs_the_inspector_key(opened):
    client, *_ = opened
    assert client.get("/v1/inspections?status=open", headers=DET).status_code == 403
    assert client.post("/v1/inspections/INSP-1/report", json={"finding": None}, headers=DET).status_code == 403


def test_a_report_closes_the_ticket_and_makes_a_marked_candidate(opened):
    client, app, inc = opened
    r = client.post("/v1/inspections/INSP-1/report", headers=INS,
                    json={"finding": "sensor_bias", "source": "dataset", "detail": "meter bias", "simulated": True})
    assert r.status_code == 200, r.text
    assert app.state.store.inspections("open") == []
    entry = next(e for e in app.state.audit.read() if e["type"] == "inspection_reported")
    assert entry["finding"] == "sensor_bias" and entry["simulated"] is True and isinstance(entry["confirmed"], bool)
    reviewed = [e for e in app.state.audit.read() if e["type"] == "outcome_reviewed"]
    assert reviewed and reviewed[0]["source"] == "simulated_inspection"
    assert client.post("/v1/inspections/INSP-1/report", headers=INS, json={"finding": None}).status_code == 409


def test_nothing_found_closes_the_ticket_without_a_card(opened):
    client, app, _ = opened
    assert client.post("/v1/inspections/INSP-1/report", headers=INS,
                       json={"finding": None, "detail": "nothing found", "simulated": True}).status_code == 200
    assert not [e for e in app.state.audit.read() if e["type"] == "outcome_reviewed"]


def test_weighed_closures_reach_the_after_the_fact_evaluation(opened):
    client, app, inc = opened
    app.state.audit.append({"type": "outcome_reviewed", "incident_id": inc, "source": "weighed",
                            "verified_cause": "frozen_or_dropout"})
    got = client.get("/v1/inspections/closed-by-agent", headers=INS).json()
    assert [x["verified_cause"] for x in got] == ["frozen_or_dropout"]
