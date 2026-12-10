"""The operator sees the agent's reasoning step by step and can ask it a question (plan Task 11)."""
from __future__ import annotations

from test_service import DET, OPS, build, verdict_body

OPERATOR = {"X-API-Key": "k-operator"}


def started(client):
    r = client.post("/v1/verdicts", json=verdict_body(), headers=DET)
    assert r.status_code == 202
    return r.json()["investigation_id"]


def test_trace_route_returns_every_turn_in_order(tmp_path):
    client, *_ = build(tmp_path, operator_api_key="k-operator")
    inv = started(client)
    t = client.get(f"/v1/investigations/{inv}/trace", headers=OPS)
    assert t.status_code == 200
    body = t.json()
    turns = body["turns"]
    assert turns and [x["n"] for x in turns] == sorted(x["n"] for x in turns)
    assert turns[-1]["tool"] == "submit_proposal"
    assert body["agent"]["model"] and body["steps"] >= len({x["n"] for x in turns})
    assert "recommendation" in body


def test_trace_of_an_unknown_investigation_is_404(tmp_path):
    client, *_ = build(tmp_path, operator_api_key="k-operator")
    assert client.get("/v1/investigations/INV-nope-1/trace", headers=OPS).status_code == 404


def test_operator_question_reopens_the_loop_and_is_audited(tmp_path):
    client, app, *_ = build(tmp_path, operator_api_key="k-operator")
    inv = started(client)
    r = client.post(f"/v1/investigations/{inv}/questions", json={"question": "Did the neighbours move too?"},
                    headers=OPERATOR)
    assert r.status_code == 202
    new = r.json()["investigation_id"]
    assert new != inv
    old = client.get(f"/v1/investigations/{inv}", headers=OPS).json()
    assert old["state"] == "superseded"
    trace = client.get(f"/v1/investigations/{new}/trace", headers=OPS).json()
    assert trace["operator_questions"] == ["Did the neighbours move too?"]
    audit = app.state.audit.read()
    assert any(e["type"] == "operator_question" and e["investigation_id"] == inv for e in audit)


def test_question_without_operator_key_is_401_or_403(tmp_path):
    client, *_ = build(tmp_path, operator_api_key="k-operator")
    inv = started(client)
    assert client.post(f"/v1/investigations/{inv}/questions", json={"question": "why?"}).status_code == 401
    assert client.post(f"/v1/investigations/{inv}/questions", json={"question": "why?"},
                       headers=DET).status_code == 403


def test_an_empty_question_is_refused(tmp_path):
    client, *_ = build(tmp_path, operator_api_key="k-operator")
    inv = started(client)
    assert client.post(f"/v1/investigations/{inv}/questions", json={"question": "  "},
                       headers=OPERATOR).status_code == 422


def test_agent_unavailable_is_shown_as_such(tmp_path):
    from fastapi.testclient import TestClient
    from energymind_agent.service.app import create_app
    client, app, clock, approvals, world = build(tmp_path, operator_api_key="k-operator")
    # same service, no agent: the trace says why there is no reasoning to show
    app2 = create_app(app.state.settings, ports=app.state.ports, clock=clock, policy=app.state.policy, agent=None)
    c2 = TestClient(app2)
    inv = c2.post("/v1/verdicts", json=verdict_body(), headers=DET).json()["investigation_id"]
    body = c2.get(f"/v1/investigations/{inv}/trace", headers=OPS).json()
    assert body["turns"] == [] and "GROQ_API_KEY" in body["agent_unavailable"]
    assert "agent unavailable" in body["error"]
