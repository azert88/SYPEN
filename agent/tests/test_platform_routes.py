"""Data routes for the stage and the Inside page (platform plan Task 2)."""
from __future__ import annotations

import json

from test_platform import OPR, app_client  # noqa: F401 - fixture


def test_feeder_carries_the_symbols_the_diagram_draws(app_client):
    f = app_client.get("/v1/platform/feeder", headers=OPR).json()
    assert f["source"] == "node_context" and f["houses"]
    h = f["houses"][0]
    assert {"house", "bus", "pv_kwp", "battery_kwh", "meter_id"} <= set(h)
    assert "trafo_bus" in f


def test_agent_route_names_the_model_tools_and_budget(app_client):
    a = app_client.get("/v1/platform/agent", headers=OPR).json()
    assert a["model"] and "submit_proposal" in a["tools"] and a["max_turns"] >= 1 and a["deadline_s"] > 0


def test_cases_route_survives_a_dead_cases_service(app_client):
    c = app_client.get("/v1/platform/cases", headers=OPR).json()
    assert c["available"] is False and c["why"] and c["retrievals"] == []


def test_explore_without_a_graph_port_is_503(app_client):
    r = app_client.get("/v1/platform/explore/H12", params={"relation": "meters", "depth": 1}, headers=OPR)
    assert r.status_code == 503


def test_results_reads_the_agent_evaluation(app_client, tmp_path, monkeypatch):
    p = tmp_path / "eval.json"
    p.write_text(json.dumps({"summary": {"agent": {"events": 30, "agent_concluded": 4}, "phase1": {"events": 91}},
                             "rows": {"agent": [{"event": 1}]}, "from": "2018-11-01", "to": "2019-01-01"}),
                 encoding="utf-8")
    monkeypatch.setenv("EM_AGENT_RESULTS", str(p))
    r = app_client.get("/v1/platform/results", headers=OPR).json()
    assert r["available"] is True and r["summary"]["agent"]["agent_concluded"] == 4 and r["rows"]["agent"]


def test_results_says_why_when_missing(app_client, tmp_path, monkeypatch):
    monkeypatch.setenv("EM_AGENT_RESULTS", str(tmp_path / "none.json"))
    r = app_client.get("/v1/platform/results", headers=OPR).json()
    assert r["available"] is False and "ml_impact_e2e" in r["why"]


def test_new_routes_need_a_read_key(app_client):
    for path in ("/v1/platform/agent", "/v1/platform/cases", "/v1/platform/results"):
        assert app_client.get(path).status_code == 401
