"""The platform (/platform): the project's one web deliverable. Its data endpoints read the agent's own state and audit
trail; a decision still goes through the approval service; the integration registry says what is plugged in."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from energymind_agent.adapters.policy_file import PolicyFilePort as LocalPolicyPort
from energymind_agent.infra.clock import FakeClock
from energymind_agent.infra.config import Settings
from energymind_agent.infra.gateway import Ports
from energymind_agent.coordination.policy import load_policy
from energymind_agent.service.app import create_app

from doubles import FakeApprovals, FakeWorld
from helpers import NOW, POLICY_PATH
from test_service import DET, KEYS, verdict_body

OPR, OPS = {"X-API-Key": "k-operator"}, {"X-API-Key": "k-ops"}
EX = Path(__file__).resolve().parents[2] / "contracts" / "examples"


class NodeContext:
    def get_node_context(self, asset_id, scope_token, snapshot=None):
        d = json.loads((EX / "26_node_context.json").read_text(encoding="utf-8"))
        d["asset"]["asset_id"] = asset_id
        return d


class Replay:
    """The replay service as the platform proxies it."""
    def __init__(self):
        self.state, self.calls = {"state": "idle", "events_done": 0, "events_total": None, "recent": []}, []


@pytest.fixture()
def app_client(tmp_path, monkeypatch):
    clock = FakeClock(NOW)
    world = FakeWorld(truth="sensor_bias", clock=clock)
    policy = load_policy(POLICY_PATH)
    settings = Settings(data_dir=str(tmp_path), hmac_secret="service-test-secret", llm_enabled=False, groq_api_key=None,
                        operator_api_key="k-operator", feeder_url="http://feeder.test", cases_url="http://cases.test",
                        approvals_url="http://approvals.test", **KEYS)
    ports = Ports(context=world, evidence=world, checks=world, simulation=world, retrieval=world,
                  policy=LocalPolicyPort(policy, clock), approvals=FakeApprovals(), node_context=NodeContext())
    from env import planner_agent
    app = create_app(settings, ports=ports, clock=clock, policy=policy, agent=planner_agent)
    return TestClient(app)


def test_the_root_opens_the_platform(app_client):
    r = app_client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/platform"
    assert app_client.get("/platform-classic").status_code == 200
    assert app_client.get("/platform-classic/js/main.js").status_code == 200
    assert app_client.get("/platform-classic/../app.py").status_code == 404


def test_reading_needs_an_operator_or_ops_key(app_client):
    assert app_client.get("/v1/platform/incidents").status_code == 401
    assert app_client.get("/v1/platform/incidents", headers=OPR).status_code == 200
    assert app_client.get("/v1/platform/incidents", headers=OPS).status_code == 200
    assert app_client.get("/v1/platform/incidents", headers=DET).status_code == 403


def test_a_verdict_opens_an_incident_the_platform_lists_and_explains(app_client):
    app_client.post("/v1/verdicts", json=verdict_body(), headers=DET)
    rows = app_client.get("/v1/platform/incidents", headers=OPR).json()
    assert len(rows) == 1 and rows[0]["node"] and rows[0]["state"]
    d = app_client.get(f"/v1/platform/incidents/{rows[0]['investigation_id']}", headers=OPR).json()
    assert d["resource"]["investigation_id"] == rows[0]["investigation_id"]
    assert d["trace"] and all(t.get("incident_id") == rows[0]["incident_id"] for t in d["trace"])
    assert any(t["type"] == "proposal" for t in d["trace"])


def test_the_event_feed_resumes_from_a_cursor(app_client):
    first = app_client.get("/v1/platform/events?after=0", headers=OPR).json()
    app_client.post("/v1/verdicts", json=verdict_body(), headers=DET)
    more = app_client.get(f"/v1/platform/events?after={first['next']}", headers=OPR).json()
    assert more["events"] and more["next"] > first["next"]
    assert all("prev_hash" not in e for e in more["events"])
    again = app_client.get(f"/v1/platform/events?after={more['next']}", headers=OPR).json()
    assert again["events"] == []


def test_the_feeder_is_drawn_from_the_node_context(app_client):
    f = app_client.get("/v1/platform/feeder", headers=OPR).json()
    assert f["source"] == "node_context" and f["buses"] and f["branches"] and f["houses"]
    assert all({"house", "bus"} <= set(h) for h in f["houses"])


def test_the_integration_registry_names_every_port_and_its_owner(app_client):
    rows = app_client.get("/v1/platform/integrations", headers=OPR).json()["ports"]
    names = {r["port"] for r in rows}
    assert {"detector_source", "node_context", "measurements_and_laws", "cases", "approvals", "policy", "llm"} <= names
    for r in rows:
        assert r["owner"] and r["contract"] and "status" in r and r["env"]
    assert next(r for r in rows if r["port"] == "llm")["status"] in ("off", "ok", "error")


def test_without_a_replay_service_the_controls_say_so(app_client):
    r = app_client.get("/v1/platform/replay", headers=OPR)
    assert r.status_code == 503 and "EM_REPLAY_URL" in r.json()["detail"]


def test_the_live_feed_has_a_sentence_for_every_step_the_agent_records():
    """Every trace type the engine writes is told in words on the platform, never shown as a raw code."""
    import re
    pkg = Path(__file__).resolve().parents[1] / "energymind_agent"
    sources = [*pkg.joinpath("engine").glob("*.py"), pkg / "infra" / "gateway.py", pkg / "service" / "app.py",
               pkg / "harness" / "loop.py"]
    types = {m for f in sources for m in re.findall(r'"type":\s*"([a-z_]+)"', f.read_text(encoding="utf-8"))}
    types.discard("json_schema")
    types.discard("function")            # the loop's tool_choice dictionary, not a logged event
    js = (pkg / "service" / "static" / "platform-classic" / "js" / "trail.js").read_text(encoding="utf-8")
    told = set(re.findall(r'case "([a-z_]+)":', js))
    assert types and not types - told, f"no sentence for {sorted(types - told)}"


def _audited_client(tmp_path, *, change_model=False):
    import hashlib
    b = tmp_path / "bundle"
    (b / "model").mkdir(parents=True)
    (b / "model" / "model.json").write_text('{"trees": 1}')
    (b / "model" / "model_config.json").write_text('{"model": "EnergyMind single-house xgboost", "framework_version": "3.2.0"}')
    hashes = {n: hashlib.sha256((b / n).read_bytes()).hexdigest() for n in ("model/model.json", "model/model_config.json")}
    (b / "leakage_audit.json").write_text(json.dumps({"hashes": hashes, "rows": 69888, "suspect": 0, "expected": 56,
                                                      "low_coverage": 0, "ran_at": "2026-11-25T19:00:00+00:00",
                                                      "pairs": []}))
    if change_model:
        (b / "model" / "model.json").write_text('{"trees": 2}')
    clock = FakeClock(NOW)
    world = FakeWorld(truth="sensor_bias", clock=clock)
    policy = load_policy(POLICY_PATH)
    settings = Settings(data_dir=str(tmp_path), hmac_secret="service-test-secret", llm_enabled=False, groq_api_key=None,
                        operator_api_key="k-operator", detector_audit=str(b / "leakage_audit.json"), **KEYS)
    ports = Ports(context=world, evidence=world, checks=world, simulation=world, retrieval=world,
                  policy=LocalPolicyPort(policy, clock), approvals=FakeApprovals())
    from env import planner_agent
    return TestClient(create_app(settings, ports=ports, clock=clock, policy=policy, agent=planner_agent))


def test_integrations_show_the_detector_gate(tmp_path):
    d = _audited_client(tmp_path).get("/v1/platform/integrations", headers=OPR).json()["detector"]
    assert d["model"] == "EnergyMind single-house xgboost" and d["gate"]["suspect"] == 0
    assert d["gate"]["expected"] == 56 and d["gate"]["stale"] is False


def test_integrations_flag_a_stale_detector_audit(tmp_path):
    d = _audited_client(tmp_path, change_model=True).get("/v1/platform/integrations", headers=OPR).json()["detector"]
    assert d["gate"]["stale"] is True


def test_results_route_carries_the_detector_section(app_client, tmp_path, monkeypatch):
    f = tmp_path / "v3_test.json"
    f.write_text(json.dumps({"macro_f1": 0.71, "detect": {"precision": 0.97, "recall": 0.5, "f1": 0.66},
                             "per_type": {"meter_drift": "disabled by the model"}, "blocks": [3, 9, 16, 22],
                             "training_report": {"macro_f1": 0.7296}}))
    monkeypatch.setenv("EM_DETECTOR_RESULTS", str(f))
    monkeypatch.setenv("EM_AGENT_RESULTS", str(tmp_path / "absent.json"))
    d = app_client.get("/v1/platform/results", headers=OPR).json()
    assert d["detector"]["macro_f1"] == 0.71 and d["detector"]["training_report"]["macro_f1"] == 0.7296
    assert d["available"] is False                      # no agent evaluation file: the detector section still shows


# ---------------------------------------------------------------- Try it (jury platform plan Task 3)
def _replay_client(tmp_path, replay_url):
    clock = FakeClock(NOW)
    world = FakeWorld(truth="sensor_bias", clock=clock)
    policy = load_policy(POLICY_PATH)
    settings = Settings(data_dir=str(tmp_path), hmac_secret="service-test-secret", llm_enabled=False, groq_api_key=None,
                        operator_api_key="k-operator", replay_url=replay_url, replay_admin_key="admin-k", **KEYS)
    ports = Ports(context=world, evidence=world, checks=world, simulation=world, retrieval=world,
                  policy=LocalPolicyPort(policy, clock), approvals=FakeApprovals())
    from env import planner_agent
    return TestClient(create_app(settings, ports=ports, clock=clock, policy=policy, agent=planner_agent))


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    def json(self):
        return self._body


def test_try_forwards_to_the_stream_and_hides_the_truth_until_a_proposal(tmp_path, monkeypatch):
    import httpx
    sent = []
    rows = [{"injection_id": "inj-1", "house": "house_02", "fault": "meter_frozen", "description": "Frozen meter",
             "params": {}, "flagged": True, "status": "investigating", "investigation_ids": ["INV-unknown-1"],
             "data_start": "2018-02-14T09:15:00", "data_end": "2018-02-14T15:15:00"}]

    def fake(method, url, **kw):
        sent.append((method, url, kw.get("json")))
        return _Resp(202, {"injection_id": "inj-1"}) if method == "POST" else _Resp(200, rows)

    monkeypatch.setattr(httpx, "request", fake)
    c = _replay_client(tmp_path, "http://replay.test")
    r = c.post("/v1/platform/try", json={"house": "house_02", "fault": "meter_frozen"}, headers=OPR)
    assert r.status_code == 202 and sent[0] == ("POST", "http://replay.test/v1/replay/inject",
                                                {"house": "house_02", "fault": "meter_frozen"})
    got = c.get("/v1/platform/try", headers=OPR).json()
    assert got[0]["fault"] is None and got[0]["params"] is None and got[0]["house"] == "house_02"
    assert got[0]["status"] == "waiting for the agent's proposal"


def test_an_unflagged_try_shows_its_truth_at_once(tmp_path, monkeypatch):
    import httpx
    rows = [{"injection_id": "inj-2", "house": "house_03", "fault": "falsified_under_report", "description": "Tampering",
             "params": {"factor": 0.6}, "flagged": False, "status": "not flagged by the detector",
             "investigation_ids": [], "data_start": "2018-02-14T09:15:00", "data_end": "2018-02-15T09:15:00"}]
    monkeypatch.setattr(httpx, "request", lambda method, url, **kw: _Resp(200, rows))
    got = _replay_client(tmp_path, "http://replay.test").get("/v1/platform/try", headers=OPR).json()
    assert got[0]["fault"] == "falsified_under_report" and got[0]["flagged"] is False


def test_try_says_when_the_stream_service_is_unreachable(tmp_path):
    c = _replay_client(tmp_path, "http://127.0.0.1:9")
    r = c.post("/v1/platform/try", json={"house": "house_02", "fault": "meter_frozen"}, headers=OPR)
    assert r.status_code == 503 and "unreachable" in r.json()["detail"]


def test_no_screen_names_a_teammate():
    """One team voice on the platform (jury plan Task 4): credits live in the README and the report."""
    import re
    static = Path(__file__).resolve().parents[1] / "energymind_agent" / "service" / "static" / "platform-classic"
    hits = [f"{p.name}:{i}" for p in static.rglob("*") if p.suffix in (".js", ".html")
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            if re.search(r"teammate|ML owner|ML team|their detector", line, re.I)]
    assert not hits, hits


def test_noosphere_says_what_is_shared_and_what_stays_local(app_client):
    """Goal 4 (jury plan Task 5): what travels between sites, what never leaves one, why; peers are a design."""
    d = app_client.get("/v1/platform/noosphere", headers=OPR).json()
    assert {s["kind"] for s in d["shared"]} == {"case_card", "calibration", "detector_bundle"}
    assert all(s["what"] and s["example"] for s in d["shared"])
    assert any("raw readings" in x["what"] for x in d["local"]) and all(x["why"] for x in d["local"])
    assert d["peers"] and all(p["status"] == "design" for p in d["peers"])
    assert len(d["protocol"]) == 5 and "cards" in d and "retrievals" in d


def test_results_route_carries_the_running_cost(app_client, tmp_path, monkeypatch):
    f = tmp_path / "running_cost.json"
    f.write_text(json.dumps({"investigations": 4, "tokens_p50": 33362, "calls_p50": 8,
                             "free_tier_investigations_per_day": 5, "per_month": None}))
    monkeypatch.setenv("EM_RUNNING_COST", str(f))
    monkeypatch.setenv("EM_AGENT_RESULTS", str(tmp_path / "absent.json"))
    d = app_client.get("/v1/platform/results", headers=OPR).json()
    assert d["running"]["free_tier_investigations_per_day"] == 5 and d["running"]["per_month"] is None


def test_the_footer_names_a_recorded_demo_store(tmp_path):
    clock = FakeClock(NOW)
    world = FakeWorld(truth="sensor_bias", clock=clock)
    policy = load_policy(POLICY_PATH)
    settings = Settings(data_dir=str(tmp_path), hmac_secret="service-test-secret", llm_enabled=False, groq_api_key=None,
                        operator_api_key="k-operator", demo_recorded="2026-11-26", **KEYS)
    ports = Ports(context=world, evidence=world, checks=world, simulation=world, retrieval=world,
                  policy=LocalPolicyPort(policy, clock), approvals=FakeApprovals())
    from env import planner_agent
    c = TestClient(create_app(settings, ports=ports, clock=clock, policy=policy, agent=planner_agent))
    assert c.get("/v1/platform/integrations", headers=OPR).json()["demo_recorded"] == "2026-11-26"


def test_the_live_stream_status_reaches_the_page_with_its_clock(tmp_path, monkeypatch):
    """Live clock plan Task 3: the page reads the feeder clock, the step summary and the strip through the platform."""
    import httpx
    status = {"state": "running", "pace": "fast", "step_s": 5, "position": "2018-02-12T09:15:00+01:00",
              "summary": {"time": "2018-02-12T09:00:00+01:00", "power_kw": {"house_01": 1.2}, "flagged": [], "injected": []},
              "strip": [{"time": "2018-02-12T09:00:00+01:00", "flagged": [], "injected": []}], "queue": [], "current": None}
    monkeypatch.setattr(httpx, "request", lambda method, url, **kw: _Resp(200, status))
    got = _replay_client(tmp_path, "http://replay.test").get("/v1/platform/replay", headers=OPR).json()
    assert got["pace"] == "fast" and got["summary"]["power_kw"] == {"house_01": 1.2} and len(got["strip"]) == 1


def test_a_demo_stream_starts_at_a_scenario_through_the_platform(tmp_path, monkeypatch):
    """The operator starts the stream at a scenario window: the platform forwards the id and lists the public catalogue."""
    import httpx
    sent = []

    def fake(method, url, **kw):
        sent.append((method, url.rsplit("/v1/", 1)[1], kw.get("json")))
        if url.endswith("/scenarios"):
            return _Resp(200, [{"id": "S1", "tier": "easy", "house": "house_01", "title": "t", "description": "d"}])
        return _Resp(202, {"state": "starting"})
    monkeypatch.setattr(httpx, "request", fake)
    c = _replay_client(tmp_path, "http://replay.test")
    assert c.get("/v1/platform/replay/scenarios", headers=OPR).json()[0]["id"] == "S1"
    assert c.post("/v1/platform/replay/start", json={"scenario": "S1", "junk": 1}, headers=OPR).status_code == 200
    assert sent[-1] == ("POST", "replay/start", {"scenario": "S1"})


def test_the_house_tiers_pass_through_and_a_dataset_without_them_is_a_404(tmp_path, monkeypatch):
    import httpx
    table = [{"house_id": "house_01", "tier": "easy", "type": "A"}]
    answer = {"v": _Resp(200, table)}
    monkeypatch.setattr(httpx, "request", lambda method, url, **kw: answer["v"])
    c = _replay_client(tmp_path, "http://replay.test")
    assert c.get("/v1/platform/replay/houses", headers=OPR).json() == table
    answer["v"] = _Resp(404, {"detail": "this dataset declares no house tiers"})
    r = c.get("/v1/platform/replay/houses", headers=OPR)
    assert r.status_code == 404 and "no house tiers" in r.json()["detail"]


# ---------------------------------------------------------------- record the true cause (live clock plan Task 4)
def test_recording_the_true_cause_makes_a_candidate_card(app_client):
    app_client.post("/v1/verdicts", json=verdict_body(), headers=DET)
    inv = app_client.get("/v1/platform/incidents", headers=OPR).json()[0]["investigation_id"]
    r = app_client.post(f"/v1/platform/incidents/{inv}/outcome",
                        json={"verified_cause": "sensor_bias", "source": "operator"}, headers=OPR)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["candidate"]["verified_cause"] == "sensor_bias" and "house" not in json.dumps(body["candidate"])
    trail = app_client.get("/v1/platform/events?after=0", headers=OPR).json()["events"]
    assert any(e["type"] == "outcome_reviewed" and e["verified_cause"] == "sensor_bias" for e in trail)


def test_a_case_row_says_whether_its_cause_was_recorded(app_client):
    app_client.post("/v1/verdicts", json=verdict_body(), headers=DET)
    row = app_client.get("/v1/platform/incidents", headers=OPR).json()[0]
    assert row["cause_recorded"] is False                         # the Noosphere lists it among the anomalies to approve
    app_client.post(f"/v1/platform/incidents/{row['investigation_id']}/outcome",
                    json={"verified_cause": "sensor_bias", "source": "operator"}, headers=OPR)
    assert app_client.get("/v1/platform/incidents", headers=OPR).json()[0]["cause_recorded"] is True


def test_recording_before_a_proposal_is_refused(app_client):
    r = app_client.post("/v1/platform/incidents/INV-none-1/outcome",
                        json={"verified_cause": "sensor_bias", "source": "operator"}, headers=OPR)
    assert r.status_code == 409 and "has not proposed yet" in r.json()["detail"]


# ---------------------------------------------------------------- publish cards; the shareable package (Task 5)
def _noo_client(tmp_path, *, cases_url=None, with_calibration=True):
    cal = tmp_path / "cal"
    if with_calibration:
        cal.mkdir()
        (cal / "laws.json").write_text(json.dumps({"snapshot_id": "G-1", "params": {"train_fraction": 0.6},
                                                   "laws": {"L4_zone_balance_p": {"*": {"center": 0.0008, "half_width": 0.037, "n": 1950}}}}))
        (cal / "current.json").write_text(json.dumps({"name": "checks-calibration-1",
                                                      "thresholds": {"frozen_run": {"*": 1.0}, "noise_level": {"*": 1481.4}}}))
    clock = FakeClock(NOW)
    world = FakeWorld(truth="sensor_bias", clock=clock)
    policy = load_policy(POLICY_PATH)
    settings = Settings(data_dir=str(tmp_path), hmac_secret="service-test-secret", llm_enabled=False, groq_api_key=None,
                        operator_api_key="k-operator", cases_url=cases_url, cases_reviewer_key="k-rev",
                        calibration_dir=str(cal), **KEYS)
    ports = Ports(context=world, evidence=world, checks=world, simulation=world, retrieval=world,
                  policy=LocalPolicyPort(policy, clock), approvals=FakeApprovals())
    from env import planner_agent
    return TestClient(create_app(settings, ports=ports, clock=clock, policy=policy, agent=planner_agent))


def test_the_noosphere_shows_this_sites_shareable_package(tmp_path):
    pkg = _noo_client(tmp_path).get("/v1/platform/noosphere", headers=OPR).json()["package"]
    assert pkg["laws"] == [{"law": "L4_zone_balance_p", "center": 0.0008, "half_width": 0.037, "n": 1950}]
    assert pkg["checks"] == {"frozen_run": 1.0, "noise_level": 1481.4} and pkg["snapshot"] == "G-1"


def test_publishing_goes_through_the_library_with_the_reviewer_key(tmp_path, monkeypatch):
    import httpx
    sent = []

    def fake(method, url, **kw):
        sent.append((method, url, kw.get("json"), (kw.get("headers") or {}).get("X-API-Key")))
        return _Resp(200, {"case_reference": {"case_id": "C-1", "status": "approved"}})

    monkeypatch.setattr(httpx, "request", fake)
    c = _noo_client(tmp_path, cases_url="http://cases.test")
    r = c.post("/v1/platform/noosphere/candidates/K-1", json={"decision": "approve", "scope": "equipment:smart-3ph"},
               headers=OPR)
    assert r.status_code == 200 and sent[0][:3] == ("POST", "http://cases.test/v1/cases/candidates/K-1/review",
                                                    {"decision": "approve", "scope": "equipment:smart-3ph", "reason": ""})
    assert sent[0][3] == "k-rev"


def test_revoking_a_card_goes_through_the_library_and_is_audited(tmp_path, monkeypatch):
    import httpx
    sent = []

    def fake(method, url, **kw):
        sent.append((method, url, kw.get("json"), (kw.get("headers") or {}).get("X-API-Key")))
        return _Resp(200, {"case_reference": {"case_id": "C-1", "status": "revoked"}})

    monkeypatch.setattr(httpx, "request", fake)
    c = _noo_client(tmp_path, cases_url="http://cases.test")
    r = c.post("/v1/platform/noosphere/cards/C-1/revoke", json={"reason": "duplicate of C-2"}, headers=OPR)
    assert r.status_code == 200, r.text
    assert sent[0] == ("POST", "http://cases.test/v1/cases/C-1/revoke", {"reason": "duplicate of C-2"}, "k-rev")
    trail = c.get("/v1/platform/events?after=0", headers=OPR).json()["events"]
    assert any(e["type"] == "card_revoked" and e["case_id"] == "C-1" and e["reason"] == "duplicate of C-2"
               for e in trail)


def test_revoking_needs_a_reason_and_the_operator(tmp_path):
    c = _noo_client(tmp_path, cases_url="http://cases.test")
    assert c.post("/v1/platform/noosphere/cards/C-1/revoke", json={"reason": "  "}, headers=OPR).status_code == 422
    assert c.post("/v1/platform/noosphere/cards/C-1/revoke", json={"reason": "x"}).status_code == 401


def test_publishing_when_the_library_is_down_says_so(tmp_path):
    c = _noo_client(tmp_path, cases_url="http://127.0.0.1:9")
    r = c.post("/v1/platform/noosphere/candidates/K-1", json={"decision": "approve", "scope": "equipment:smart-3ph"},
               headers=OPR)
    assert r.status_code == 503 and "unreachable" in r.json()["detail"]


def test_the_library_shows_each_card_once_in_its_latest_state(tmp_path, monkeypatch):
    # the library's change log has a line per change: published, then revoked. The page shows the card once, revoked.
    import httpx
    log = [{"case_id": "C-1", "status": "approved", "reason": ""}, {"case_id": "C-2", "status": "approved", "reason": ""},
           {"case_id": "C-1", "status": "revoked", "reason": "duplicate"}]

    class Log(_Resp):
        def raise_for_status(self):
            return None

    monkeypatch.setattr(httpx, "get", lambda url, **kw: Log(200, log))
    c = _noo_client(tmp_path, cases_url="http://cases.test")
    cards = c.get("/v1/platform/noosphere", headers=OPR).json()["cards"]
    assert [(x["case_id"], x["status"]) for x in cards] == [("C-1", "revoked"), ("C-2", "approved")]


def test_the_platform_page_carries_the_new_panels(app_client):
    """Design 5.8: the model on every house, the time on the wall clock, the triage split and scorecard, the case
    story, the simulated inspection and the card's origin."""
    get = lambda p: app_client.get(p).text                                     # noqa: E731
    assert 'id="scoreline"' in get("/platform-classic")
    main = get("/platform-classic/js/main.js")
    assert "/v1/platform/scorecard" in main and "setVerdict" in main and "scored_at" in main
    assert "setVerdict" in get("/platform-classic/js/feeder.js")
    stage = get("/platform-classic/js/stage.js")
    assert "Inspection (simulated)" in stage and "model_lead_tested" in stage and "Closed by the agent" in stage
    assert "scorecard" in get("/platform-classic/js/results.js")
    assert "simulated inspection" in get("/platform-classic/js/noosphere.js")


def test_results_carry_the_weighing_calibration(app_client, tmp_path, monkeypatch):
    cal = tmp_path / "belief_calibration.json"
    cal.write_text(json.dumps({"close_min": 0.95, "limit": 0.1, "reason": "r", "held_out_events": 40,
                               "by_threshold": {"0.95": {"closed": 8, "wrong": 0, "wrong_share": 0.0}},
                               "events": [{"lead": "x", "truth": "y"}]}))
    monkeypatch.setenv("EM_BELIEF_CALIBRATION", str(cal))
    got = app_client.get("/v1/platform/results", headers=OPR).json()["belief_calibration"]
    assert got["close_min"] == 0.95 and got["held_out_events"] == 40 and "events" not in got


def test_the_case_page_shows_the_weighed_evidence(app_client):
    stage = app_client.get("/platform-classic/js/stage.js").text
    assert "weighed" in stage and "belief_updated" in stage and "was among the causes the agent kept" \
        in app_client.get("/platform-classic/js/main.js").text
    assert "belief_calibration" in app_client.get("/platform-classic/js/results.js").text


def test_the_noosphere_macro_f1_is_read_from_the_results_file_never_typed(app_client, tmp_path, monkeypatch):
    """The detector bundle's example once said 'macro F1 0.73' (the teammate's validation score) while our own
    measurement on the test blocks is in results/detector/v4_test.json: the page reads that file."""
    from energymind_agent.service import platform
    assert "0.73" not in json.dumps(platform.NOOSPHERE)
    repo_file = Path(__file__).resolve().parents[2] / "results" / "detector" / "v4_test.json"
    monkeypatch.delenv("EM_DETECTOR_RESULTS", raising=False)
    shared = app_client.get("/v1/platform/noosphere", headers=OPR).json()["shared"]
    bundle = next(s for s in shared if s["kind"] == "detector_bundle")["example"]
    assert f"macro F1 {json.loads(repo_file.read_text(encoding='utf-8'))['macro_f1']:.2f} on blocks" in bundle
    f = tmp_path / "v4_test.json"                         # and it follows the file: a different measurement shows
    f.write_text(json.dumps({"macro_f1": 0.5123}), encoding="utf-8")
    monkeypatch.setenv("EM_DETECTOR_RESULTS", str(f))
    shared = app_client.get("/v1/platform/noosphere", headers=OPR).json()["shared"]
    assert "macro F1 0.51 on blocks" in next(s for s in shared if s["kind"] == "detector_bundle")["example"]
    monkeypatch.setenv("EM_DETECTOR_RESULTS", str(tmp_path / "missing.json"))        # no file: no number is invented
    shared = app_client.get("/v1/platform/noosphere", headers=OPR).json()["shared"]
    assert "(not measured here)" in next(s for s in shared if s["kind"] == "detector_bundle")["example"]


def test_a_case_shows_the_investigations_result_not_the_detectors_doubt():
    from energymind_agent.service.cases import result_of
    assert result_of("investigating", []) == "pending"
    assert result_of("closed", ["grid_voltage_event"]) == "real"
    assert result_of("awaiting_approval", ["battery_charge_failure"]) == "equipment"   # the client's own battery
    assert result_of("closed", ["battery_charge_failure", "battery_discharge_failure"]) == "equipment"
    assert result_of("closed", ["sensor_bias:v", "frozen_or_dropout:p"]) == "data"
    assert result_of("closed", ["benign_pv_ramp"]) == "normal"
    assert result_of("closed", ["model_mismatch"]) == "normal"
    assert result_of("closed", ["grid_voltage_event", "sensor_bias:v"]) == "check"     # two families: never a guess
    assert result_of("awaiting_approval", []) == "check"                             # nothing settled: on-site check
