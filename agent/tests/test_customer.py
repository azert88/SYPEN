"""Backend of the STEG / customer platform: keys bound to a house, the audience of a case, the measured series, the
customer's space (home, messages, replies, requests) and the operator's side of the requests."""
from __future__ import annotations

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

import energymind_contracts as c
from energymind_agent.adapters.policy_file import PolicyFilePort as LocalPolicyPort
from energymind_agent.coordination.policy import load_policy
from energymind_agent.infra.clock import FakeClock
from energymind_agent.infra.config import Settings
from energymind_agent.infra.gateway import Ports
from energymind_agent.service.app import create_app
from energymind_agent.service.cases import audience_of
from energymind_agent.service.platform import load_platform_config

from doubles import FakeApprovals, FakeWorld
from helpers import NOW, POLICY_PATH
from test_platform import NodeContext, OPR
from test_service import DET, KEYS, verdict_body

HOUSE, OTHER = "H12", "H99"
ME, THEM, TM = {"X-API-Key": "k-me"}, {"X-API-Key": "k-them"}, {"X-API-Key": "k-tech"}
STEP = timedelta(minutes=15)


class Store:
    """The measurement store as a double: 15-minute readings of the channels a house `has`, null where it has none.
    Used only here: the service reads it through the same port as the real one."""

    def __init__(self, has=("p", "p_phases", "meter2", "v", "pv", "soc"), evening_kw=3.0, base_kw=0.5):
        self.has, self.evening_kw, self.base_kw, self.queries = set(has), evening_kw, base_kw, []

    def measurements(self, q: c.MeasurementQuery) -> c.MeasurementBatch:
        self.queries.append(q)
        ts, t = [], q.start
        while t < q.end:
            ts.append(t)
            t += STEP
        series = []

        def add(ch, ph, unit, f, need=None):
            if (need or ch) in self.has and (not q.channels or ch in q.channels):
                series.append(c.MeasurementSeries(meter_id=q.meter_ids[0], channel=ch, phase=ph, unit=unit,
                                                  kind="instantaneous", cadence_s=900, timestamps=ts,
                                                  values=[f(x) for x in ts], quality=["measured"] * len(ts)))
        evening = lambda x: self.evening_kw if 18 <= x.hour < 22 else self.base_kw         # noqa: E731
        add("p", "total", "W", lambda x: 1000 * evening(x))
        for ph in ("L1", "L2", "L3"):
            add("p", ph, "W", lambda x: 1000 * evening(x) / 3, need="p_phases")
            add("v", ph, "V", lambda x: 231.0)
        add("v", "total", "V", lambda x: 231.0)
        add("meter2", "total", "W", lambda x: 1000 * evening(x) + 5)
        add("pv", "total", "W", lambda x: 2000.0 if 10 <= x.hour < 16 else 0.0)
        add("soc", "total", "1", lambda x: 0.5)
        return c.MeasurementBatch(series=series)


class Trafo(NodeContext):
    """The node context of the example, with its boundary meter."""

    def get_node_context(self, asset_id, scope_token, snapshot=None):
        d = super().get_node_context(asset_id, scope_token, snapshot)
        d["boundary"] = {**(d.get("boundary") or {}), "meter_id": "meter:TRAFO"}
        return d


class TrafoStore(Store):
    def measurements(self, q):
        self.queries.append(q)
        ts, t = [], q.start
        while t < q.end:
            ts.append(t)
            t += STEP
        mk = lambda ch, unit, v: c.MeasurementSeries(                                     # noqa: E731
            meter_id=q.meter_ids[0], channel=ch, phase="total", unit=unit, kind="instantaneous", cadence_s=900,
            timestamps=ts, values=[v] * len(ts), quality=["measured"] * len(ts))
        return c.MeasurementBatch(series=[mk("loading", "1", 0.42), mk("v", "V", 400.0)])


def build(tmp_path, store=None, **kw):
    clock = FakeClock(NOW)
    world = FakeWorld(truth="sensor_bias", clock=clock)
    policy = load_policy(POLICY_PATH)
    settings = Settings(data_dir=str(tmp_path), hmac_secret="service-test-secret", llm_enabled=False, groq_api_key=None,
                        operator_api_key="k-operator", client_keys=f"k-me:{HOUSE}, k-them:{OTHER}",
                        client_api_key="k-client", tech_manager_api_key="k-tech", **{**KEYS, **kw})
    ports = Ports(context=world, evidence=world, checks=world, simulation=world, retrieval=world,
                  policy=LocalPolicyPort(policy, clock), approvals=FakeApprovals(), node_context=Trafo(),
                  measurements=store if store is not None else Store())
    from env import planner_agent
    return TestClient(create_app(settings, ports=ports, clock=clock, policy=policy, agent=planner_agent))


@pytest.fixture()
def client(tmp_path):
    return build(tmp_path)


@pytest.fixture()
def with_case(client):
    client.post("/v1/verdicts", json=verdict_body(), headers=DET)
    return client


# ---------------- keys bound to a house ----------------
def test_me_says_who_the_key_is(client):
    assert client.get("/v1/me", headers=ME).json() == {"role": "client", "house": HOUSE, "display": f"Home {HOUSE}"}
    op = client.get("/v1/me", headers=OPR).json()
    assert op["role"] == "operator" and op["house"] is None and op["display"]
    old = client.get("/v1/me", headers={"X-API-Key": "k-client"}).json()
    assert old["role"] == "client" and old["house"] is None          # the Noosphere approver, bound to no house
    assert client.get("/v1/me").status_code == 401 and client.get("/v1/me", headers={"X-API-Key": "x"}).status_code == 401


def test_a_customer_key_reads_its_own_house_only(client):
    assert client.get("/v1/customer/home", headers=ME).status_code == 200
    assert client.get("/v1/customer/home", params={"house": HOUSE}, headers=ME).status_code == 200
    assert client.get("/v1/customer/home", params={"house": OTHER}, headers=ME).status_code == 403
    assert client.get("/v1/customer/messages", params={"house": OTHER}, headers=ME).status_code == 403
    assert client.get("/v1/customer/home").status_code == 401


def test_only_a_house_bound_key_opens_the_customer_space(client):
    for key in ("k-client", "k-operator", "k-ops"):
        assert client.get("/v1/customer/home", headers={"X-API-Key": key}).status_code == 403


def test_a_customer_cannot_reach_the_platform_or_what_every_other_role_may_read(client):
    for path in ("/v1/platform/incidents", f"/v1/platform/houses/{HOUSE}/series", "/v1/platform/requests",
                 "/v1/events", "/v1/quality", "/v1/workorders", "/v1/security/noosphere/summary"):
        assert client.get(path, headers=ME).status_code == 403, path
    assert client.post("/v1/security/candidates/x/approve", headers=ME).status_code == 403


def test_client_keys_must_be_key_house_pairs():
    with pytest.raises(ValueError, match="key:house"):
        Settings(client_keys="justakey").client_key_houses()
    assert Settings(client_keys="a:h1,b:h2").client_key_houses() == [("a", "h1"), ("b", "h2")]
    assert Settings(client_keys="  ").client_key_houses() == []


# ---------------- the audience of a case ----------------
def test_audience_follows_the_cause_family():
    a = load_platform_config()["audience"]
    assert audience_of(["pv_underperformance"], a) == "customer"
    assert audience_of(["battery_charge_failure"], a) == "customer"
    assert audience_of(["sensor_bias"], a) == "steg" and audience_of(["falsified_reporting"], a) == "steg"
    assert audience_of(["grid_voltage_event"], a) == "steg"
    assert audience_of(["outage"], a) == "both"
    assert audience_of(["pv_underperformance", "grid_voltage_event"], a) == "both"
    assert audience_of([], a) == "steg"                       # nothing supported yet: the operator first


def test_every_hypothesis_kind_has_an_audience():
    a = load_platform_config()["audience"]
    assert {audience_of([k], a) for k in c.HYPOTHESIS_FAMILY} <= {"steg", "customer", "both"}
    assert set(a["by_family"]) >= set(c.HYPOTHESIS_FAMILY.values())


def test_incident_rows_and_detail_carry_the_audience(with_case):
    rows = with_case.get("/v1/platform/incidents", headers=OPR).json()
    assert rows and rows[0]["audience"] in ("steg", "customer", "both")
    d = with_case.get(f"/v1/platform/incidents/{rows[0]['investigation_id']}", headers=OPR).json()
    assert d["audience"] == rows[0]["audience"] and d["customer_reply"] is None
    assert "model_check" in rows[0] and d["model_check"] == rows[0]["model_check"]   # beside the detector's confidence


def test_the_model_check_says_whether_a_check_confirmed_the_detectors_suspect():
    from energymind_agent.service.cases import model_check
    assert model_check({}) is None                                                 # no suspect: nothing to say
    lead = model_check({"model_suspect": "frozen_or_dropout"})
    assert lead == {"suspect": "frozen_or_dropout", "check": "frozen_run", "result": "not_tested"}
    assert model_check({"model_suspect": "frozen_or_dropout", "model_confirmed": True})["result"] == "confirmed"
    assert model_check({"model_suspect": "frozen_or_dropout", "model_disagrees": True})["result"] == "contradicted"
    assert model_check({"model_suspect": "sensor_bias"}) == {"suspect": "sensor_bias", "check": None, "result": "no_check"}


# ---------------- the measured series ----------------
def test_house_series_is_read_from_the_store_and_ends_at_the_clock(client):
    d = client.get(f"/v1/platform/houses/{HOUSE}/series", params={"hours": 48}, headers=OPR).json()
    assert len(d["t"]) == 48 * 4 and d["band"] == [207, 253]
    assert d["main_kw"][0] == 0.5 and d["check_kw"][0] == 0.505 and set(d["phases"]) == {"L1", "L2", "L3"}
    assert set(d["voltage_v"]) == {231.0} and d["window"]["end_source"] == "clock"
    assert d["window"]["end"] == NOW.isoformat() and d["missing"].get("check") is None


def test_a_channel_the_store_lacks_is_null_with_its_reason(tmp_path):
    cl = build(tmp_path, Store(has=("p", "v")))
    d = cl.get(f"/v1/platform/houses/{HOUSE}/series", headers=OPR).json()
    assert d["check_kw"] is None and "meter2" in d["missing"]["check"]
    assert d["phases"] is None and d["main_kw"] and d["voltage_v"]


def test_the_window_ends_at_the_replay_position(tmp_path, monkeypatch):
    import httpx

    class R:
        status_code, is_success = 200, True
        def json(self):                                                  # noqa: E301
            return {"state": "running", "position": "2018-02-14T09:15:00+01:00"}
    monkeypatch.setattr(httpx, "get", lambda url, **kw: R())
    cl = build(tmp_path, replay_url="http://replay.test", replay_admin_key="admin-k")
    d = cl.get(f"/v1/platform/houses/{HOUSE}/series", params={"hours": 2}, headers=OPR).json()
    assert d["window"]["end"].startswith("2018-02-14T09:15:00") and d["window"]["end_source"] == "replay position"
    assert d["t"][-1].startswith("2018-02-14T09:00:00") and len(d["t"]) == 8


def test_on_the_replay_clock_the_store_is_asked_in_live_time_and_answers_in_dataset_time(tmp_path, monkeypatch):
    """The feeder maps its dataset anchor to its own start (live = data + replay_offset_s, on its /readyz)."""
    import httpx
    from datetime import datetime

    class R:
        status_code, is_success = 200, True
        def __init__(self, url): self.url = url                         # noqa: E301
        def json(self):                                                  # noqa: E301
            return ({"replay_offset_s": 86400.0} if self.url.endswith("/readyz")
                    else {"state": "running", "position": "2018-02-14T09:15:00+01:00"})
    monkeypatch.setattr(httpx, "get", lambda url, **kw: R(url))
    store = Store()
    cl = build(tmp_path, store, replay_url="http://replay.test", replay_admin_key="admin-k", feeder_url="http://feeder.test")
    d = cl.get(f"/v1/platform/houses/{HOUSE}/series", params={"hours": 2}, headers=OPR).json()
    assert store.queries[-1].end == datetime.fromisoformat("2018-02-15T09:15:00+01:00")          # asked in live time
    assert d["t"][-1].startswith("2018-02-14T09:00:00") and len(d["t"]) == 8                     # shown in dataset time


def test_no_measurement_store_is_a_503(tmp_path):
    cl = build(tmp_path)
    cl.app.state.ports.measurements = None
    assert cl.get(f"/v1/platform/houses/{HOUSE}/series", headers=OPR).status_code == 503


def test_transformer_series(tmp_path):
    cl = build(tmp_path, TrafoStore())
    d = cl.get("/v1/platform/transformer/series", params={"hours": 24, "house": HOUSE}, headers=OPR).json()
    stated = next(b["sn_kva"] for b in NodeContext().get_node_context(HOUSE, "")["zone"]["branches"]
                  if b["type"] == "trafo")
    assert d["rating_kva"] == stated and d["loading_pct"][0] == 42.0 and d["voltage_v"][0] == 400.0
    assert len(d["t"]) == 96 and d["meter"] == "meter:TRAFO" and d["missing"] == {}
    assert cl.get("/v1/platform/transformer/series", headers=OPR).status_code in (200, 409)


def test_series_need_an_operator_key(client):
    assert client.get(f"/v1/platform/houses/{HOUSE}/series").status_code == 401
    assert client.get("/v1/platform/transformer/series", headers=DET).status_code == 403


# ---------------- the customer's home ----------------
def test_home_is_computed_from_the_customers_own_readings(client):
    d = client.get("/v1/customer/home", headers=ME).json()
    assert d["house"] == HOUSE and d["now"]["kw"] == 0.5
    assert d["highest_draw"]["kw"] == 3.0 and 18 <= int(d["highest_draw"]["at"][11:13]) < 22
    # 4 evening hours at 3 kW and 20 hours at 0.5 kW
    assert d["kwh_24h"] == 22.0 and d["evening_peak"]["share"] == round(12 / 22, 3)
    v = d["supply_voltage"]
    assert v["within_band"] is True and v["now_v"] == 231.0 and v["band"] == [207, 253]
    assert d["equipment"] == {"has_pv": True, "has_battery": True}
    assert {x["kind"] for x in d["advice"]} == {"load_shift", "battery"}      # no export: PV is fully used
    assert all(x["text"] and x["numbers"] for x in d["advice"])


def test_advice_stays_silent_when_the_readings_give_no_reason(tmp_path):
    cl = build(tmp_path, Store(has=("p", "v"), evening_kw=0.5))
    d = cl.get("/v1/customer/home", headers=ME).json()
    assert d["advice"] == [] and d["equipment"] == {"has_pv": False, "has_battery": False}


def test_pv_advice_when_the_solar_energy_is_exported(tmp_path):
    class Exporting(Store):
        def measurements(self, q):
            b = super().measurements(q)
            return b.model_copy(update={"series": [
                s.model_copy(update={"values": [-1500.0 if 10 <= t.hour < 16 else v
                                                for t, v in zip(s.timestamps, s.values)]})
                if (s.channel, s.phase) == ("p", "total") else s for s in b.series]})
    r = build(tmp_path, Exporting()).get("/v1/customer/home", headers=ME)
    d = r.json()
    assert r.status_code == 200, d
    assert "pv_self_use" in {x["kind"] for x in d["advice"]} and d["export_kwh_24h"] > 0


def test_a_customer_reads_only_its_own_series(client):
    d = client.get("/v1/customer/series", params={"hours": 6}, headers=ME).json()
    assert d["house"] == HOUSE and len(d["t"]) == 24
    assert client.get("/v1/customer/series", params={"house": OTHER}, headers=ME).status_code == 403


# ---------------- messages and replies ----------------
def test_messages_are_the_cases_about_my_house_in_plain_words(with_case):
    mine = with_case.get("/v1/customer/messages", headers=ME).json()["messages"]
    assert len(mine) == 1 and mine[0]["title"] and mine[0]["what_happened"] and mine[0]["reply"] is None
    assert mine[0]["audience"] in ("steg", "customer", "both")
    assert with_case.get("/v1/customer/messages", headers=THEM).json()["messages"] == []
    m = with_case.get(f"/v1/customer/messages/{mine[0]['id']}", headers=ME).json()
    assert m["what_to_do"] and m["who_decides"] and m["decided_by"] in ("person", "ai", "none")
    assert with_case.get(f"/v1/customer/messages/{mine[0]['id']}", headers=THEM).status_code == 404
    assert with_case.get("/v1/customer/messages/INV-none", headers=ME).status_code == 404


def test_a_reply_is_stored_audited_and_shown_on_the_operators_case(with_case):
    mid = with_case.get("/v1/customer/messages", headers=ME).json()["messages"][0]["id"]
    r = with_case.post(f"/v1/customer/messages/{mid}/reply", json={"agree": False, "comment": "I was away"}, headers=ME)
    assert r.status_code == 200 and r.json()["agree"] is False and r.json()["comment"] == "I was away"
    assert with_case.get(f"/v1/customer/messages/{mid}", headers=ME).json()["reply"]["comment"] == "I was away"
    d = with_case.get(f"/v1/platform/incidents/{mid}", headers=OPR).json()
    assert d["customer_reply"]["agree"] is False and d["customer_reply"]["house"] == HOUSE
    audit = with_case.get("/v1/platform/events", headers=OPR).json()["events"]
    e = next(x for x in audit if x["type"] == "customer_reply")
    assert e["house"] == HOUSE and e["agree"] is False and e["comment_chars"] == 10 and "comment" not in e
    # one answer per house: changing it replaces it
    with_case.post(f"/v1/customer/messages/{mid}/reply", json={"agree": True}, headers=ME)
    assert with_case.get(f"/v1/platform/incidents/{mid}", headers=OPR).json()["customer_reply"]["agree"] is True
    assert with_case.post(f"/v1/customer/messages/{mid}/reply", json={"agree": True}, headers=THEM).status_code == 404


def test_the_reply_comment_has_a_limit_from_the_config(with_case):
    mid = with_case.get("/v1/customer/messages", headers=ME).json()["messages"][0]["id"]
    too_long = "x" * (load_platform_config()["customer"]["comment_max"] + 1)
    assert with_case.post(f"/v1/customer/messages/{mid}/reply", json={"agree": True, "comment": too_long},
                          headers=ME).status_code == 422


# ---------------- requests ----------------
def test_a_request_goes_to_the_operator_who_replies(client):
    r = client.post("/v1/customer/requests", json={"subject": "Meter", "text": "My meter display is dark"}, headers=ME)
    assert r.status_code == 201 and r.json()["status"] == "open" and r.json()["house"] == HOUSE
    rid = r.json()["request_id"]
    assert client.get("/v1/customer/requests", headers=THEM).json()["requests"] == []
    inbox = client.get("/v1/platform/requests", headers=OPR).json()
    assert inbox["open"] == 1 and inbox["requests"][0]["request_id"] == rid and inbox["requests"][0]["house"] == HOUSE
    assert client.post(f"/v1/platform/requests/{rid}/reply", json={"text": "A technician will call"},
                       headers=ME).status_code == 403
    done = client.post(f"/v1/platform/requests/{rid}/reply", json={"text": "A technician will call"}, headers=OPR)
    assert done.status_code == 200 and done.json()["status"] == "answered"
    mine = client.get("/v1/customer/requests", headers=ME).json()["requests"][0]
    assert mine["reply"] == "A technician will call" and mine["status"] == "answered"
    assert client.get("/v1/platform/requests", params={"status": "open"}, headers=OPR).json()["requests"] == []
    assert client.post("/v1/platform/requests/R-none/reply", json={"text": "x"}, headers=OPR).status_code == 404
    types = [e["type"] for e in client.get("/v1/platform/events", headers=OPR).json()["events"]]
    assert "customer_request" in types and "request_replied" in types


def test_a_blank_request_is_refused(client):
    assert client.post("/v1/customer/requests", json={"text": "   "}, headers=ME).status_code == 422
    assert client.post("/v1/customer/requests", json={}, headers=ME).status_code == 422


def test_the_audit_stays_valid_after_customer_writes(client):
    client.post("/v1/customer/requests", json={"text": "hello"}, headers=ME)
    assert client.get("/readyz").json()["ready"] is True


# ---------------- CORS for the Next dev server ----------------
def test_cors_only_with_the_dev_switch(tmp_path):
    origin = {"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET",
              "Access-Control-Request-Headers": "x-api-key"}
    assert "access-control-allow-origin" not in build(tmp_path / "a").options("/v1/me", headers=origin).headers
    on = build(tmp_path / "b", dev_cors=True).options("/v1/me", headers=origin)
    assert on.headers["access-control-allow-origin"] == "http://localhost:3000"
    other = build(tmp_path / "c", dev_cors=True).options("/v1/me", headers={**origin, "Origin": "http://evil.test"})
    assert other.headers.get("access-control-allow-origin") != "http://evil.test"


# ---------------- the two web apps ----------------
def test_the_classic_ui_is_served_at_platform_classic(client):
    r = client.get("/platform-classic")
    assert r.status_code == 200 and "/platform-classic/js/main.js" in r.text
    assert client.get("/platform-classic/js/main.js").status_code == 200


def test_platform_serves_the_next_export(client, tmp_path, monkeypatch):
    from energymind_agent.service import platform as P
    out = tmp_path / "export"
    (out / "_next" / "static").mkdir(parents=True)
    (out / "customer").mkdir()
    (out / "index.html").write_text("<html>home</html>", encoding="utf-8")
    (out / "operator.html").write_text("<html>operator</html>", encoding="utf-8")
    (out / "customer" / "index.html").write_text("<html>customer</html>", encoding="utf-8")
    (out / "_next" / "static" / "a.js").write_text("1", encoding="utf-8")
    (out / "steg" / "case").mkdir(parents=True)
    (out / "steg" / "case" / "index.html").write_text("<html>case</html>", encoding="utf-8")
    (out / "tunisia.geojson").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(P, "NEXT", out)
    assert client.get("/platform").text == "<html>home</html>"
    assert client.get("/platform/operator").text == "<html>operator</html>"          # <path>.html
    assert client.get("/platform/customer").text == "<html>customer</html>"          # <path>/index.html
    assert client.get("/platform/steg/case/").text == "<html>case</html>"            # trailingSlash export
    assert client.get("/platform/tunisia.geojson").status_code == 200
    seg = out / "steg" / "case" / "__next.!G" / "steg" / "case"           # Next 16's segment prefetch, dotted -> folders
    seg.mkdir(parents=True)
    (seg / "__PAGE__.txt").write_text("rsc", encoding="utf-8")
    assert client.get("/platform/steg/case/__next.!G.steg.case.__PAGE__.txt?_rsc=x").text == "rsc"
    assert client.get("/platform/steg/case/__next.!G.....__PAGE__.txt").status_code == 404
    assert client.get("/platform/anomalies/INV-1").text == "<html>home</html>"       # client-side route
    js = client.get("/platform/_next/static/a.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"] and "immutable" in js.headers["cache-control"]
    assert client.get("/platform/_next/static/missing.js").status_code == 404
    assert client.head("/platform/_next/static/a.js").status_code == 200          # Next prefetches with HEAD
    assert client.get("/platform/../app.py").status_code == 404
    assert client.get("/platform/%2e%2e/%2e%2e/app.py").status_code == 404


def test_platform_without_an_export_is_a_404(client, tmp_path, monkeypatch):
    from energymind_agent.service import platform as P
    monkeypatch.setattr(P, "NEXT", tmp_path / "none")
    assert client.get("/platform").status_code == 404 and client.get("/platform/x").status_code == 404


# ---------------- the technical manager reads the anomaly views, never writes ----------------
def test_the_technical_manager_reads_the_anomaly_views(with_case):
    iid = with_case.get("/v1/platform/incidents", headers=TM).json()[0]["investigation_id"]
    for path in ("/v1/platform/incidents", f"/v1/platform/incidents/{iid}", "/v1/platform/results",
                 "/v1/platform/scorecard", "/v1/platform/events", "/v1/platform/noosphere", "/v1/platform/feeder",
                 f"/v1/platform/houses/{HOUSE}/series", "/v1/platform/transformer/series?house=" + HOUSE):
        assert with_case.get(path, headers=TM).status_code == 200, path
    assert with_case.get("/v1/platform/replay", headers=TM).status_code != 403       # 503: no replay service here
    # no write route, and no other platform read
    assert with_case.post(f"/v1/platform/incidents/{iid}/outcome", json={}, headers=TM).status_code == 403
    assert with_case.post("/v1/platform/requests/R-x/reply", json={"text": "x"}, headers=TM).status_code == 403
    assert with_case.post("/v1/platform/replay/start", json={}, headers=TM).status_code == 403
    assert with_case.get("/v1/platform/requests", headers=TM).status_code == 403
    assert with_case.get("/v1/customer/home", headers=TM).status_code == 403


def test_results_carry_the_detector_before_and_after_the_merge(client, tmp_path, monkeypatch):
    (tmp_path / "v4_test.json").write_text('{"macro_f1": 0.7}', encoding="utf-8")
    (tmp_path / "v4_test_merged.json").write_text('{"macro_f1": 0.8}', encoding="utf-8")
    monkeypatch.setenv("EM_DETECTOR_RESULTS", str(tmp_path / "v4_test.json"))
    monkeypatch.setenv("EM_AGENT_RESULTS", str(tmp_path / "none.json"))
    d = client.get("/v1/platform/results", headers=OPR).json()
    assert d["detector"]["macro_f1"] == 0.7 and d["detector_merged"]["macro_f1"] == 0.8


def test_a_case_under_the_shown_confidence_floor_is_not_listed(client):
    assert load_platform_config()["live"]["hide_below"] == 0.15
    low = verdict_body()
    low["verdict"].update(label="measurement_problem", confidence=0.10, probs=[0.10, 0.10, 0.80])
    client.post("/v1/verdicts", json=low, headers=DET)
    assert client.get("/v1/platform/incidents", headers=OPR).json() == []     # a 45% case is listed: with_case tests


# ---------------- my cases: what the agent found, in plain words, about my house only ----------------
def test_a_finished_case_with_no_confirmed_cause_does_not_say_still_checking():
    from energymind_agent.service.customer import plain_words
    plain = load_platform_config()["customer"]["plain"]
    still = plain_words({"causes": {}, "state": "investigating"}, plain)
    done = plain_words({"causes": {"open": ["sensor_bias"]}, "state": "closed"}, plain)
    assert still == plain["undecided"] and done == plain["closed_unresolved"] and done["title"] != still["title"]


def test_other_homes_are_never_named_to_a_customer():
    from energymind_agent.service.customer import mask_homes
    text = "H99 and house_07 dropped together while H12 kept its voltage"
    out = mask_homes(text, "H12", ["H12", "H99"])
    assert "H99" not in out and "house_07" not in out and "H12" in out and "a neighbouring home" in out


def test_my_case_carries_the_agents_diagnosis(with_case):
    mid = with_case.get("/v1/customer/messages", headers=ME).json()["messages"][0]["id"]
    m = with_case.get(f"/v1/customer/messages/{mid}", headers=ME).json()
    assert set(m["diagnosis"]) == {"supported", "open", "ruled_out"}
    assert "explanation" in m and (m["explanation"] is None or OTHER not in m["explanation"])
    assert m["detected"]["label"] and "checks_used" in m and m["confidence"] is not None


# ---------------- my equipment ----------------
def test_my_equipment_is_added_listed_and_removed_for_my_house_only(client):
    r = client.post("/v1/customer/equipment", json={"kind": "water_heater", "name": "Water heater", "power_w": 2000,
                                                    "hours_per_day": 2}, headers=ME)
    assert r.status_code == 201 and r.json()["item_id"].startswith("EQ-") and r.json()["house"] == HOUSE
    assert [e["name"] for e in client.get("/v1/customer/equipment", headers=ME).json()["items"]] == ["Water heater"]
    assert client.get("/v1/customer/equipment", headers=THEM).json()["items"] == []
    iid = r.json()["item_id"]
    assert client.delete(f"/v1/customer/equipment/{iid}", headers=THEM).status_code == 404       # not theirs
    assert client.post("/v1/customer/equipment", json={"kind": "fridge", "name": "x", "power_w": 0, "hours_per_day": 1},
                       headers=ME).status_code == 422
    assert client.post("/v1/customer/equipment", json={"kind": "fridge", "name": "x", "power_w": 100, "hours_per_day": 25},
                       headers=ME).status_code == 422
    assert client.delete(f"/v1/customer/equipment/{iid}", headers=ME).status_code == 204
    assert client.get("/v1/customer/equipment", headers=ME).json()["items"] == []
    events = [e for e in client.get("/v1/platform/events", headers=OPR).json()["events"] if e["type"].startswith("equipment_")]
    assert [e["type"] for e in events] == ["equipment_added", "equipment_removed"] and all(e["house"] == HOUSE for e in events)


# ---------------- my weekly report ----------------
def test_the_weekly_report_compares_two_weeks_and_splits_by_my_declared_devices(client):
    client.post("/v1/customer/equipment", json={"kind": "water_heater", "name": "Water heater", "power_w": 2000,
                                                "hours_per_day": 2}, headers=ME)
    rep = client.get("/v1/customer/report", headers=ME).json()
    assert rep["house"] == HOUSE and len(rep["days"]) == 7 and all(d["kwh"] is not None for d in rep["days"])
    assert rep["this_week_kwh"] == pytest.approx(sum(d["kwh"] for d in rep["days"]), abs=0.05)
    assert rep["last_week_kwh"] is not None and len(rep["by_hour_kw"]) == 24
    assert rep["by_hour_kw"][19] > rep["by_hour_kw"][3]                         # the fake meter's evening peak
    [dev] = rep["devices"]
    assert dev["name"] == "Water heater" and dev["kwh"] == pytest.approx(28.0) and dev["estimated"] is True
    assert rep["other_kwh"] == pytest.approx(max(0.0, rep["this_week_kwh"] - 28.0), abs=0.05)
    assert "cases" in rep and client.get("/v1/customer/report", headers=OPR).status_code == 403


def test_a_customer_sees_one_alert_per_incident_its_newest_version(with_case):
    first = with_case.get("/v1/customer/messages", headers=ME).json()["messages"][0]["id"]
    r = with_case.post(f"/v1/investigations/{first}/questions", json={"question": "Did the neighbours move too?"},
                       headers=OPR)
    assert r.status_code == 202
    newest = r.json()["investigation_id"]
    mine = with_case.get("/v1/customer/messages", headers=ME).json()["messages"]
    assert [m["id"] for m in mine] == [newest]
    # the old version still opens from an old link, and the report counts the incident once
    assert with_case.get(f"/v1/customer/messages/{first}", headers=ME).status_code == 200
    assert [c["id"] for c in with_case.get("/v1/customer/report", headers=ME).json()["cases"]] == [newest]


# ---------------- consent: the customer says whether STEG may look at their consumption ----------------
def test_consent_starts_unanswered_and_is_recorded_with_its_time(client):
    assert client.get("/v1/customer/consent", headers=ME).json() == {"house": HOUSE, "status": "unanswered", "at": None}
    r = client.post("/v1/customer/consent", json={"granted": True}, headers=ME)
    assert r.status_code == 200 and r.json()["status"] == "granted" and r.json()["at"]
    assert client.get("/v1/customer/consent", headers=THEM).json()["status"] == "unanswered"      # per house
    assert client.get(f"/v1/platform/houses/{HOUSE}/consent", headers=OPR).json()["status"] == "granted"
    events = [e for e in client.get("/v1/platform/events", headers=OPR).json()["events"] if e["type"] == "customer_consent"]
    assert [(e["house"], e["granted"]) for e in events] == [(HOUSE, True)]


def test_a_refusal_hides_my_consumption_from_steg_until_i_change_my_mind(client):
    assert client.get(f"/v1/platform/houses/{HOUSE}/series?hours=3", headers=OPR).status_code == 200
    client.post("/v1/customer/consent", json={"granted": False}, headers=ME)
    r = client.get(f"/v1/platform/houses/{HOUSE}/series?hours=3", headers=OPR)
    assert r.status_code == 403 and "refused" in r.json()["detail"]
    assert client.get(f"/v1/platform/houses/{OTHER}/series?hours=3", headers=OPR).status_code == 200
    assert client.get("/v1/customer/series?hours=3", headers=ME).status_code == 200             # always my own
    client.post("/v1/customer/consent", json={"granted": True}, headers=ME)
    assert client.get(f"/v1/platform/houses/{HOUSE}/series?hours=3", headers=OPR).status_code == 200
    assert client.post("/v1/customer/consent", json={"granted": True}, headers=OPR).status_code == 403


def test_a_refused_house_is_dropped_from_every_live_power_figure():
    from energymind_agent.service.platform import hide_power
    live = {"summary": {"power_kw": {"H12": 1.2, "H99": 0.4}, "flagged": ["H12"]},
            "strip": [{"power_kw": {"H12": 1.0, "H99": 0.3}}, {"power_kw": {}}]}
    out = hide_power(live, {"H12"})
    assert out["summary"]["power_kw"] == {"H99": 0.4} and out["summary"]["flagged"] == ["H12"]
    assert [s["power_kw"] for s in out["strip"]] == [{"H99": 0.3}, {}]
    assert hide_power(live, set()) is live


# ---------------- request threads: a real conversation, both ways ----------------
def test_a_request_is_a_conversation_both_ways_until_steg_closes_it(client):
    rid = client.post("/v1/customer/requests", json={"subject": "Bill", "text": "My bill doubled"}, headers=ME).json()["request_id"]
    client.post(f"/v1/platform/requests/{rid}/reply", json={"text": "Did you add a heater?"}, headers=OPR)
    r = client.post(f"/v1/customer/requests/{rid}/messages", json={"text": "Yes, in January"}, headers=ME)
    assert r.status_code == 200 and r.json()["status"] == "open"                 # back to STEG
    assert client.post(f"/v1/customer/requests/{rid}/messages", json={"text": "x"}, headers=THEM).status_code == 404
    client.post(f"/v1/platform/requests/{rid}/reply", json={"text": "That explains it"}, headers=OPR)
    t = client.get("/v1/customer/requests", headers=ME).json()["requests"][0]
    assert [(m["author"], m["text"]) for m in t["messages"]] == [
        ("client", "My bill doubled"), ("steg", "Did you add a heater?"), ("client", "Yes, in January"), ("steg", "That explains it")]
    assert t["origin"] == "client" and t["status"] == "answered"
    assert client.post(f"/v1/platform/requests/{rid}/close", headers=OPR).json()["status"] == "closed"
    assert client.post(f"/v1/customer/requests/{rid}/messages", json={"text": "one more"}, headers=ME).status_code == 409


def test_steg_can_write_first_to_one_client(client):
    r = client.post("/v1/platform/requests", json={"house": HOUSE, "subject": "Meter visit",
                                                    "text": "A technician will check your meter on Monday"}, headers=OPR)
    assert r.status_code == 201 and r.json()["origin"] == "steg" and r.json()["status"] == "answered"
    assert [t["subject"] for t in client.get("/v1/customer/requests", headers=ME).json()["requests"]] == ["Meter visit"]
    assert client.get("/v1/customer/requests", headers=THEM).json()["requests"] == []
    assert client.post("/v1/platform/requests", json={"house": HOUSE, "text": "x"}, headers=ME).status_code == 403
    assert client.post("/v1/platform/requests", json={"house": HOUSE, "text": "  "}, headers=OPR).status_code == 422


def test_the_agents_requests_go_to_steg_only():
    import tempfile
    from energymind_agent.infra.store import Store
    s = Store(tempfile.mkdtemp() + "/s.db")
    rid = s.request_open(HOUSE, "Check the meter", "The agent opened work order WO-1", "agent", "2026-12-10T10:00:00+00:00")
    t = s.request_thread(rid)
    assert t["origin"] == "agent" and t["status"] == "open" and t["messages"][0]["author"] == "agent"
    assert [x["request_id"] for x in s.threads(HOUSE, for_client=True)] == []
    assert [x["request_id"] for x in s.threads(HOUSE)] == [rid]


# ---------------- what solar and a battery give the home, from its own readings ----------------
def test_solar_and_battery_value_is_computed_from_the_homes_readings():
    from energymind_agent.service.customer import home_metrics
    ccfg = load_platform_config()["customer"]
    t = ["2026-12-10T10:00:00+01:00", "2026-12-10T10:15:00+01:00", "2026-12-10T10:30:00+01:00", "2026-12-10T10:45:00+01:00"]
    ser = {"t": t, "main_kw": [1.0, -2.0, -2.0, 1.0], "pv_kw": [0.0, 4.0, 4.0, 0.0], "battery_soc": [0.3, 0.5, 0.7, 0.6],
           "voltage_v": None, "cadence_s": 900, "band": [207, 253]}
    s = home_metrics(ser, ccfg)["solar"]
    # 2 kWh made, 1 kWh exported, 1 kWh used at home; the grid gave 0.5 kWh; home use 1.5 kWh
    assert (s["pv_kwh"], s["export_kwh"], s["self_used_kwh"], s["grid_kwh"], s["home_use_kwh"]) == (2.0, 1.0, 1.0, 0.5, 1.5)
    assert s["self_sufficiency"] == 0.667 and s["saved_tnd"] == round(1.0 * ccfg["tariff_tnd_per_kwh"], 2)
    assert s["battery"] == {"soc_now": 0.6, "soc_min": 0.3, "soc_max": 0.7}
    no_pv = home_metrics({**ser, "pv_kw": None, "battery_soc": None}, ccfg)
    assert no_pv["solar"] is None


def test_a_finished_case_is_read_once_for_the_case_lists(with_case, monkeypatch):
    # 500+ stored cases made every list read them all again (9 s a call); a finished case never changes
    app = with_case.app
    [first] = with_case.get("/v1/platform/incidents", headers=OPR).json()
    app.state.engine._supersede(first["investigation_id"], "a newer version")      # what a newer version does
    rows = with_case.get("/v1/platform/incidents", headers=OPR).json()
    finished = {r["investigation_id"] for r in rows if r["state"] == "superseded"}
    assert finished == {first["investigation_id"]}
    read = []
    real = app.state.engine.resource
    monkeypatch.setattr(app.state.engine, "resource", lambda t: (read.append(t), real(t))[1])
    assert with_case.get("/v1/platform/incidents", headers=OPR).json() == rows
    assert not finished & set(read)


def test_an_action_a_person_approved_is_not_told_to_the_client_as_the_ais_own(with_case, monkeypatch):
    app = with_case.app
    mid = with_case.get("/v1/customer/messages", headers=ME).json()["messages"][0]["id"]
    alone, approved = [a.action_hash for a in app.state.engine.resource(mid).proposal.proposed_actions][:2]
    real = app.state.engine.snapshot
    monkeypatch.setattr(app.state.engine, "snapshot", lambda t: {**(real(t) or {}), "executed": {alone: {}, approved: {}}})
    app.state.audit.append({"type": "action_approved", "incident_id": "x", "action_hash": approved})
    d = with_case.get(f"/v1/customer/messages/{mid}", headers=ME).json()
    assert len(d["ai_did"]) == 1 and len(d["person_did"]) == 1
