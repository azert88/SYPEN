"""The feeder / grid / check service answers the contract on the real dataset (FINISH_PLAN Task 6)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import energymind_contracts as c
from energymind_services.common import ScopeVerifier
from energymind_services.data.feeder_data import FeederData
from energymind_services.data.timeline import ReplayTimeline
from energymind_services.feeder.app import create_app
from energymind_services.feeder.calibrate import load_current
from energymind_services.feeder.service import FeederService
from energymind_services.settings import load_dataset_config

SECRET = b"svc-test-secret"
LIVE0 = pd.Timestamp.now(tz="UTC").floor("15min").to_pydatetime()   # the replay maps 15-min steps onto 15-min steps
DATA0 = pd.Timestamp("2018-07-14T18:15:00+01:00").to_pydatetime()


def token(nodes, ttl=600):
    body = {"i": "I1", "v": 1, "n": sorted(nodes), "f": None, "x": time.time() + ttl}
    payload = base64.urlsafe_b64encode(json.dumps(body, sort_keys=True).encode()).decode().rstrip("=")
    return f"scope.{payload}.{hmac.new(SECRET, payload.encode(), hashlib.sha256).hexdigest()}"


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    svc = FeederService(FeederData.load(load_dataset_config()), load_current(), tmp_path_factory.mktemp("feeder"),
                        timeline=ReplayTimeline(DATA0, LIVE0))
    return svc


@pytest.fixture(scope="module")
def client(service, monkeypatch_module):
    monkeypatch_module.setenv("EMS_ADMIN_KEY", "admin-k")
    return TestClient(create_app(service, ScopeVerifier(SECRET)))


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def check_req(check, node="house_07", key="k1", minutes=45):
    end = LIVE0 - timedelta(minutes=5)
    return {"check_id": check, "window_id": "W-test", "target_asset_id": node, "scope_token": token([node]),
            "idempotency_key": key, "parameters": {"start": (end - timedelta(minutes=minutes)).isoformat(),
                                                   "end": end.isoformat(), "channel": "v"}}


def test_grid_context_is_authoritative_and_valid(client):
    r = client.get("/v1/grid/assets/house_07", params={"scope_token": token(["house_07"])})
    g = c.GridContext.model_validate(r.json())
    assert g.feeder_id and g.section_id and g.meter_ids == ["meter:house_07"]
    assert len(g.neighbours) == 12 and all(not n.inferred for n in g.neighbours)
    assert g.neighbours == sorted(g.neighbours, key=lambda n: n.electrical_distance_ohm)


def test_supported_checks_come_from_the_topology(client, service):
    caps = c.CheckCapabilities.model_validate(
        client.get("/v1/assets/house_07/checks", params={"scope_token": token(["house_07"])}).json())
    assert {x.check_id for x in caps.checks if x.runnable} >= {"neighbour_voltage_consistency", "frozen_run"}
    service.upstream_enabled = False
    try:
        ctx = c.AssetContext.model_validate(
            client.get("/v1/assets/house_07/context", params={"scope_token": token(["house_07"])}).json())
        assert "upstream_voltage_consistency" not in ctx.supported_checks and ctx.upstream_meter_id is None
    finally:
        service.upstream_enabled = True


def test_asset_outside_scope_token_is_403(client):
    r = client.post("/v1/checks", json={**check_req("frozen_run"), "scope_token": token(["house_01"])})
    assert r.status_code == 403
    assert c.ErrorBody.model_validate(r.json()).error.code == "UNAUTHORIZED_SCOPE"


def test_forged_token_is_403(client):
    t = token(["house_07"])
    r = client.post("/v1/checks", json={**check_req("frozen_run"), "scope_token": t[:-2] + "00"})
    assert r.status_code == 403


def test_same_idempotency_key_same_evidence(client):
    a = client.post("/v1/checks", json=check_req("neighbour_voltage_consistency", key="idem-1")).json()
    b = client.post("/v1/checks", json=check_req("neighbour_voltage_consistency", key="idem-1")).json()
    assert a == b
    res = c.CheckResult.model_validate(a)
    assert res.outcome in {"neighbours_normal", "neighbours_moved", "unsupported"}
    ev = client.get("/v1/evidence", params={"ids": res.evidence_id, "scope_token": token(["house_07"])}).json()
    rec = c.EvidenceRecord.model_validate(ev[0])
    assert rec.content_hash.startswith("sha256:") and rec.source_lineage == res.source_lineage


def test_clean_window_gives_no_alarm_on_local_checks(client):
    for check in ("frozen_run", "replay_match"):
        res = c.CheckResult.model_validate(client.post("/v1/checks", json=check_req(check, key=f"clean-{check}")).json())
        assert res.outcome in {"not_frozen", "no_replay"}, (check, res.outcome)


def test_late_data_creates_a_new_evidence_version(client, service):
    start, end = LIVE0 - timedelta(minutes=60), LIVE0 - timedelta(minutes=15)
    m1 = client.post("/v1/windows", json={"node_id": "house_07", "start": start.isoformat(), "end": end.isoformat()},
                     headers={"X-API-Key": "admin-k"}).json()
    clean = service.data
    t = service.timeline.to_data(start)
    service.data = clean.with_edit("house_07", "v_l1", pd.Timestamp(t).tz_convert("Africa/Tunis"), 1.02)
    try:
        m2 = client.post("/v1/windows", json={"node_id": "house_07", "start": start.isoformat(), "end": end.isoformat()},
                         headers={"X-API-Key": "admin-k"}).json()
    finally:
        service.data = clean
    assert m1["window_id"] == m2["window_id"] and m1["content_hash"] != m2["content_hash"]
    versions = service.windows.versions(m1["window_id"])
    assert {v.content_hash for v in versions} == {m1["content_hash"], m2["content_hash"]}   # the old one is kept
    assert len(service.windows.read(m1["window_id"], m1["content_hash"])) == 3


def test_windows_need_the_admin_key(client):
    r = client.post("/v1/windows", json={"node_id": "house_07", "start": LIVE0.isoformat(),
                                         "end": (LIVE0 + timedelta(minutes=15)).isoformat()})
    assert r.status_code == 401


def test_estimate_is_on_a_separate_channel(client):
    end = LIVE0 - timedelta(minutes=5)
    body = {"asset_id": "house_07", "channel": "v_l1", "start": (end - timedelta(minutes=45)).isoformat(),
            "end": end.isoformat(), "scope_token": token(["house_07"]), "idempotency_key": "est-1"}
    est = c.EstimateResult.model_validate(client.post("/v1/estimates", json=body).json())
    assert est.channel == "estimate:v_l1" and est.method == "neighbour_median" and len(est.values) == 3
    assert all(200 < v < 260 for v in est.values)


# ---------------------------------------------------------------- the planned-maintenance calendar (an operational record)
def _with_calendar(service, monkeypatch, start, end):
    import copy
    data = copy.copy(service.data)
    data.__dict__["calendar"] = pd.DataFrame([{"ref": "MW-1", "house_id": "house_07", "start": pd.Timestamp(start),
                                               "end": pd.Timestamp(end), "kind": "gateway_work"}])
    monkeypatch.setattr(service, "data", data)


def _maintenance(client, key):
    return c.CheckResult.model_validate(client.post("/v1/checks", json=check_req("maintenance_window", key=key)).json())


def test_a_window_inside_planned_work_reads_planned_maintenance(client, service, monkeypatch):
    _with_calendar(service, monkeypatch, DATA0 - timedelta(hours=2), DATA0 + timedelta(hours=1))
    res = _maintenance(client, "mw-inside")
    assert res.outcome == "planned_maintenance" and res.check.supported
    assert "calendar:house_07" in res.source_lineage and "meter:house_07" not in res.source_lineage


def test_a_window_outside_planned_work_reads_no_planned_maintenance(client, service, monkeypatch):
    _with_calendar(service, monkeypatch, DATA0 + timedelta(days=1), DATA0 + timedelta(days=1, hours=2))
    res = _maintenance(client, "mw-outside")
    assert res.outcome == "no_planned_maintenance" and res.check.supported


def test_without_a_calendar_the_check_is_unsupported_and_says_why(client, service):
    assert service.data.calendar is None
    caps = service.capabilities("house_07")
    assert not next(x for x in caps.checks if x.check_id == "maintenance_window").runnable
    res = _maintenance(client, "mw-none")
    assert res.outcome == "unsupported" and not res.check.supported
    assert res.check.note == "no maintenance calendar for this site"
