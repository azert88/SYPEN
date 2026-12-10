"""Batch 2, A1: the law engine reads its measurements from the store named in the contract (POST /v1/measurements:query),
so it runs on the backbone teammate's store unchanged. Through our stand-in the outcomes must be IDENTICAL to reading
the local dataset directly: same statuses, same observed values, same meters."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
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
from energymind_physics.engine import evaluate
from energymind_physics.http_source import HttpSeriesSource, MeasurementStoreError
from energymind_services.settings import load_dataset_config
from tests.test_feeder_service import DATA0, LIVE0, SECRET, token


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    svc = FeederService(FeederData.load(load_dataset_config()), load_current(), tmp_path_factory.mktemp("store"),
                        timeline=ReplayTimeline(DATA0, LIVE0))
    return svc, TestClient(create_app(svc, ScopeVerifier(SECRET)))


def _req(svc, node, start, minutes=45):
    return c.LawRequest(asset_id=node, window_id="W-http", start=start, end=start + timedelta(minutes=minutes),
                        context=svc.node_context(node), scope_token=token([node]), idempotency_key="k")


def test_laws_read_through_the_store_give_exactly_the_local_outcomes(stand_in):
    svc, client = stand_in
    rng = np.random.default_rng(4)
    nodes = svc.clean.nodes
    compared = 0
    for _ in range(int(__import__("os").environ.get("EMS_COMPARE_WINDOWS", "30"))):
        node = str(rng.choice(nodes))
        start = (pd.Timestamp(LIVE0) - timedelta(minutes=15 * int(rng.integers(20, 2000)))).to_pydatetime()
        req = _req(svc, node, start)
        local = evaluate(req, svc._series_source(), svc.law_tolerances, svc.law_params)
        http = evaluate(req, HttpSeriesSource("http://store", scope_token=req.scope_token, client=client),
                        svc.law_tolerances, svc.law_params)
        a = {r.law_id: (r.status, r.check.observed, tuple(r.meters)) for r in local.results}
        b = {r.law_id: (r.status, r.check.observed, tuple(r.meters)) for r in http.results}
        assert a == b, (node, start)
        compared += sum(1 for s, _, _ in a.values() if s != "not_applicable")
    assert compared > 0                                   # the comparison covered evaluated laws, not only n/a


def test_a_store_that_refuses_the_token_is_a_visible_error_not_an_empty_series(stand_in):
    svc, client = stand_in
    src = HttpSeriesSource("http://store", scope_token="scope.forged.token", client=client)
    with pytest.raises(MeasurementStoreError, match="403|401"):
        src.series(["meter:house_07"], pd.Timestamp(LIVE0) - timedelta(hours=1), pd.Timestamp(LIVE0))


def test_the_service_uses_the_store_when_its_url_is_configured(stand_in, monkeypatch):
    svc, _ = stand_in
    monkeypatch.setenv("EMS_MEASUREMENTS_URL", "http://store.example")
    src = svc._law_series_source(scope_token="t")
    assert isinstance(src, HttpSeriesSource) and src.base_url == "http://store.example"
    monkeypatch.delenv("EMS_MEASUREMENTS_URL")
    assert not isinstance(svc._law_series_source(scope_token="t"), HttpSeriesSource)


def test_a_long_history_is_paged_under_the_stores_point_cap(stand_in):
    """The store drops series past max_points and lists them as unavailable (contract); the client must page."""
    svc, client = stand_in
    end = pd.Timestamp(LIVE0)
    start = end - timedelta(days=40)                       # 14 meters x ~19 channels x 3840 steps >> 20 000 points
    meters = [m.meter_id for m in svc.node_context("house_07").meters]
    S = HttpSeriesSource("http://store", scope_token=token(["house_07"]), client=client).series(meters, start, end)
    assert not [u for u in S.unavailable if "max_points" in u]
    for m in meters:
        s = S.total(m, "p")
        assert s is not None and len(s) >= 40 * 96 - 1, m   # the whole span, every meter
