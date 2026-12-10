"""Batch 2, A2: the check SERVICE in store mode (EMS_MEASUREMENTS_URL set) reads the measurement store and the node
context instead of the SimBench files, and answers exactly as in local mode: same capabilities, same check results."""
from __future__ import annotations

from datetime import timedelta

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
from tests.test_feeder_service import DATA0, LIVE0, SECRET, token

NODE = "house_07"


class _NoFiles:
    """Stands in for the local dataset during the store-mode half: any access means the store was not used."""
    def __getattr__(self, name):
        raise AssertionError(f"store mode read the local dataset ({name})")


def _store_mode(svc, monkeypatch):
    monkeypatch.setenv("EMS_MEASUREMENTS_URL", "http://store")
    monkeypatch.setattr(svc, "data", _NoFiles())
    monkeypatch.setattr(svc, "topo", _NoFiles())


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    data = FeederData.load(load_dataset_config())
    s = FeederService(data, load_current(), tmp_path_factory.mktemp("svc"), timeline=ReplayTimeline(DATA0, LIVE0))
    store = FeederService(data, load_current(), tmp_path_factory.mktemp("store"), timeline=ReplayTimeline(DATA0, LIVE0))
    s.store_client = TestClient(create_app(store, ScopeVerifier(SECRET)))   # a separate store, reached over HTTP
    return s


def _req(check, key, end_steps=40):
    end = pd.Timestamp(LIVE0) - timedelta(minutes=15 * end_steps)
    return c.CheckRequest(check_id=check, window_id=f"W-{key}", target_asset_id=NODE, scope_token=token([NODE]),
                          idempotency_key=key, parameters={"start": (end - timedelta(minutes=45)).isoformat(),
                                                           "end": end.isoformat(), "channel": "v"})


def test_store_mode_answers_exactly_as_local_mode(svc, monkeypatch):
    checks = [x.check_id for x in svc.capabilities(NODE).checks]
    local = {cid: svc.run(_req(cid, f"local-{cid}")) for cid in checks}
    local_caps = [(x.check_id, x.runnable) for x in svc.capabilities(NODE).checks]
    _store_mode(svc, monkeypatch)
    assert svc.store_mode
    caps = svc.capabilities(NODE, scope_token=token([NODE]))
    assert [(x.check_id, x.runnable) for x in caps.checks] == local_caps
    for cid in checks:
        r = svc.run(_req(cid, f"store-{cid}"))
        a, b = local[cid], r
        assert (a.outcome, a.check.supported, a.check.observed) == (b.outcome, b.check.supported, b.check.observed), cid


@pytest.mark.parametrize("channel", ["v", "p"])
def test_store_mode_estimates_exactly_as_local_mode(svc, monkeypatch, channel):
    end = pd.Timestamp(LIVE0) - timedelta(minutes=15 * 40)
    def est(key):
        return svc.estimate(c.EstimateRequest(asset_id=NODE, channel=channel, start=(end - timedelta(minutes=45)).to_pydatetime(),
                                              end=end.to_pydatetime(), scope_token=token([NODE]), idempotency_key=key))
    a = est(f"local-est-{channel}")
    _store_mode(svc, monkeypatch)
    b = est(f"store-est-{channel}")
    assert (a.method, a.values, a.uncertainty, a.timestamps) == (b.method, b.values, b.uncertainty, b.timestamps)


def test_store_mode_asset_context_forwards_the_callers_token(svc, monkeypatch):
    """Found by the HTTP-path benchmark: the asset-context route asked for capabilities without the caller's token, so
    the node-context call was refused and the service answered 500 with an error code outside the contract."""
    monkeypatch.setenv("EMS_MEASUREMENTS_URL", "http://store")
    monkeypatch.setenv("EMS_NODE_CONTEXT_URL", "http://store")
    ctx = svc.asset_context(NODE, scope_token=token([NODE]))
    assert ctx.supported_checks
    from energymind_services.feeder.service import ServiceError
    with pytest.raises(ServiceError) as err:
        svc.asset_context(NODE, scope_token="scope.forged.token")
    assert err.value.code == "UNAUTHORIZED_SCOPE"


def test_scope_tokens_never_reach_the_logs():
    """Found by the HTTP-path benchmark: httpx logged every request URL at INFO, and scope tokens travel in the query
    string (contract). The services keep httpx at WARNING."""
    import logging
    root, httpx_log = logging.getLogger(), logging.getLogger("httpx")
    saved = root.level, httpx_log.level
    root.setLevel(logging.INFO)            # as in production
    httpx_log.setLevel(logging.NOTSET)
    try:
        create_app(FeederService.__new__(FeederService), ScopeVerifier(SECRET))
        assert httpx_log.getEffectiveLevel() >= logging.WARNING
    finally:
        root.setLevel(saved[0]); httpx_log.setLevel(saved[1])
