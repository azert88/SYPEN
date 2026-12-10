"""Batch 2, A2: every check gives the SAME outcome when it reads the measurement store and the node context named in the
contract (any topology) as when it reads the SimBench files directly. Our stand-in serves the published dataset through
POST /v1/measurements:query on a replay timeline, so the store path runs in live time and the local path in dataset
time: the outcomes must still match."""
from __future__ import annotations

import os
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from energymind_services.common import ScopeVerifier
from energymind_services.data.feeder_data import FeederData
from energymind_services.data.timeline import ReplayTimeline
from energymind_services.feeder.app import create_app
from energymind_services.feeder.calibrate import load_current
from energymind_services.feeder.checks import STATS, Ctx, run_check
from energymind_services.feeder.service import FeederService
from energymind_services.feeder.store_view import ContextTopology, StoreData
from energymind_physics.http_source import HttpSeriesSource
from energymind_services.settings import load_dataset_config
from tests.test_feeder_service import DATA0, LIVE0, SECRET, token


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    svc = FeederService(FeederData.load(load_dataset_config()), load_current(), tmp_path_factory.mktemp("store"),
                        timeline=ReplayTimeline(DATA0, LIVE0))
    return svc, TestClient(create_app(svc, ScopeVerifier(SECRET)))


def _outcome(o):
    return (o.outcome, o.supported, None if o.observed is None else round(float(o.observed), 6), tuple(sorted(o.lineage)))


def test_every_check_gives_the_same_outcome_through_the_store_on_the_node_context(stand_in):
    svc, client = stand_in
    p, tz = svc.calib["params"], svc.clean.cfg["grid"]["timezone"]
    step = timedelta(minutes=svc.clean.cfg["grid"]["step_minutes"])
    base = (int(p["baseline_steps"]) + 3) * step
    history = timedelta(days=int(p["history_days"])) + base
    pv_back = timedelta(days=int(p["pv_typical_days"])) + base
    rng = np.random.default_rng(9)
    evaluated = 0
    for _ in range(int(os.environ.get("EMS_COMPARE_WINDOWS", "12"))):
        node = str(rng.choice(svc.clean.nodes))
        end_live = pd.Timestamp(LIVE0) - step * int(rng.integers(10, 3000))
        start_live = end_live - 3 * step
        start_d = pd.Timestamp(svc.timeline.to_data(start_live.to_pydatetime())).tz_convert(tz)
        end_d = pd.Timestamp(svc.timeline.to_data(end_live.to_pydatetime())).tz_convert(tz)
        ctx = svc.node_context(node)
        store = StoreData(HttpSeriesSource("http://store", scope_token=token([node]), client=client), ctx,
                          start=start_live, end=end_live, history=history, step_minutes=step.total_seconds() / 60,
                          tz=tz, others=base, pv_neighbours=pv_back)
        for check in STATS:
            for ch in ("v", "p"):
                local = run_check(check, Ctx(svc.data, svc.topo, node, start_d, end_d, [ch]), svc.calib)
                remote = run_check(check, Ctx(store, ContextTopology(ctx), node, start_live.tz_convert(tz),
                                              end_live.tz_convert(tz), [ch]), svc.calib)
                assert _outcome(local) == _outcome(remote), (check, ch, node, str(start_live))
                evaluated += int(local.supported)
    assert evaluated > 0
