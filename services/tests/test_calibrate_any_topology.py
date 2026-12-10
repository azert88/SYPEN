"""Batch 2, A3: law tolerances are learned on ANY topology from the two contract endpoints (node context + measurement
store), so a grid we have never seen gets its physics from one command and its own clean history.

1. The generic learner reproduces the SimBench calibration exactly (same windows, same tolerances).
2. A synthetic two-transformer grid with a junction meter, served over HTTP by a store that is not ours, is calibrated
   through its URLs; then its laws hold on new clean data and catch a meter that lies.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI, HTTPException, Query
from fastapi.testclient import TestClient

import energymind_contracts as c
from energymind_physics import load_law_params
from energymind_physics.engine import evaluate
from energymind_physics.http_source import HttpSeriesSource
from energymind_services.data.feeder_data import FeederData
from energymind_services.lawdata.adapters import DatasetSeriesSource, SimbenchContextSource
from energymind_services.lawdata.calibrate import calibrate_from_services, learn_tolerances, learn_tolerances_from
from energymind_services.settings import load_dataset_config
from tests.test_any_topology import R, VPQ, X, _ctx

LAWS = {**load_law_params(), "windows_per_node": 40}
NETWORK = ("L4_zone_balance_p", "L5_zone_balance_q", "L6_branch_kvl", "L7_voltage_sensitivity")


def test_the_generic_learner_reproduces_the_simbench_calibration():
    cfg = load_dataset_config()
    data = FeederData.load(cfg)
    ctxs = SimbenchContextSource(data, cfg)
    nodes = data.nodes[:2]
    legacy = learn_tolerances(data, ctxs, LAWS, nodes=nodes)
    idx = data.frame(nodes[0]).index
    n_train = int(len(idx) * LAWS["train_fraction"])
    generic = learn_tolerances_from({n: ctxs.context(n) for n in nodes}, DatasetSeriesSource(data, cfg),
                                    idx[0], idx[n_train - 1] + (idx[1] - idx[0]), idx[1] - idx[0], LAWS)
    assert generic["laws"] == legacy["laws"] and generic["snapshot_hash"] == legacy["snapshot_hash"]


# ---------------------------------------------------------------- a grid we have never seen, behind its own URLs
T0 = datetime(2026, 9, 1, tzinfo=timezone.utc)
STEP = timedelta(minutes=15)
DAYS = 21


def _synthetic_series(lie_from: datetime | None = None) -> dict[tuple[str, str], pd.Series]:
    """Three weeks at 15 minutes from the physics the laws check: Kirchhoff at J, LinDistFlow drops J -> houses,
    small meter noise. From `lie_from`, A's meter reports half its power."""
    rng = np.random.default_rng(11)
    idx = pd.date_range(T0, periods=DAYS * 96, freq="15min")
    day = np.sin(np.pi * ((idx.hour + idx.minute / 60) / 24)) ** 2
    pa = 800 + 2500 * day + 400 * rng.random(len(idx))
    pb = 600 + 1800 * day + 300 * rng.random(len(idx))
    qa, qb = 0.2 * pa, 0.25 * pb
    vj = 230 + 1.5 * np.sin(2 * np.pi * idx.dayofyear / 7) - 0.0004 * (pa + pb) + rng.normal(0, 0.05, len(idx))
    va = vj - (R["LA"] * pa + X["LA"] * qa) / (3 * vj)
    vb = vj - (R["LB"] * pb + X["LB"] * qb) / (3 * vj)
    noise = lambda x, rel: x * (1 + rng.normal(0, rel, len(x)))           # noqa: E731
    reported_pa = pa.copy()
    if lie_from is not None:
        reported_pa = np.where(idx >= pd.Timestamp(lie_from), pa * 0.5, pa)
    s = {("meter:A", "v"): noise(va, 1e-4), ("meter:A", "p"): noise(reported_pa, 1e-3), ("meter:A", "q"): noise(qa, 1e-3),
         ("meter:B", "v"): noise(vb, 1e-4), ("meter:B", "p"): noise(pb, 1e-3), ("meter:B", "q"): noise(qb, 1e-3),
         ("meter:J", "v"): noise(vj, 1e-4), ("meter:J", "p"): noise(pa + pb, 1e-3), ("meter:J", "q"): noise(qa + qb, 1e-3)}
    return {k: pd.Series(v, index=idx) for k, v in s.items()}


def _store_app(series: dict) -> FastAPI:
    """Someone else's services: node context + measurement store, contract endpoints only."""
    app, ctx = FastAPI(), _ctx()
    units = {"v": "V", "p": "W", "q": "var"}

    @app.get("/v1/nodes/{asset_id}/context")
    def context(asset_id: str, scope_token: str = Query(...)):
        if asset_id != "A":
            raise HTTPException(404)
        return ctx.model_dump(mode="json")

    @app.post("/v1/measurements:query")
    def measurements(q: c.MeasurementQuery):
        out, missing = [], []
        for m in q.meter_ids:
            for ch in (q.channels or ["v", "p", "q"]):
                s = series.get((m, ch))
                if s is None:
                    missing.append(f"{m}/{ch}")
                    continue
                part = s[(s.index >= pd.Timestamp(q.start)) & (s.index < pd.Timestamp(q.end))]
                out.append(c.MeasurementSeries(meter_id=m, channel=ch, phase="total", unit=units[ch], kind="mean",
                                               cadence_s=900, timestamps=[t.to_pydatetime() for t in part.index],
                                               values=[float(v) for v in part], quality=["measured"] * len(part)))
        return c.MeasurementBatch(series=out, unavailable=missing).model_dump(mode="json")
    return app


def test_a_grid_we_have_never_seen_is_calibrated_through_its_urls_and_its_laws_work():
    lie_at = T0 + timedelta(days=DAYS - 1, hours=12)
    client = TestClient(_store_app(_synthetic_series(lie_from=lie_at)))
    tol = calibrate_from_services(context_url="http://graph", measurements_url="http://store", assets=["A"],
                                  start=T0, end=T0 + timedelta(days=14), scope_token="t", params=LAWS, client=client)
    ctx = _ctx()
    assert tol["snapshot_hash"] == ctx.snapshot_hash
    assert all(law in tol["laws"] for law in NETWORK), sorted(tol["laws"])
    src = HttpSeriesSource("http://store", scope_token="t", client=client)

    def run(start):
        req = c.LawRequest(asset_id="A", window_id="W", start=start, end=start + 3 * STEP, context=ctx,
                           scope_token="t", idempotency_key="k")
        return {r.law_id: r.status for r in evaluate(req, src, tol, LAWS).results}

    clean = run(T0 + timedelta(days=17, hours=10))          # after the training span, before the lie
    assert all(clean[law] == "verified" for law in NETWORK), clean
    lying = run(lie_at + timedelta(hours=2))
    assert lying["L4_zone_balance_p"] == "violated"
