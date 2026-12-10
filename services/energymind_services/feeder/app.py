"""HTTP API of the feeder / grid / check stand-in (TEAM_CONTRACTS §3.C, §3.D grid context). Replace by changing a URL.

    EMS_SCOPE_SECRET=... EMS_ADMIN_KEY=... uvicorn energymind_services.feeder.app:app --port 8101
"""
from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

import energymind_contracts as c

from ..common import install_chaos, ScopeVerifier, error, key_guard, scope_from_env
from ..data.feeder_data import FeederData
from ..data.timeline import ReplayTimeline
from ..settings import ROOT, calibration_dir, load_dataset_config
from .calibrate import load_current
from .service import FeederService, ServiceError


class MountIn(BaseModel):
    set_dir: str | None = None          # a scenario set's directory (its measured/ tree only is read); None = clean
    mount_id: str
    data_t0: datetime
    live_t0: datetime
    upstream: bool = True
    context_level: str | None = None     # configs/context_levels.yaml; None = its default


class WindowIn(BaseModel):
    node_id: str
    start: datetime
    end: datetime


def create_app(service: FeederService | None = None, scope: ScopeVerifier | None = None) -> FastAPI:
    # scope tokens travel in query strings (contract): httpx would log them with every request URL at INFO
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if service is None:
        cfg = load_dataset_config()
        service = FeederService(FeederData.load(cfg), load_current(calibration_dir(cfg)),
                                Path(os.environ.get("EMS_STATE_DIR") or ROOT / "data" / "work" / "feeder"))
    scope = scope or scope_from_env()
    app = FastAPI(title="EnergyMind feeder/grid/check service (stand-in)", version=c.CONTRACT_VERSION)
    app.state.service = service

    @app.exception_handler(ServiceError)
    async def _err(request: Request, exc: ServiceError):
        return error(exc.code, str(exc), request)

    def need(token: str | None, asset: str | None):
        if not token or not scope.covers(token, asset):
            raise ServiceError("UNAUTHORIZED_SCOPE", f"scope token does not cover {asset or 'this request'}")

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        return {"ready": True, "stand_in": True, "mount": service.mount_id, "calibration": service.calib["version"],
                "snapshot": service.snapshot_id, "replay_offset_s": service.timeline.offset.total_seconds()}

    @app.get("/v1/grid/assets/{asset_id}")
    def grid(asset_id: str, scope_token: str = Query(...), snapshot: str | None = None):
        need(scope_token, asset_id)
        return service.grid_context(asset_id).model_dump(mode="json")

    @app.get("/v1/nodes/{asset_id}/context")
    def node_context(asset_id: str, scope_token: str = Query(...), snapshot: str | None = None):
        need(scope_token, asset_id)
        try:
            ctx = service.node_context(asset_id)
        except KeyError:
            raise ServiceError("NOT_FOUND", f"unknown asset {asset_id}") from None
        if snapshot and snapshot != ctx.topology_snapshot_id:
            raise ServiceError("NOT_FOUND", f"unknown topology snapshot {snapshot}")
        return ctx.model_dump(mode="json")

    @app.post("/v1/measurements:query")
    def measurements(q: c.MeasurementQuery):
        need(q.scope_token, None)
        return service.measurements(q).model_dump(mode="json")

    @app.post("/v1/laws/evaluate")
    def laws(req: c.LawRequest):
        need(req.scope_token, req.asset_id)
        return service.laws(req).model_dump(mode="json")

    @app.get("/v1/assets/{asset_id}/checks")
    def checks(asset_id: str, scope_token: str = Query(...)):
        need(scope_token, asset_id)
        return service.capabilities(asset_id, scope_token=scope_token).model_dump(mode="json")

    @app.get("/v1/assets/{asset_id}/context")
    def context(asset_id: str, scope_token: str = Query(...), topology_snapshot_id: str | None = None):
        need(scope_token, asset_id)
        return service.asset_context(asset_id, scope_token=scope_token).model_dump(mode="json")

    @app.get("/v1/evidence")
    def evidence(ids: str, scope_token: str = Query(...)):
        need(scope_token, None)
        return [r.model_dump(mode="json") for r in service.evidence([x for x in ids.split(",") if x])]

    @app.post("/v1/checks")
    def run_check(req: c.CheckRequest):
        need(req.scope_token, req.target_asset_id)
        return service.run(req).model_dump(mode="json")

    @app.post("/v1/estimates")
    def estimate(req: c.EstimateRequest):
        need(req.scope_token, req.asset_id)
        return service.estimate(req).model_dump(mode="json")

    @app.post("/v1/scenarios/evaluate")
    def simulate(req: c.SimulationRequest):
        need(req.scope_token, req.target_asset_id)
        from .simulate import SimulationRefused, evaluate
        try:
            return evaluate(service, req).model_dump(mode="json")
        except SimulationRefused as exc:
            raise ServiceError("INCOMPATIBLE_INPUT", str(exc)) from None

    # ---- ingestion-side endpoints (stand-in for the ingestion owner); admin key ----
    @app.post("/v1/windows", dependencies=[Depends(key_guard("EMS_ADMIN_KEY"))])
    def commit_window(w: WindowIn):
        return service.commit_window(w.node_id, w.start, w.end).model_dump(mode="json")

    @app.post("/v1/evidence", dependencies=[Depends(key_guard("EMS_ADMIN_KEY"))])
    def register_evidence(rec: c.EvidenceRecord):
        service.register_evidence(rec)
        return {"ok": True}

    @app.post("/v1/admin/mount", dependencies=[Depends(key_guard("EMS_ADMIN_KEY"))])
    def mount(m: MountIn):
        from ..data.scenario_view import load_measured   # reads the measured/ tree only, never labels/
        data = service.clean if m.set_dir is None else load_measured(service.clean, Path(m.set_dir))
        try:
            service.context_levels.check(m.context_level or service.context_levels.default)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        service.mount(data, mount_id=m.mount_id, timeline=ReplayTimeline(m.data_t0, m.live_t0), upstream=m.upstream,
                      context_level=m.context_level)
        return {"mounted": m.mount_id, "offset_s": service.timeline.offset.total_seconds(),
                "context_level": service.context_level}

    install_chaos(app)
    return app


def __getattr__(name):     # `uvicorn energymind_services.feeder.app:app` builds the app lazily
    if name == "app":
        return create_app()
    raise AttributeError(name)
