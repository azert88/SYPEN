"""Scenario service for the test bench and the benchmark (dev / demo only).

POST /v1/bench/scenarios takes a SITUATION (house, time, fault type, severity, duration, topology), never an outcome:
- the incident is applied to the published dataset by the physically consistent generator;
- its measured view is mounted on the feeder service, the dataset instant mapped onto today's clock;
- the reference detector scores the incident window and every house it touched, giving real verdicts.
The labels stay here; GET .../truth returns them only when asked (after the run, by the test bench).

    EMS_BENCH_KEY=... EMS_ADMIN_KEY=... EMS_FEEDER_URL=http://127.0.0.1:8101 uvicorn energymind_services.bench.app:app --port 8105
"""
from __future__ import annotations

import os
import threading
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

import energymind_contracts as c

from ..benchmark.scenarios import SUBTYPES, Applied, Generator, Incident, write_set
from ..common import KV, key_guard
from ..data.feeder_data import FeederData
from ..data.scenario_view import load_measured
from ..data.timeline import ReplayTimeline
from ..settings import ROOT, load_dataset_config, load_yaml

DEMO_TIME = "2018-07-14T18:15:00+01:00"


class Fault(BaseModel):
    type: str = Field(description="one of the 16 report subtypes, service_connection_fault, or none")
    severity: float = 1.0
    duration_min: int = 45
    channel: str | None = None


class Topology(BaseModel):
    neighbours_offline: list[str] = []
    upstream_meter: bool = True


class ScenarioIn(BaseModel):
    house: str = "house_07"
    at: datetime = Field(default_factory=lambda: datetime.fromisoformat(DEMO_TIME))
    fault: Fault
    topology: Topology = Topology()
    seed: int = 7


class BenchService:
    def __init__(self, feeder_url: str | None, admin_key: str | None, state_dir: Path):
        self.cfg = load_dataset_config()
        self.data = FeederData.load(self.cfg)
        self.gen = Generator(self.data, load_yaml("scenarios.yaml"))
        self.feeder_url, self.admin_key = feeder_url, admin_key
        self.state_dir = Path(state_dir)
        self.kv = KV(self.state_dir / "bench.db")
        self._lock = threading.Lock()          # one mounted scenario at a time on the feeder stand-in
        self._detector = None

    @property
    def detector(self):
        if self._detector is None:
            from ..detector.infer import Detector
            self._detector = Detector()
        return self._detector

    def create(self, s: ScenarioIn) -> dict:
        if s.fault.type != "none" and s.fault.type not in SUBTYPES:
            raise HTTPException(422, f"unknown fault type {s.fault.type!r}; allowed: none, {', '.join(SUBTYPES)}")
        if s.house not in self.data.nodes:
            raise HTTPException(422, f"unknown house {s.house!r}; allowed: {', '.join(self.data.nodes)}")
        if s.fault.severity not in (0.3, 0.6, 1.0):
            raise HTTPException(422, "severity must be 0.3, 0.6 or 1.0 (report 4.3)")
        step = timedelta(minutes=self.cfg["grid"]["step_minutes"])
        start = pd.Timestamp(s.at).tz_convert(self.cfg["grid"]["timezone"]).floor(f"{int(step.total_seconds() // 60)}min")
        steps = max(3, int(round(s.fault.duration_min / (step.total_seconds() / 60))))
        end = start + steps * step
        run_id = "S-" + uuid.uuid4().hex[:10]
        incidents = []
        frames, upstream = {}, {}
        if s.fault.type != "none":
            inc = Incident(incident_id=run_id, subtype=s.fault.type, node=s.house, start=start.isoformat(),
                           end=end.isoformat(), severity=s.fault.severity, seed=s.seed,
                           params={"channel": s.fault.channel} if s.fault.channel else {})
            applied = self.gen.apply(inc)
            frames, upstream = applied.frames, applied.upstream
            incidents.append(inc)
        for n in s.topology.neighbours_offline:            # meters that stopped reporting (e.g. rotating shedding)
            f = frames.get(n, self.data.frame(n)).copy()
            rows = (f.index >= start - 12 * step) & (f.index < end)
            f.loc[rows, :] = float("nan")
            frames[n] = f
        set_dir = self.state_dir / "sets" / run_id
        write_set(set_dir, Applied(frames, upstream or {ch: self.data.upstream(ch) for ch in ("v", "p", "q") if ch in self.data.boundary_channels}),
                  incidents, {"run_id": run_id, "spec": s.model_dump(mode="json")})
        # the incident's END is "now - one step": the detector has just seen it
        live_end = datetime.now(timezone.utc).replace(microsecond=0)
        # exactly now: rounding down to the 15-min grid would age the evidence by up to 15 minutes
        timeline = ReplayTimeline(data_t0=end.to_pydatetime(), live_t0=live_end)
        with self._lock:
            if self.feeder_url:
                httpx.post(f"{self.feeder_url}/v1/admin/mount", headers={"X-API-Key": self.admin_key or ""}, timeout=60,
                           json={"set_dir": str(set_dir), "mount_id": run_id, "data_t0": timeline.data_t0.isoformat(),
                                 "live_t0": timeline.live_t0.isoformat(), "upstream": s.topology.upstream_meter}
                           ).raise_for_status()
            view = load_measured(self.data, set_dir)
            verdicts = []
            nodes = [s.house] + [n for n in (incidents[0].affected_nodes if incidents else []) if n != s.house]
            for node in nodes[:13]:
                v = self.detector.verdict(view, node, end - step, timeline=timeline)
                verdicts.append(v.model_dump(mode="json"))
        truth = [asdict(i) for i in incidents]
        self.kv.put("runs", run_id, {"spec": s.model_dump(mode="json"), "truth": truth, "revealed": False,
                                     "set_dir": str(set_dir), "data_window": [start.isoformat(), end.isoformat()],
                                     "timeline": [timeline.data_t0.isoformat(), timeline.live_t0.isoformat()]})
        return {"run_id": run_id, "verdicts": verdicts, "feeder_id": f"{self.cfg['grid']['feeder_id']}.{run_id}",
                "source_tz": "UTC", "mount": run_id,
                "replay": {"data_t0": timeline.data_t0.isoformat(), "live_t0": timeline.live_t0.isoformat()}}

    def mount_clean(self) -> dict:
        """The clean published view, the replay anchor mapped onto now (for raw verdict inputs)."""
        step = timedelta(minutes=self.cfg["grid"]["step_minutes"])
        live = datetime.now(timezone.utc).replace(microsecond=0)
        anchor = pd.Timestamp(self.cfg["replay"]["anchor"]).to_pydatetime()
        with self._lock:
            if self.feeder_url:
                httpx.post(f"{self.feeder_url}/v1/admin/mount", headers={"X-API-Key": self.admin_key or ""}, timeout=60,
                           json={"set_dir": None, "mount_id": "clean", "data_t0": anchor.isoformat(),
                                 "live_t0": live.isoformat()}).raise_for_status()
        return {"mount": "clean", "data_t0": anchor.isoformat(), "live_t0": live.isoformat()}

    def truth(self, run_id: str) -> dict:
        run = self.kv.get("runs", run_id)
        if run is None:
            raise HTTPException(404, f"unknown run {run_id}")
        run["revealed"] = True
        self.kv.put("runs", run_id, run)
        return {"run_id": run_id, "spec": run["spec"], "incidents": run["truth"]}


def create_app(service: BenchService | None = None) -> FastAPI:
    service = service or BenchService(os.environ.get("EMS_FEEDER_URL"), os.environ.get("EMS_ADMIN_KEY"),
                                      Path(os.environ.get("EMS_STATE_DIR") or ROOT / "data" / "work" / "bench"))
    app = FastAPI(title="EnergyMind scenario service (test bench)", version=c.CONTRACT_VERSION)
    app.state.service = service
    guard = [Depends(key_guard("EMS_BENCH_KEY"))]

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/v1/bench/catalogue", dependencies=guard)
    def catalogue():
        return {"houses": service.data.nodes, "faults": ["none", *SUBTYPES], "severities": [0.3, 0.6, 1.0],
                "pv_houses": [n for n in service.data.nodes if bool(service.data.house(n)["has_pv"])]}

    @app.post("/v1/bench/scenarios", dependencies=guard)
    def create(s: ScenarioIn):
        return service.create(s)

    @app.post("/v1/bench/clean", dependencies=guard)
    def clean():
        return service.mount_clean()

    @app.get("/v1/bench/scenarios/{run_id}/truth", dependencies=guard)
    def truth(run_id: str):
        return service.truth(run_id)

    return app


def __getattr__(name):
    if name == "app":
        return create_app()
    raise AttributeError(name)
