"""Replay service: the ML team's detector (unchanged) scores a range of their data through our runtime and its verdicts
go to the agent event by event, exactly as their producer will. The platform's Live view starts, watches and stops it.

    EMS_ADMIN_KEY=... EMS_FEEDER_URL=... EMS_AGENT_URL=... EMS_DETECTOR_KEY=... \
        uvicorn energymind_services.replay.app:app --port 8106

One run at a time. A replay is labelled as such everywhere: there is no live meter feed in this project.
"""
from __future__ import annotations

import json
import logging
import random
import threading
from pathlib import Path
from datetime import datetime, timezone
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException
import pandas as pd
from pydantic import BaseModel, Field

from ..common import key_guard
from .tryit import Refused, TryIt

log = logging.getLogger(__name__)
RECENT = 20                      # last event reports kept for the status page (display bound, not a decision value)


class StartIn(BaseModel):
    start: str | None = Field(default=None, alias="from")     # None: the dataset's declared live range
    end: str | None = Field(default=None, alias="to")
    nodes: list[str] | None = None
    limit: int | None = Field(default=None, ge=1)
    scenario: str | None = None       # a testbed scenario id: start a few steps before its window (instead of from / to)


def default_driver():
    """The real StreamDriver over HTTP ports (needs EMS_FEEDER_URL, EMS_ADMIN_KEY, EMS_AGENT_URL, EMS_DETECTOR_KEY)."""
    from datetime import timedelta

    from ..detector.runtime.__main__ import http_ports
    from ..detector.runtime.open import open_runtime, runtime_config
    from ..detector.runtime.stream import StreamDriver
    from ..settings import load_dataset_config
    rt, dcfg = runtime_config(), load_dataset_config()
    tz, step = dcfg["grid"]["timezone"], timedelta(minutes=int(dcfg["grid"]["step_minutes"]))
    plugin, source = open_runtime(rt, dcfg)
    return StreamDriver(plugin, source, http_ports(), rt["stream"], tz, step=step)


def declared_live_range() -> dict | None:
    """The range the platform streams live by default (dataset config `replay.live_range`, e.g. a v3 test block)."""
    from ..settings import load_dataset_config
    return (load_dataset_config().get("replay") or {}).get("live_range")


def declared_blocks() -> list[dict] | None:
    """The contiguous runs of the live range (dataset config `replay.blocks`): a stream never crosses the gap between two."""
    from ..settings import load_dataset_config
    return (load_dataset_config().get("replay") or {}).get("blocks")


def _database_dsn() -> str | None:
    """em_app's DSN when the served dataset is the PostgreSQL testbed, else None (no scenarios, no houses table: an upload has none)."""
    from ..data.testbed_db import role_dsn, serves_testbed
    from ..settings import load_dataset_config
    cfg = load_dataset_config()
    return role_dsn((cfg["measured"].get("postgres") or {}).get("dsn_role", "em_app")) if serves_testbed(cfg) else None


def default_catalogue() -> list[dict]:
    """The PUBLIC scenario catalogue of the testbed (manifest, readable by em_app). Empty on any other dataset."""
    dsn = _database_dsn()
    if dsn is None:
        return []
    from ..data import testbed_db
    return testbed_db.catalogue(dsn)


def default_houses() -> list[dict]:
    dsn = _database_dsn()
    if dsn is None:
        return []
    from ..data import testbed_db
    return testbed_db.houses(dsn)


class InjectIn(BaseModel):
    house: str
    fault: str


def clock_settings() -> dict:
    from ..settings import load_yaml
    try:
        return load_yaml("detector_runtime.yaml").get("clock") or {}
    except FileNotFoundError:
        return {}


def try_it_settings() -> dict:
    from ..settings import load_yaml
    try:
        return load_yaml("detector_runtime.yaml").get("try_it") or {}
    except FileNotFoundError:
        return {}


class Runner:
    def __init__(self, driver_factory: Callable, live_range: dict | None = None, tryit: TryIt | None = None,
                 rng: random.Random | None = None, state_dir: Path | None = None, blocks: list[dict] | None = None,
                 catalogue: Callable[[], list[dict]] | None = None, houses: Callable[[], list[dict]] | None = None):
        self.factory, self.lock, self.live_range = driver_factory, threading.Lock(), live_range
        self.blocks = list(blocks or [])
        self.catalogue, self.houses_table = catalogue or (lambda: []), houses or (lambda: [])
        self.rng = rng or random.Random()
        # each posted case's houses and data window (and injection), by incident: what the simulated inspector needs
        # to find the truth (design 5.5). Windows only, never a label (R10).
        self.cases_file = Path(state_dir) / "cases.json" if state_dir else None
        self.cases: dict[str, dict] = json.loads(self.cases_file.read_text(encoding="utf-8"))             if self.cases_file and self.cases_file.exists() else {}
        clock = clock_settings()
        self.min_remaining = pd.Timedelta(hours=float(clock.get("min_remaining_hours", 48)))
        self.restart_at_end = bool(clock.get("restart_at_end", True))
        self.restart_pause_s = float(clock.get("restart_pause_s", 2))
        self.tryit = tryit or TryIt({}, None)
        self.data_end: str | None = None
        self.houses: list[str] | None = None
        self.strip_steps = int(clock_settings().get("strip_steps", 24))
        self.state: dict = {"state": "idle", "events_total": None, "events_done": 0, "recent": [], "error": None,
                            "started_at": None, "finished_at": None, "range": None}
        self._stop = threading.Event()

    def status(self) -> dict:
        with self.lock:
            return {**self.state, "recent": list(self.state["recent"]), "live_range": self.live_range,
                    "queue": list(self.state.get("queue") or []), "current": self.state.get("current"),
                    "position": self.state.get("position"), "pace": self.state.get("pace"),
                    "step_s": self.state.get("step_s"), "summary": self.state.get("summary"),
                    "strip": list(self.state.get("strip") or []), "runs": self.state.get("runs", 0)}

    def inject(self, body: InjectIn) -> dict:
        st = self.status()
        try:
            return self.tryit.request(body.house, body.fault, running=st["state"] == "running",
                                      position=st.get("position"), data_end=self.data_end, houses=self.houses)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        except Refused as exc:
            raise HTTPException(409, str(exc)) from None

    def scenario_range(self, scenario_id: str) -> tuple[str, str]:
        """(from, to) of a stream that starts a few steps before the scenario's window and runs to the end of the block
        that holds it. The catalogue's `stream_start` is the only thing read: never the window, never the truth."""
        cat = self.catalogue()
        if not cat:
            raise HTTPException(422, "this dataset declares no scenarios")
        sc = next((c for c in cat if c.get("id") == scenario_id), None)
        if sc is None:
            raise HTTPException(404, f"no scenario {scenario_id}: ask GET /v1/replay/scenarios")
        t = pd.Timestamp(sc["stream_start"])
        start = pd.Timestamp(t.tz_localize(None)) if t.tz is not None else t     # the stream clock is local wall time
        return start.isoformat(), self.block_end(start)

    def block_end(self, start: pd.Timestamp) -> str:
        """The end of the live-range block holding `start` (the live range's end when it declares no blocks)."""
        for b in self.blocks:
            if pd.Timestamp(b["from"]) <= start < pd.Timestamp(b["to"]):
                return pd.Timestamp(b["to"]).isoformat()
        if not self.live_range:
            raise HTTPException(422, "the dataset declares no replay.live_range")
        return pd.Timestamp(self.live_range["to"]).isoformat()

    def start(self, body: StartIn) -> dict:
        if body.scenario is not None:
            if body.start is not None or body.end is not None:
                raise HTTPException(422, "give a scenario, or from and to: not both")
            a, b = self.scenario_range(body.scenario)
            body = StartIn(**{"from": a, "to": b, "nodes": body.nodes, "limit": body.limit, "scenario": body.scenario})
            self._from_live_range = False         # a scenario run ends with its block: it is not the endless live stream
        elif body.start is None or body.end is None:
            if not self.live_range:
                raise HTTPException(422, "give from and to: the dataset declares no replay.live_range")
            a = body.start or self.random_start()
            body = StartIn(**{"from": a, "to": body.end or (self.block_end(pd.Timestamp(a)) if self.blocks
                                                             else self.live_range["to"]),
                              "nodes": body.nodes, "limit": body.limit})
            self._from_live_range = True
        else:
            self._from_live_range = False
        with self.lock:
            if self.state["state"] in ("starting", "running", "stopping"):
                raise HTTPException(409, "a replay is already running: stop it first")
            self._stop.clear()
            self.state = {"state": "starting", "events_total": None, "events_done": 0, "recent": [], "error": None,
                          "started_at": datetime.now(timezone.utc).isoformat(), "finished_at": None,
                          "range": {"from": body.start, "to": body.end, "nodes": body.nodes, "limit": body.limit,
                                    **({"scenario": body.scenario} if body.scenario else {})}}
        threading.Thread(target=self._run, args=(body,), daemon=True, name="replay").start()
        return self.status()

    def _remember(self, report: dict) -> None:
        case = {k: report.get(k) for k in ("nodes", "data_start", "data_end", "injected")}
        with self.lock:
            for incident in set((report.get("investigations") or {}).values()):
                if incident:
                    self.cases[incident] = case
            if self.cases_file:
                self.cases_file.parent.mkdir(parents=True, exist_ok=True)
                self.cases_file.write_text(json.dumps(self.cases), encoding="utf-8")

    def random_start(self) -> str:
        """Each run starts somewhere different in the live range, leaving at least `min_remaining_hours` of its block
        (the live range itself when it declares no blocks)."""
        if self.blocks:
            b = self.rng.choice(self.blocks)
            a, b = pd.Timestamp(b["from"]), pd.Timestamp(b["to"])
        else:
            a, b = pd.Timestamp(self.live_range["from"]), pd.Timestamp(self.live_range["to"])
        steps = int(max(0, (b - self.min_remaining - a) / pd.Timedelta(minutes=15)))
        return (a + self.rng.randint(0, steps) * pd.Timedelta(minutes=15)).isoformat()

    def stop(self) -> dict:
        with self.lock:
            if self.state["state"] in ("starting", "running"):
                self.state["state"] = "stopping"
                self._stop.set()
        return self.status()

    def _progress(self, p: dict) -> None:
        with self.lock:
            if p.get("run"):                                 # the token in this run's incident ids (run-<token>-...)
                self.state["run"] = p["run"]
            if p.get("phase") == "scored":
                self.state["events_total"] = p["events"]
                if self.state["state"] == "starting":
                    self.state["state"] = "running"
            elif p.get("phase") == "event":
                self.state["events_done"] += 1
                self.state["recent"] = (self.state["recent"] + [p["report"]])[-RECENT:]
            elif p.get("phase") == "clock":                  # clock mode: one scored step of the feeder clock
                self.state.update(queue=p["queue"], current=p["current"], position=p["position"], pace=p["pace"],
                                  step_s=p["step_s"], summary=p["summary"],
                                  strip=((self.state.get("strip") or []) + [p["summary"]])[-self.strip_steps:])
                if self.state["state"] == "starting":
                    self.state["state"] = "running"
            elif p.get("phase") == "queue":                  # queue mode: what is detected and waiting, and now
                self.state.update(queue=p["queue"], current=p["current"], position=p["position"],
                                  events_total=self.state["events_done"] + len(p["queue"]) + (1 if p["current"] else 0))
                if self.state["state"] == "starting":
                    self.state["state"] = "running"
        if p.get("phase") == "posted":
            self.tryit.on_posted(p["report"])
            self._remember(p["report"])
        if p.get("phase") == "event":
            self.tryit.on_report(p["report"])

    def _run(self, body: StartIn) -> None:
        import pandas as pd
        try:
            driver = self.factory()
            start = pd.Timestamp(body.start) if body.start[:1].isdigit() else body.start
            end = pd.Timestamp(body.end) if body.end[:1].isdigit() else body.end
            source = getattr(driver, "source", None)
            if source is not None and hasattr(source, "span"):
                self.data_end, self.houses = str(source.span()[1]), list(source.nodes())
            else:
                self.data_end = getattr(driver, "data_end", None)
            if hasattr(driver, "clock_mode"):           # the platform's live stream: the feeder clock, Try it
                self.tryit.new_stream()
                while True:
                    with self.lock:
                        self.state["runs"] = self.state.get("runs", 0) + 1
                    driver.clock_mode(start, end, body.nodes, should_stop=self._stop.is_set,
                                      on_progress=self._progress, injections=self.tryit)
                    if self._stop.is_set() or not (self.restart_at_end and getattr(self, "_from_live_range", False)):
                        break
                    self.tryit.end_of_run("stopped: the stream reached the end of its range before its case was "
                                          "investigated")
                    if self._stop.wait(self.restart_pause_s):    # a breath between runs; a stop ends it at once
                        break
                    # the feeder never ends: the next run starts at a new random point; cases, Try it rows and
                    # their overlays carry on (only a user's start clears them)
                    start = pd.Timestamp(self.random_start())
                    if self.blocks:               # the next run ends with the block it starts in
                        end = pd.Timestamp(self.block_end(start))
                    with self.lock:
                        self.state["range"] = {**(self.state.get("range") or {}), "from": start.isoformat()}
            elif hasattr(driver, "queue_mode"):
                driver.queue_mode(start, end, body.nodes, should_stop=self._stop.is_set, on_progress=self._progress,
                                  take_injection=self.tryit.take)
            else:
                driver.events_mode(start, end, body.nodes, limit=body.limit, should_stop=self._stop.is_set,
                                   on_progress=self._progress)
            final = "stopped" if self._stop.is_set() else "done"
            err = None
        except Exception as exc:  # noqa: BLE001 - shown on the status, never swallowed
            log.exception("replay failed")
            final, err = "failed", f"{type(exc).__name__}: {exc}"[:400]
        self.tryit.end_of_run("stopped: the stream ended before its case was investigated")
        with self.lock:
            self.state.update(state=final, error=err, finished_at=datetime.now(timezone.utc).isoformat())


def create_app(driver_factory: Callable | None = None, live_range: dict | None = None,
               blocks: list[dict] | None = None, catalogue: Callable[[], list[dict]] | None = None,
               houses: Callable[[], list[dict]] | None = None) -> FastAPI:
    app = FastAPI(title="EnergyMind replay service (the ML team's detector output into the agent)")
    import os
    state = os.environ.get("EMS_STATE_DIR")
    declared = driver_factory is None and live_range is None
    runner = Runner(driver_factory or default_driver,
                    live_range if live_range is not None or driver_factory else declared_live_range(),
                    TryIt(try_it_settings(), Path(state) if state else None), state_dir=Path(state) if state else None,
                    blocks=blocks if blocks is not None else (declared_blocks() if declared else None),
                    catalogue=catalogue or (default_catalogue if declared else None),
                    houses=houses or (default_houses if declared else None))
    app.state.runner = runner
    admin = [Depends(key_guard("EMS_ADMIN_KEY"))]

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        return {"ready": True, "replay": True, "state": runner.status()["state"]}

    @app.get("/v1/replay", dependencies=admin)
    def status():
        return runner.status()

    @app.post("/v1/replay/start", dependencies=admin, status_code=202)
    def start(body: StartIn):
        return runner.start(body)

    @app.get("/v1/replay/scenarios", dependencies=admin)
    def scenarios():
        """The jury scenarios WITHOUT their truth: id, tier, house, title and a symptom-level description. No window, no
        expected family, no action (those are in the inspection service, `/v1/evaluation/scenarios`)."""
        from ..data.testbed import PUBLIC_KEYS
        cat = runner.catalogue()
        if not cat:
            raise HTTPException(404, "this dataset declares no scenarios")
        return [{k: c.get(k) for k in PUBLIC_KEYS} for c in cat]

    @app.get("/v1/replay/houses", dependencies=admin)
    def houses_table():
        """Each house's tier (easy | medium | hard | control) and type (A solar + battery, B grid only)."""
        table = runner.houses_table()
        if not table:
            raise HTTPException(404, "this dataset declares no house tiers")
        return [{"house_id": h["house_id"], "tier": h["tier"], "type": h["type"]} for h in table]

    @app.post("/v1/replay/stop", dependencies=admin, status_code=202)
    def stop():
        return runner.stop()

    @app.post("/v1/replay/inject", dependencies=admin, status_code=202)
    def inject(body: InjectIn):
        """Try it: a visitor's measurement fault on one house, next in line for the agent."""
        return runner.inject(body)

    @app.get("/v1/replay/faults", dependencies=admin)
    def faults():
        """The faults a visitor may inject, with their plain description."""
        from ..detector.injector import FAULTS
        return [{"fault": k, "description": v} for k, v in FAULTS.items()]

    @app.get("/v1/replay/cases/{incident_id}", dependencies=admin)
    def case(incident_id: str):
        """A posted case's houses and data window (and injection): for the simulated inspector only."""
        got = runner.cases.get(incident_id)
        if got is None:
            raise HTTPException(404, f"no case {incident_id} posted by this stream")
        return got

    @app.get("/v1/replay/injections", dependencies=admin)
    def injections():
        """What was injected (the truth): for the platform, which shows it only after the agent's proposal."""
        return runner.tryit.list()

    return app


def __getattr__(name):     # `uvicorn energymind_services.replay.app:app` builds the app lazily
    if name == "app":
        return create_app()
    raise AttributeError(name)
