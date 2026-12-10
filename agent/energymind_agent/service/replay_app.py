"""The replay stack, for recording the demo video only (platform design section 2). Never linked from the platform.

It serves the same pages over a COPY of a recorded live run (the agent's store, checkpoints and audit log) and plays
the run back at its recorded pace: a replay clock starts when the page opens its stream, and every route answers as of
that moment (turns, causes, proposal, policy and decisions appear when they did). Read-only: decisions and questions
are refused. `/v1/platform/run` names the recorded run, and the page's footer shows it.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse

from ..infra.audit import JsonlAudit
from ..infra.clock import FakeClock
from ..infra.store import Store

STATIC = Path(__file__).resolve().parent / "static" / "platform-classic"
_HIDDEN = {"prev_hash", "hash", "kind"}
_TYPES = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".woff2": "font/woff2"}


class ReplayClock:
    """Plays the recorded events on a timeline of their own: the recorded spacing, except that idle gaps longer than
    `max_gap_s` are shortened to it; starts when the first stream opens and runs `speed` times faster."""

    def __init__(self, stamps: list[datetime], speed: float, max_gap_s: float | None, now: Callable[[], float]):
        self.speed, self._now, self._start = speed, now, None
        self._lock = threading.Lock()
        self.play = [0.0]
        for a, b in zip(stamps, stamps[1:]):
            gap = (b - a).total_seconds()
            self.play.append(self.play[-1] + (min(gap, max_gap_s) if max_gap_s else gap))

    def start(self) -> None:
        with self._lock:
            if self._start is None:
                self._start = self._now()

    def reached(self) -> int:
        """How many recorded events the replay has played (0 before it starts)."""
        if self._start is None:
            return 0
        pos = (self._now() - self._start) * self.speed
        return sum(1 for x in self.play if x <= pos)

    def wall_of(self, i: int) -> float:
        return self._start + self.play[i] / self.speed


def create_replay_app(data_dir: str | Path, *, speed: float, feeder: dict, max_gap_s: float | None = None,
                      results_path: str | Path | None = None,
                      integrations: dict | None = None, agent: dict | None = None,
                      now: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> FastAPI:
    data = Path(data_dir)
    audit = JsonlAudit(data / "audit.jsonl", FakeClock(datetime.now().astimezone()))
    rows = [{k: v for k, v in e.items() if k not in _HIDDEN} for e in audit.read()]
    if not rows:
        raise ValueError(f"no recorded audit entry in {data}")
    stamps = [datetime.fromisoformat(e["ts"]) for e in rows]
    clock = ReplayClock(stamps, speed, max_gap_s, now)
    app = FastAPI(title="EnergyMind recorded run (replay)")
    engine = None
    if (data / "agent.db").exists():
        from ..coordination.policy import load_policy
        from ..coordination.scope import HmacScope
        from ..engine import Engine
        from ..infra.gateway import Ports
        c_clock = FakeClock(stamps[-1])
        engine = Engine(Ports(), Store(data / "agent.db"), c_clock, audit, load_policy(),
                        HmacScope(b"replay-read-only", c_clock))

    def until() -> list[dict]:
        return rows[:clock.reached()]

    def seen(incident: str, typ: str) -> list[dict]:
        return [e for e in until() if e.get("incident_id") == incident and e.get("type") == typ]

    # ---------------- pages ----------------
    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/platform-classic")

    @app.get("/platform-classic", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/platform-classic/{path:path}", include_in_schema=False)
    def asset(path: str):
        f = (STATIC / path).resolve()
        if not f.is_relative_to(STATIC.resolve()) or not f.is_file() or f.suffix not in _TYPES:
            raise HTTPException(404)
        return FileResponse(f, media_type=_TYPES[f.suffix])

    # ---------------- what the recorded run was ----------------
    @app.get("/v1/platform/run")
    def run():
        return {"recorded": True, "folder": data.name, "from": stamps[0].isoformat(), "to": stamps[-1].isoformat(),
                "events": len(rows), "speed": speed, "max_gap_s": max_gap_s,
                "plays_in_s": round(clock.play[-1] / speed, 1)}

    @app.get("/v1/platform/agent")
    def agent_info():
        base = agent or {"model": None, "tools": [], "max_turns": 0, "deadline_s": 0, "families": {}}
        # a budget reading taken when the card was saved is not live: the replay shows no budget at all
        return {k: v for k, v in base.items() if not k.startswith(("tokens_", "requests_", "reset_", "waiting"))}

    @app.get("/v1/platform/feeder")
    def feeder_route():
        return feeder

    @app.get("/v1/platform/integrations")
    def integrations_route():
        return integrations or {"ports": [], "contract": "", "policy": {"version": "", "thresholds": {}}}

    @app.get("/v1/platform/cases")
    def cases():
        return {"available": False, "why": "a recorded run: the case library is not queried", "cards": [], "retrievals": []}

    @app.get("/v1/platform/scorecard")
    def scorecard_route():
        from .scorecard import scorecard
        return {**scorecard(until(), None), "evaluation_why": "a recorded run: the inspection service is not queried"}

    @app.get("/v1/platform/noosphere")
    def noosphere():
        from .platform import NOOSPHERE
        return {"site": {"feeder": feeder.get("feeder") or "FDR-1", "houses": len(feeder.get("houses") or []),
                         "snapshot": feeder.get("snapshot")}, **NOOSPHERE, "cards": [], "retrievals": [],
                "library": {"available": False, "why": "a recorded run: the case library is not queried"}}

    @app.get("/v1/platform/noosphere/candidates")
    def no_candidates():
        return []                             # nothing waits for review in a recording

    @app.post("/v1/platform/incidents/{investigation_id}/outcome")
    def no_outcome(investigation_id: str):
        raise HTTPException(409, "a recorded run: no cause is recorded")

    @app.post("/v1/platform/noosphere/candidates/{candidate_id}")
    def no_review(candidate_id: str):
        raise HTTPException(409, "a recorded run: no card is published")

    @app.post("/v1/platform/noosphere/cards/{case_id}/revoke")
    def no_revoke(case_id: str):
        raise HTTPException(409, "a recorded run: no card is revoked")

    # ---------------- the live stream and Try it: a recording has neither ----------------
    @app.get("/v1/platform/replay")
    def stream_status():
        return {"state": "recorded", "queue": [], "current": None, "position": None}

    @app.get("/v1/platform/try")
    def try_list():
        return []

    @app.get("/v1/platform/try/faults")
    def try_faults():
        return []

    @app.post("/v1/platform/try")
    def no_try():
        raise HTTPException(409, "a recorded run: no fault can be injected")

    @app.get("/v1/platform/explore/{asset_id}")
    def explore(asset_id: str):
        raise HTTPException(409, "a recorded run: the grid graph is not queried")

    @app.get("/v1/platform/results")
    def results():
        p = Path(results_path) if results_path else None
        if not p or not p.exists():
            return {"available": False, "why": "no evaluation file given to the replay"}
        d = json.loads(p.read_text(encoding="utf-8"))
        return {"available": True, "summary": d.get("summary", {}), "rows": d.get("rows", {}),
                **{k: d.get(k) for k in ("from", "to", "dataset", "note")}}

    # ---------------- the recorded investigations, as of the replay clock ----------------
    @app.get("/v1/platform/incidents")
    def incidents():
        if engine is None:
            return []
        out = []
        started = {e.get("incident_id") for e in until() if e.get("incident_id")}
        from .operator import ALL_STATES
        for thread, status, deadline in engine.store.list_investigations(ALL_STATES):
            st = engine.snapshot(thread) or {}
            inc = (st.get("request") or {}).get("incident", {})
            if inc.get("incident_id") not in started:
                continue
            proposed = bool(seen(inc["incident_id"], "proposal"))
            v = (inc.get("verdicts") or inc.get("leads") or [{}])[0]
            res = engine.resource(thread)
            out.append({"investigation_id": thread, "incident_id": inc["incident_id"], "version": res.incident_version,
                        "state": res.state if proposed else "investigating", "node": v.get("node_id"),
                        "nodes": inc.get("node_ids", []), "label": v.get("label"), "confidence": v.get("confidence"),
                        "proposal_status": res.proposal.status if proposed and res.proposal else None,
                        "pending": len(res.pending_approval_action_hashes) if proposed else 0,
                        "llm_calls": len(seen(inc["incident_id"], "agent_turn")),
                        "updated_at": (until() or rows)[-1]["ts"]})
        return out

    @app.get("/v1/platform/incidents/{investigation_id}")
    def incident(investigation_id: str):
        from .operator import investigation_detail
        d = investigation_detail(engine, investigation_id)
        iid = d["resource"]["incident_id"]
        if not seen(iid, "proposal"):
            d["resource"].update(proposal=None, state="investigating", pending_approval_action_hashes=[])
        decided = {e.get("action_hash") for e in seen(iid, "policy_decision")}
        d["decisions"] = {h: v for h, v in d["decisions"].items() if h in decided}
        done = {e.get("action_hash") for e in seen(iid, "execution_result")}
        d["executed"] = [h for h in d["executed"] if h in done]
        d["trace"] = [e for e in until() if e.get("incident_id") == iid]
        return d

    @app.get("/v1/investigations/{investigation_id}/trace")
    def trace(investigation_id: str):
        t = engine.trace_of(investigation_id)
        iid = engine.resource(investigation_id).incident_id
        turns = {(e.get("n"), e.get("tool")) for e in seen(iid, "agent_turn")}
        t["turns"] = [x for x in t["turns"] if (x.get("n"), x.get("tool")) in turns]
        if not seen(iid, "agent_finished"):
            t.update(draft=None, agent_unavailable=None)
        t["claim_checks"] = t["claim_checks"][:len(seen(iid, "claim_check")) + (1 if seen(iid, "proposal") else 0)]
        if not seen(iid, "agent_recommendation"):
            t["recommendation"] = None
        return t

    # ---------------- the stream, at the recorded pace ----------------
    @app.get("/v1/platform/stream")
    def stream(max_events: int | None = None):
        clock.start()

        def gen():
            sent = 0
            for seq, e in enumerate(rows):
                wait = clock.wall_of(seq) - now()
                if wait > 0:
                    sleep(wait)
                yield f"id: {seq}\nevent: audit\ndata: {json.dumps({'seq': seq, **e}, default=str)}\n\n"
                sent += 1
                if max_events and sent >= max_events:
                    return
            while not max_events:                 # the run is over: keep the page connected and quiet
                sleep(15)
                yield ": end of the recorded run\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.post("/v1/operator/decisions")
    def no_decision():
        raise HTTPException(409, "a recorded run: decisions are not sent")

    @app.post("/v1/investigations/{investigation_id}/questions")
    def no_question(investigation_id: str):
        raise HTTPException(409, "a recorded run: questions are not sent")

    return app
