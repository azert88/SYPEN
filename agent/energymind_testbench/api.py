"""HTTP API of the test bench and the live console (mounted only when EM_TESTBENCH=true, own key)."""
from __future__ import annotations

import asyncio
import hmac
import json
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Union

from fastapi import APIRouter, Body, Depends, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from energymind_agent.infra.audit import JsonlAudit
from .models import DecisionInput, ScenarioSpec, SuiteSpec, VerdictInput, schemas
from .runner import TestbenchRunner

STATIC = Path(__file__).parent / "static"
EXAMPLES = Path(__file__).resolve().parents[1] / "scenarios"
GRAPH_STEPS = ["validate", "plan", "act", "retrieve", "propose", "policy", "dispatch", "await"]

AnyInput = Annotated[Union[ScenarioSpec, VerdictInput, SuiteSpec], Field(discriminator="kind")]


class TamperIn(BaseModel):
    entry: int = Field(default=3, ge=0)


def _summary_of(engine, thread: str) -> dict:
    from energymind_agent.engine import EngineError
    try:
        res = engine.resource(thread)
    except EngineError:            # accepted, first checkpoint not written yet
        return {"thread": thread, "state": "queued", "step": "validate", "hypotheses": [], "checks_run": [],
                "simulations": [], "proposal": None, "pending": [], "checks_used": 0, "llm_calls": 0}
    st = engine.snapshot(thread) or {}
    p = res.proposal
    return {
        "thread": thread, "state": res.state, "step": st.get("step"), "incident": res.incident_id,
        "version": res.incident_version, "checks_used": res.checks_used, "llm_calls": res.llm_calls_used,
        "hypotheses": [h.model_dump(mode="json") for h in p.hypotheses] if p else
        [dict(x) for x in st.get("hyps", [])],
        "checks_run": [x for x in st.get("checks_run", [])],
        "simulations": st.get("simulations", []),
        "proposal": None if p is None else {
            "status": p.status, "escalation_reason": p.escalation_reason, "confidence": p.confidence,
            "verdict_label": p.verdict_label, "recommended_check": p.recommended_check, "missing": p.missing,
            "explanation": p.explanation.model_dump(mode="json"), "retrieved_case_ids": p.retrieved_case_ids,
            "actions": [{"action": a.action, "action_hash": a.action_hash, "rationale": a.rationale,
                         "node": a.scope.node_id, "channels": a.scope.channels,
                         "decision": st.get("decisions", {}).get(a.action_hash, {}).get("outcome"),
                         "executed": a.action_hash in st.get("executed", {}),
                         "pending": a.action_hash in res.pending_approval_action_hashes} for a in p.proposed_actions]},
        "pending": res.pending_approval_action_hashes,
        "topology_snapshot_id": st.get("topology_snapshot_id"), "degraded": st.get("degraded"),
    }


def _events(ctx, run) -> list[dict]:
    """The run's timeline: its notes, then every audit entry of its incidents, in chain order."""
    out = [{"source": "bench", **n} for n in run.notes]
    incidents = set(run.incidents)
    for i, e in enumerate(ctx.audit.read()):
        if e.get("incident_id") in incidents or e.get("thread") in run.threads:
            ev = {k: v for k, v in e.items() if k not in ("prev_hash", "kind")}
            out.append({"source": "audit", "seq": i, "t": e.get("ts"), "kind": e["type"], **ev})
    return out


def build_router(ctx) -> APIRouter:
    runner = TestbenchRunner(ctx)
    key = ctx.settings.testbench_api_key.get_secret_value() if ctx.settings.testbench_api_key else None
    if not key:
        raise RuntimeError("EM_TESTBENCH_API_KEY is required to mount the test bench")

    def guard(x_api_key: str | None = Header(default=None)) -> None:
        if not x_api_key or not hmac.compare_digest(x_api_key.encode(), key.encode()):
            raise HTTPException(401, "test bench key required")

    r = APIRouter()
    g = [Depends(guard)]

    @r.get("/console", include_in_schema=False)
    def console():
        return FileResponse(STATIC / "console.html", media_type="text/html")

    @r.get("/console/{name}", include_in_schema=False)
    def asset(name: str):
        if name not in ("console.js", "console.css"):
            raise HTTPException(404)
        return FileResponse(STATIC / name, media_type="text/javascript" if name.endswith(".js") else "text/css")

    # ---- the impact console: the study of the ML team's detector output, replayed case by case
    @r.get("/impact", include_in_schema=False)
    def impact_page():
        return FileResponse(STATIC / "impact.html", media_type="text/html")

    @r.get("/impact/{name}", include_in_schema=False)
    def impact_asset(name: str):
        if name not in ("impact.js", "impact.css"):
            raise HTTPException(404)
        return FileResponse(STATIC / name, media_type="text/javascript" if name.endswith(".js") else "text/css")

    @r.get("/v1/testbench/impact", dependencies=g)
    def impact_summary():
        from .impact import load_impact
        return load_impact()

    @r.get("/v1/testbench/impact/cases/{event}", dependencies=g)
    def impact_case(event: int):
        from .impact import load_case
        got = load_case(event)
        if got is None:
            raise HTTPException(404, f"no case {event} in the impact study")
        return got

    @r.get("/v1/testbench/schemas", dependencies=g)
    def get_schemas():
        return schemas()

    @r.get("/v1/testbench/examples", dependencies=g)
    def examples():
        out = []
        for p in sorted(EXAMPLES.rglob("*.json")):
            out.append({"name": str(p.relative_to(EXAMPLES)).replace("\\", "/"),
                        "body": json.loads(p.read_text(encoding="utf-8"))})
        return out

    @r.post("/v1/testbench/runs", dependencies=g)
    def submit(body: AnyInput = Body(...)):
        run = runner.submit(body)
        return {"run_id": run.run_id, "status": run.status}

    @r.get("/v1/testbench/runs", dependencies=g)
    def list_runs():
        return [{"run_id": x.run_id, "kind": x.kind, "status": x.status, "started_at": x.started_at}
                for x in runner.runs.values()]

    @r.get("/v1/testbench/runs/{run_id}", dependencies=g)
    def get_run(run_id: str):
        run = runner.runs.get(run_id)
        if run is None:
            raise HTTPException(404, "unknown run")
        return {"run_id": run.run_id, "kind": run.kind, "status": run.status, "spec": run.spec,
                "error": run.error, "bench_run": run.bench_run, "baseline": run.baseline, "children": run.children,
                "investigations": [_summary_of(ctx.engine, t) for t in run.threads],
                "truth": run.truth, "grade": run.grade, "llm": ctx.engine.llm_health(),
                "started_at": run.started_at, "finished_at": run.finished_at}

    @r.get("/v1/testbench/runs/{run_id}/events", dependencies=g)
    async def events(run_id: str):
        run = runner.runs.get(run_id)
        if run is None:
            raise HTTPException(404, "unknown run")

        async def stream():
            sent, last_state, idle = 0, None, 0
            while True:
                evs = await asyncio.to_thread(_events, ctx, run)
                for e in evs[sent:]:
                    yield f"event: step\ndata: {json.dumps(e, default=str)}\n\n"
                sent = len(evs)
                state = await asyncio.to_thread(lambda: [_summary_of(ctx.engine, t) for t in run.threads])
                blob = json.dumps(state, default=str)
                if blob != last_state:
                    yield f"event: state\ndata: {json.dumps({'status': run.status, 'investigations': state}, default=str)}\n\n"
                    last_state = blob
                idle = idle + 1 if run.status not in ("queued", "running") else 0
                if idle > 6:
                    yield f"event: done\ndata: {json.dumps({'status': run.status})}\n\n"
                    return
                await asyncio.sleep(0.5)
        return StreamingResponse(stream(), media_type="text/event-stream")

    @r.post("/v1/testbench/runs/{run_id}/decision", dependencies=g)
    def decision(run_id: str, d: DecisionInput):
        if d.run_id != run_id:
            raise HTTPException(400, "run_id mismatch")
        try:
            return runner.decide(d)
        except (KeyError, ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from None

    @r.post("/v1/testbench/runs/{run_id}/reveal", dependencies=g)
    def reveal(run_id: str):
        try:
            return runner.reveal(run_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None

    @r.get("/v1/testbench/runs/{run_id}/history", dependencies=g)
    def history(run_id: str):
        """Time travel: every checkpoint LangGraph kept for the run's investigations, oldest first."""
        run = runner.runs.get(run_id)
        if run is None:
            raise HTTPException(404, "unknown run")
        out = []
        for t in run.threads:
            steps = []
            for snap in ctx.engine.graph.get_state_history(ctx.engine.config(t)):
                s = (snap.values or {}).get("s") or {}
                steps.append({"checkpoint": snap.config["configurable"].get("checkpoint_id"), "step": s.get("step"),
                              "checks_used": s.get("checks_used"), "hypotheses": s.get("hyps", []),
                              "checks_run": s.get("checks_run", []), "stop_reason": s.get("stop_reason"),
                              "proposal_status": (s.get("proposal") or {}).get("status")})
            out.append({"thread": t, "steps": list(reversed(steps))})
        return out

    @r.post("/v1/testbench/tamper", dependencies=g)
    def tamper(t: TamperIn):
        """Edit ONE entry of a COPY of the audit log and verify: the real log is never touched."""
        src = Path(ctx.audit.path)
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / "audit.jsonl"
            shutil.copy(src, copy)
            lines = copy.read_text(encoding="utf-8").splitlines()
            if not lines:
                raise HTTPException(409, "the audit log is empty")
            k = min(t.entry, len(lines) - 1)
            row = json.loads(lines[k])
            row["status"] = "TAMPERED" if row.get("status") != "TAMPERED" else "ok"
            lines[k] = json.dumps(row, sort_keys=True)
            copy.write_text("\n".join(lines) + "\n", encoding="utf-8")
            broken = JsonlAudit(copy, ctx.clock).first_broken()
        return {"edited_entry": k, "entries": len(lines), "chain_valid_after_edit": broken is None,
                "first_broken_entry": broken, "real_log_valid": ctx.audit.verify()}

    return r
