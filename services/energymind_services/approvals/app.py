"""Approval service (stand-in for teammate E; report 8.3 and 8.4).

- Each operator has their own key (EMS_OPERATOR_KEYS="op-1:key1,op-2:key2"): the operator id comes from the key,
  never from the request body.
- A rejection or an override needs a reason; an override carries the replacement action (contract ApprovalRecord).
- First decision on an (incident version, action) wins; a second one is refused (409).
- The decision is written durably, then delivered to the agent (`POST /v1/investigations/{id}/resume` with the
  approvals key). If the agent is down, it stays in the outbox and is redelivered; the agent's resume is idempotent.

    EMS_OPERATOR_KEYS=... EMS_AGENT_URL=http://127.0.0.1:8000 EMS_AGENT_APPROVALS_KEY=... \
        uvicorn energymind_services.approvals.app:app --port 8103
"""
from __future__ import annotations

import asyncio
import hmac
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

import energymind_contracts as c

from ..common import KV, error
from ..settings import ROOT


class DecisionIn(BaseModel):
    investigation_id: str
    incident_id: str
    incident_version: int
    action_hash: str
    decision: str                      # approved | rejected | overridden | more_evidence
    reason: str = ""
    override_action: c.ProposedAction | None = None


def _operators() -> dict[str, str]:
    raw = os.environ.get("EMS_OPERATOR_KEYS", "")
    pairs = [x.split(":", 1) for x in raw.split(",") if ":" in x]
    if not pairs:
        raise RuntimeError("EMS_OPERATOR_KEYS is not set: no operator can decide (fail closed)")
    return {key: op for op, key in pairs}


class ApprovalService:
    def __init__(self, state_dir: Path, *, agent_url: str | None, agent_key: str | None, ttl_s: int = 3600,
                 http: httpx.Client | None = None):
        self.kv = KV(Path(state_dir) / "approvals.db")
        self.agent_url, self.agent_key, self.ttl_s = agent_url, agent_key, ttl_s
        self.http = http or httpx.Client(timeout=30)

    def decide(self, operator_id: str, d: DecisionIn) -> c.ApprovalRecord:
        now = datetime.now(timezone.utc)
        record = c.ApprovalRecord(        # the contract enforces the reason and the override action
            approval_id="A-" + uuid.uuid4().hex[:12], incident_id=d.incident_id, incident_version=d.incident_version,
            action_hash=d.action_hash, decision=d.decision, operator_id=operator_id, reason=d.reason,
            override_action=d.override_action, decided_at=now, expires_at=now + timedelta(seconds=self.ttl_s))
        slot = f"{d.incident_id}:v{d.incident_version}:{d.action_hash}"
        if not self.kv.put("decided", slot, record.approval_id, overwrite=False):
            raise HTTPException(409, "this action was already decided by another operator")
        self.kv.put("records", record.approval_id, record.model_dump(mode="json"))
        resume = c.ResumeRequest(approval_id=record.approval_id, action_hash=d.action_hash,
                                 expected_incident_version=d.incident_version, decision=d.decision, reason=d.reason,
                                 override_action=d.override_action)
        self.kv.put("outbox", record.approval_id, {"investigation_id": d.investigation_id,
                                                   "resume": resume.model_dump(mode="json"), "delivered": False,
                                                   "attempts": 0, "last_error": ""})
        self.deliver(record.approval_id)
        return record

    def deliver(self, approval_id: str) -> dict:
        item = self.kv.get("outbox", approval_id)
        if item is None or item["delivered"]:
            return item or {}
        item["attempts"] += 1
        try:
            if not self.agent_url:
                raise ConnectionError("no agent URL configured")
            r = self.http.post(f"{self.agent_url}/v1/investigations/{item['investigation_id']}/resume",
                               json=item["resume"], headers={"X-API-Key": self.agent_key or ""})
            if r.status_code in (200, 409):          # 409 = the agent refused (stale): a final answer, not a retry
                item["delivered"], item["agent_status"], item["agent_answer"] = True, r.status_code, r.json()
            else:
                item["last_error"] = f"HTTP {r.status_code}"
        except (httpx.TransportError, ConnectionError) as exc:
            item["last_error"] = f"{type(exc).__name__}"
        self.kv.put("outbox", approval_id, item)
        return item

    def redeliver_pending(self) -> int:
        n = 0
        for item in self.kv.all("outbox"):
            if not item["delivered"]:
                aid = item["resume"]["approval_id"]
                n += int(self.deliver(aid).get("delivered", False))
        return n


def create_app(service: ApprovalService | None = None, operators: dict[str, str] | None = None) -> FastAPI:
    operators = operators or _operators()
    service = service or ApprovalService(
        Path(os.environ.get("EMS_STATE_DIR") or ROOT / "data" / "work" / "approvals"),
        agent_url=os.environ.get("EMS_AGENT_URL"), agent_key=os.environ.get("EMS_AGENT_APPROVALS_KEY"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async def loop():
            while True:
                await asyncio.sleep(float(os.environ.get("EMS_REDELIVER_S", "15")))
                await asyncio.to_thread(service.redeliver_pending)
        task = asyncio.create_task(loop())
        try:
            yield
        finally:
            task.cancel()

    app = FastAPI(title="EnergyMind approval service (stand-in)", version=c.CONTRACT_VERSION, lifespan=lifespan)
    app.state.service = service

    def operator(x_api_key: str | None) -> str:
        found = None
        for key, op in operators.items():
            if x_api_key and hmac.compare_digest(key.encode(), x_api_key.encode()):
                found = op
        if found is None:
            raise HTTPException(401, "unknown operator key")
        return found

    @app.exception_handler(ValueError)
    async def _bad(request: Request, exc: ValueError):
        return error("MALFORMED_INPUT", str(exc), request)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.post("/v1/approvals")
    def decide(d: DecisionIn, x_api_key: str | None = Header(default=None)):
        rec = service.decide(operator(x_api_key), d)
        out = service.kv.get("outbox", rec.approval_id)
        return {"approval": rec.model_dump(mode="json"), "delivered": out["delivered"],
                "agent_status": out.get("agent_status"), "last_error": out.get("last_error")}

    @app.get("/v1/approvals/{approval_id}")
    def get(approval_id: str, request: Request):
        rec = service.kv.get("records", approval_id)
        if rec is None:
            return error("NOT_FOUND", f"no approval {approval_id}", request)
        return rec

    @app.post("/v1/admin/redeliver")
    def redeliver():
        return {"delivered": service.redeliver_pending()}

    return app


def __getattr__(name):
    if name == "app":
        return create_app()
    raise AttributeError(name)
