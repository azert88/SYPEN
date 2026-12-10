"""Tool gateway: the only way the agent reaches a tool. Enforces tool list, scope, budget, deadline, idempotency.

It never raises into the investigation: every outcome is a GatewayResult with a typed status. The agent cannot widen
its scope, call an unlisted tool, exceed 3 checks, or call a tool after the deadline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from pydantic import TypeAdapter

import energymind_contracts as c

from .audit import AuditUnavailable, JsonlAudit
from ..case.catalog import CHECKS
from .clock import Clock
from ..coordination.scope import HmacScope
from .store import Store

Tool = c.ToolName


@dataclass
class Ports:
    context: object = None
    evidence: object = None
    checks: object = None
    simulation: object = None
    retrieval: object = None
    policy: object = None
    execution: object = None
    approvals: object = None
    grid: object = None          # GridContext (graph service; contract 2.1.0)
    estimates: object = None     # EstimateRequest -> EstimateResult (feeder service; contract 2.1.0)
    node_context: object = None  # NodeContext as raw JSON (graph service; contract 2.2.0), parsed tolerantly
    laws: object = None          # LawRequest -> LawReport (our physics service; contract 2.2.0)
    measurements: object = None  # MeasurementQuery -> MeasurementBatch (measurement store; sypen agent tool)
    graph_explore: object = None # explore(asset, relation, depth, scope) -> dict (Neo4j graph service; sypen)


@dataclass
class Budget:
    max_checks: int                 # from the request constraints (contract ceiling 3)
    max_attempts: int               # from configs/agent.yaml
    checks_used: int = 0
    attempts: int = 0


@dataclass
class CallContext:
    scope_token: str
    allowed_tools: list[str]
    deadline: datetime
    budget: Budget
    incident_id: str = ""
    incident_version: int = 0


@dataclass
class GatewayResult:
    status: str                     # ok | unsupported | denied | timeout | error
    value: object | None
    error: str
    record: c.ToolCallRecord


# tool -> (ports attribute, method, response type, consumes the check budget)
_TOOLS = {
    Tool.GET_ASSET_CONTEXT: ("context", "get_context", c.AssetContext, False),
    Tool.GET_EVIDENCE: ("evidence", "get_evidence", list[c.EvidenceRecord], False),
    Tool.RUN_SUPPORTED_CHECK: ("checks", "run_check", c.CheckResult, True),
    Tool.SIMULATE_HYPOTHESIS: ("simulation", "simulate", c.SimulationResult, True),
    Tool.RETRIEVE_CASES: ("retrieval", "query_cases", c.EvidenceCertificate, False),
    Tool.EVALUATE_LAWS: ("laws", "evaluate_laws", c.LawReport, True),     # one law screen = one of the 3 diagnostics
}


class ToolGateway:
    def __init__(self, ports: Ports, clock: Clock, audit: JsonlAudit, store: Store, scope: HmacScope):
        self.ports, self.clock, self.audit, self.store, self.scope = ports, clock, audit, store, scope

    def call(self, tool: Tool, request, *, ctx: CallContext, idem_key: str | None = None) -> GatewayResult:
        started = self.clock.now()
        status, value, error = self._run(tool, request, ctx, idem_key)
        response_hash = c.sha256_of(value) if value is not None else None
        evidence_id = getattr(value, "evidence_id", None)
        record = c.ToolCallRecord(
            tool=tool, request_hash=c.sha256_of(request), response_hash=response_hash, evidence_id=evidence_id,
            status=status, started_at=started,
            duration_ms=max(0, int((self.clock.now() - started).total_seconds() * 1000)))
        try:
            self.audit.append({"type": "tool_call", "incident_id": ctx.incident_id, "tool": tool.value,
                               "status": status, "request_hash": record.request_hash,
                               "response_hash": response_hash, "evidence_id": evidence_id, "error": error[:200],
                               "duration_ms": record.duration_ms,
                               "check_id": getattr(request, "check_id", None)})
        except AuditUnavailable:
            pass  # read-only investigation continues; actions are gated on the audit separately (engine)
        return GatewayResult(status, value, error, record)

    @staticmethod
    def _failed(ctx: CallContext, costs_check: bool) -> None:
        """A failed call costs a tool attempt (capped), not one of the 3 checks: no evidence was obtained."""
        ctx.budget.attempts += 1
        if costs_check:
            ctx.budget.checks_used -= 1

    def _run(self, tool: Tool, request, ctx: CallContext, idem_key: str | None):
        if tool.value not in ctx.allowed_tools or tool not in _TOOLS:
            return "denied", None, f"tool {tool.value} is not allowed"
        attr, method, rtype, costs_check = _TOOLS[tool]
        asset = getattr(request, "asset_id", None) or getattr(request, "target_asset_id", None)
        if not self.scope.check(ctx.scope_token, asset):
            return "denied", None, f"scope does not cover {asset or 'the request'}"
        if tool is Tool.RUN_SUPPORTED_CHECK and request.check_id not in CHECKS:
            return "denied", None, f"unknown check {request.check_id}"
        if self.clock.now() >= ctx.deadline:
            return "timeout", None, "deadline reached"
        if costs_check and ctx.budget.checks_used >= ctx.budget.max_checks:
            return "denied", None, "check budget exhausted"
        port = getattr(self.ports, attr, None)
        if port is None:
            return "error", None, f"no {attr} port configured"
        if costs_check:
            ctx.budget.checks_used += 1
        adapter = TypeAdapter(rtype)
        own_key = idem_key or getattr(request, "idempotency_key", None)
        idem_key = f"{tool.value}:{own_key}" if own_key else None

        def call() -> str:
            return adapter.dump_json(adapter.validate_python(getattr(port, method)(request))).decode()

        try:
            text = self.store.get_or_run(idem_key, call) if idem_key else call()
            value = adapter.validate_json(text)
        except TimeoutError as exc:
            self._failed(ctx, costs_check)
            return "timeout", None, str(exc)
        except Exception as exc:  # noqa: BLE001 - a port may fail in any way; the investigation must go on
            self._failed(ctx, costs_check)
            return "error", None, f"{type(exc).__name__}: {exc}"
        if isinstance(value, c.CheckResult) and not value.check.supported:
            return "unsupported", value, value.check.note or "check could not be evaluated"
        return "ok", value, ""
