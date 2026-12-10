"""The EnergyMind agent service (FastAPI).

Roles (one API key each, compared in constant time):
  detector   POST /v1/verdicts                    ingest a detector verdict
  detector   POST /v1/attributions                a late SHAP/LIME artifact (shown, never evidence)
  approvals  POST /v1/investigations/{id}/resume  deliver an authenticated operator's decision
  ops        GET /v1/incidents/rejected, POST /v1/admin/maintenance
  operator, client, ops, tech_manager, inspector   GET /v1/workorders, GET /v1/workorders/{id}
  operator, client                                  POST /v1/workorders/{id}/status
  any        GET /v1/investigations/{id}   (any key but a customer's)
  customer   GET /v1/me, /v1/customer/*            a key bound to one house (EM_CLIENT_KEYS): its own house only
Probes (/healthz, /readyz, /metrics) need no key. The service refuses to start without keys or a scope secret: it fails
closed. Background duties (watchdog, expiry sweeper, recovery) run on an interval and on demand.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hmac
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, field_validator

import energymind_contracts as c

from ..infra.audit import JsonlAudit
from ..infra.checkpointing import make_checkpointer
from ..infra.clock import SystemClock
from ..infra.config import Settings, build_llm
from ..coordination.coordinator import LocalIncidentCoordinator, salvage_verdict
from ..engine import Engine, EngineError
from ..coordination.executor import SandboxExecutor
from ..infra.gateway import Ports
from ..coordination.policy import load_policy
from ..infra.runtime_config import RuntimeConfig, default_config
from ..coordination.scope import HmacScope
from ..infra.store import Store
from ..watch import PhysicsWatch
from .metrics import Metrics, MeteredAudit

log = logging.getLogger("energymind.service")


class QuestionIn(BaseModel):
    """An operator's question to the agent (sypen design 5.8)."""
    question: str = Field(min_length=1, max_length=500)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("the question is empty")
        return v


class VerdictIn(BaseModel):
    verdict: dict
    feeder_id: str | None = None      # optional: the grid service is authoritative; a disagreeing claim is refused
    source_tz: str = "Africa/Tunis"


def create_app(settings: Settings, *, ports: Ports, clock=None, policy=None, llm=None,
               config: RuntimeConfig | None = None, agent="build", vault=None) -> FastAPI:
    # scope tokens travel in query strings (contract): httpx would log them with every request URL at INFO
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # a setting may hold several comma-separated keys: a key is rotated by adding the new one next to the old, moving
    # the clients, then removing the old (batch 2, D3; RUNBOOK "Keys")
    keys = [(role, k.strip()) for role, key in (
        ("detector", settings.detector_api_key), ("approvals", settings.approvals_api_key),
        ("ops", settings.ops_api_key), ("operator", settings.operator_api_key),
        ("inspector", settings.inspector_api_key), ("client", settings.client_api_key),
        ("tech_manager", settings.tech_manager_api_key)) if key is not None
        for k in key.get_secret_value().split(",") if k.strip()]
    # customer keys: each bound to one house; their own role, so a customer can never reach what `client` may (cards,
    # work orders) nor an endpoint that is open to every other role
    client_houses = settings.client_key_houses()
    keys += [("customer", k) for k, _ in client_houses]
    if not keys:
        raise RuntimeError("no api key configured: refusing to start unauthenticated "
                           "(set EM_DETECTOR_API_KEY, EM_APPROVALS_API_KEY, EM_OPS_API_KEY)")
    if settings.hmac_secret is None:
        raise RuntimeError("hmac secret missing: set EM_HMAC_SECRET (it signs the scope tokens)")

    clock = clock or SystemClock()
    policy = policy or load_policy(settings.policy_path)
    cfg = config or default_config(settings.agent_config_path)
    if settings.watch_overrides():                       # EM_WATCH_ENABLED / EM_WATCH_NODES win over the config file
        cfg = cfg.with_values(watch=settings.watch_overrides())
    data = Path(settings.data_dir)
    data.mkdir(parents=True, exist_ok=True)
    store = Store(data / "agent.db")
    metrics = Metrics(store, clock)
    from .bus import AuditBus
    bus = AuditBus(max_queue=1000)
    audit = MeteredAudit(JsonlAudit(data / "audit.jsonl", clock), metrics, bus=bus)
    scope = HmacScope(settings.hmac_secret.get_secret_value().encode(), clock,
                      default_ttl_s=cfg.investigation.deadline_s + cfg.coordination.scope_ttl_extra_s)
    executor = SandboxExecutor(store, clock, estimates=ports.estimates, scope=scope, approvals=ports.approvals)
    ports = dataclasses.replace(ports, execution=ports.execution or executor)
    # secure Noosphere cards: with a vault (EM_NOOSPHERE_DSN, or one passed in), search_cases reads only sealed cards
    # that verify for this site; without one, card sharing is off and /v1/security/* says so
    from .security import build_vault, alert_audit, head_anchor
    if vault is None:
        vault = build_vault(settings, audit=audit, store=store, clock=clock)
    elif getattr(vault, "on_alert", None) is None:
        vault.on_alert = alert_audit(audit)
    if vault is not None and getattr(vault, "anchor", None) is None:
        vault.anchor, vault.last_anchor = head_anchor(data / "ledger_head.json")
    if vault is not None:
        from ..adapters.vaulted import VaultedRetrieval
        ports = dataclasses.replace(ports, retrieval=VaultedRetrieval(vault, clock, ttl_s=settings.noosphere_certificate_ttl_s))
    coordinator = LocalIncidentCoordinator(store, clock, scope, policy, config=cfg, grid=ports.grid)
    if agent == "build":                 # production builds the real one; tests pass an AgentRuntime, None, or a factory
        from ..harness.wiring import build_agent
        agent = build_agent(settings, cfg, audit)
    elif callable(agent):                # factory(engine_ref, audit, cfg): a test agent that needs the engine
        agent = agent(lambda: engine, audit, cfg)
    engine = Engine(ports, store, clock, audit, policy, scope, coordinator=coordinator, agent=agent,
                    llm=llm if llm is not None else build_llm(settings, clock), language=settings.language,
                    execution_mode=settings.execution_mode, config=cfg,
                    checkpointer=make_checkpointer(settings.checkpoint_target, pool_max=settings.checkpoint_pool_max)
                    if settings.checkpoint_target else None)

    def maintenance() -> dict:
        # order matters: a hung investigation gets its fallback before recovery would continue it past its deadline
        out = {"watchdog": engine.watchdog_tick(), "expired": engine.sweep_expired(), "recovered": engine.recover_all(),
               "effects_expired": executor.ledger.expire(clock.now()), "checkpoints_pruned": engine.prune_checkpoints()}
        if any(out.values()):
            log.info("maintenance: %s", out)
        return out

    def investigate_safely(req: c.InvestigationRequest) -> None:
        try:
            res = engine.investigate(req)
        except EngineError as exc:
            log.warning("investigation not started: %s", exc)
            return
        except Exception:  # noqa: BLE001 - the watchdog/recovery will pick the thread up; never lose the process
            log.exception("investigation failed unexpectedly")
            return
        try:                                    # design 5.7: a case closed on a confirming check becomes a card
            from .cards import card_from_a_confirming_check
            card_from_a_confirming_check(engine, record_outcome, res, clock.now())
        except Exception:  # noqa: BLE001 - a card that cannot be made never touches the case
            log.exception("candidate card from a confirming check failed")

    # ---------------- the physics watch (off unless watch.enabled): its own thread, its own small worker pool ----
    watch, watch_pool, watch_seen = None, None, {"last_window_end": None}
    if cfg.watch.enabled:
        if ports.laws is None or ports.node_context is None:
            raise RuntimeError("the physics watch needs the law service and the node context (EM_FEEDER_URL / "
                               "EM_PHYSICS_URL / EM_NODE_CONTEXT_URL)")
        watch_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="watch-investigate")

        def on_watch_request(req: c.InvestigationRequest) -> None:
            engine.accept(req)                             # durable first, as /v1/verdicts does ...
            watch_pool.submit(investigate_safely, req)     # ... then investigated off the watch thread

        try:
            # the metered audit: a gap reaches em_watch_gaps_total and /readyz
            watch = PhysicsWatch(laws=ports.laws, node_context=ports.node_context, coordinator=coordinator,
                                 store=store, scope=scope, clock=clock, audit=audit, config=cfg,
                                 on_request=on_watch_request)
        except BaseException:
            watch_pool.shutdown(wait=False)
            raise
        evaluate = watch.tick

        def observed_tick(window_end):
            leads = evaluate(window_end)
            metrics.watch_windows.inc()
            for lead in leads:
                metrics.watch_leads.labels(lead.origin).inc()
            metrics.watch_lag_s.set(max(0.0, (clock.now() - window_end).total_seconds()))
            watch_seen["last_window_end"] = window_end.isoformat()
            return leads

        watch.tick = observed_tick                         # run_forever calls self.tick

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        stop, thread = threading.Event(), None
        if watch is not None:
            thread = threading.Thread(target=watch.run_forever, args=(stop,), name="physics-watch", daemon=True)
            app.state.watch_thread = thread
            thread.start()
        async def loop():
            while True:
                await asyncio.sleep(settings.maintenance_interval_s)
                try:
                    await asyncio.to_thread(maintenance)
                except Exception:  # noqa: BLE001 - maintenance must never kill the service
                    log.exception("maintenance pass failed")
        task = asyncio.create_task(loop())
        try:
            yield
        finally:
            task.cancel()
            if thread is not None:
                stop.set()
                await asyncio.to_thread(thread.join, 10)
                watch_pool.shutdown(wait=False, cancel_futures=True)    # a running investigation is recovered on restart

    app = FastAPI(title="EnergyMind agent", version="2.0.0", lifespan=lifespan)
    app.state.store, app.state.audit, app.state.engine = store, audit, engine
    app.state.executor, app.state.metrics, app.state.coordinator = executor, metrics, coordinator
    app.state.clock, app.state.maintenance = clock, maintenance
    app.state.settings, app.state.ports, app.state.policy = settings, ports, policy
    app.state.watch, app.state.watch_pool, app.state.watch_thread = watch, watch_pool, None
    app.state.vault = vault

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        response = await call_next(request)
        response.headers["x-request-id"] = request.state.request_id
        return response

    @app.exception_handler(EngineError)
    async def engine_error(request: Request, exc: EngineError):
        return JSONResponse(status_code=c.HTTP_STATUS[exc.code],
                            content=exc.body(request.state.request_id).model_dump(mode="json"))

    def role_of(x_api_key: str | None) -> str:
        if not x_api_key:
            raise HTTPException(401, "missing X-API-Key")
        found = None
        for role, key in keys:                    # no early exit: constant time per key
            if hmac.compare_digest(key.encode(), x_api_key.encode()):
                found = role
        if found is None:
            raise HTTPException(401, "invalid API key")
        return found

    def require(*roles: str):
        def dep(x_api_key: str | None = Header(default=None)) -> str:
            role = role_of(x_api_key)
            if (roles and role not in roles) or (not roles and role == "customer"):
                raise HTTPException(403, f"role '{role}' may not call this endpoint")
            return role
        return dep

    def identity(x_api_key: str | None) -> tuple[str, str | None]:
        """(role, house): the house is set for a customer key only."""
        role = role_of(x_api_key)
        house = next((h for k, h in client_houses if hmac.compare_digest(k.encode(), x_api_key.encode())), None)             if role == "customer" else None
        return role, house

    # ---------------- probes ----------------
    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        reasons = []
        try:
            store.latest_version("__readyz__")
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"store: {type(exc).__name__}")
        if not audit.verify():
            reasons.append("audit chain invalid or unreadable")
        if reasons:
            return JSONResponse(status_code=503, content={"ready": False, "reasons": reasons})
        degraded = []
        if engine.agent is None:
            degraded.append("agent: no LLM configured, every case ends 'agent unavailable' (flag + inspection)")
        health = engine.llm_health()
        if not health["configured"]:
            degraded.append("llm: not configured (templates only)")
        elif not health["ok"]:
            degraded.append(f"llm: {health['last_error']}")
        return {"ready": True, "degraded": degraded, "config_version": cfg.version, "policy_version": policy["version"],
                "watch": {"enabled": watch is not None, "last_window_end": watch_seen["last_window_end"],
                          "gaps_last_hour": metrics.gaps_last_hour()}}

    @app.get("/metrics")
    def metrics_endpoint() -> Response:
        return PlainTextResponse(metrics.render().decode(), media_type="text/plain; version=0.0.4")

    # ---------------- ingestion ----------------
    @app.post("/v1/attributions", status_code=202)
    def attribution(body: c.ExplanationArtifact, _: str = Depends(require("detector", "ops"))):
        """A SHAP/LIME artifact that arrived after its verdict (contract 2.3.0): shown, never evidence."""
        incident = coordinator.attach_attribution(body)
        if incident is None:
            raise HTTPException(404, "this attribution explains no verdict held here (node_id + model_run_id)")
        return {"incident_id": incident, "artifact_id": body.artifact_id}

    @app.post("/v1/verdicts", status_code=202)
    def ingest(body: VerdictIn, background: BackgroundTasks, _: str = Depends(require("detector", "ops"))):
        try:
            verdict, gaps = salvage_verdict(body.verdict, source_tz=body.source_tz)
        except Exception as exc:  # noqa: BLE001 - whatever is wrong, it stays visible to operators
            store.rejected_add(body.verdict, f"{type(exc).__name__}: {exc}"[:500])
            return JSONResponse(status_code=422, content={"detail": "verdict rejected", "reason": str(exc)[:300]})
        try:
            req, info = coordinator.ingest_detail(verdict, feeder_id=body.feeder_id, input_gaps=gaps)
        except Exception as exc:  # noqa: BLE001 - a feeder mismatch or an unreachable grid stays visible
            store.rejected_add(body.verdict, f"{type(exc).__name__}: {exc}"[:500])
            return JSONResponse(status_code=422, content={"detail": "verdict rejected", "reason": str(exc)[:300]})
        if req is None:          # a normal verdict, or one absorbed into its house's episode
            return JSONResponse(status_code=200, content=info)
        thread = engine.accept(req)          # durable before the response: a crash now cannot lose it
        metrics.ingestion_lag_s.observe(max(0.0, (clock.now() - verdict.end).total_seconds()))
        background.add_task(investigate_safely, req)
        return {"incident_id": req.incident.incident_id, "incident_version": req.incident.incident_version,
                "investigation_id": thread}

    # ---------------- reading and deciding ----------------
    @app.get("/v1/investigations/{investigation_id}")
    def get_investigation(investigation_id: str, _: str = Depends(require())):
        return engine.resource(investigation_id).model_dump(mode="json")

    @app.post("/v1/investigations/{investigation_id}/resume")
    def resume(investigation_id: str, body: c.ResumeRequest, _: str = Depends(require("approvals"))):
        if ports.approvals is None:
            raise EngineError("DEPENDENCY_UNAVAILABLE", "no approval service configured")
        return engine.resume(investigation_id, body).model_dump(mode="json")

    @app.get("/v1/investigations/{investigation_id}/trace")
    def trace(investigation_id: str, _: str = Depends(require())):
        return engine.trace_of(investigation_id)

    @app.post("/v1/investigations/{investigation_id}/questions", status_code=202)
    def ask(investigation_id: str, body: QuestionIn, background: BackgroundTasks,
            role: str = Depends(require("operator", "ops"))):
        newer = engine.ask(investigation_id, body.question.strip(), operator_id=role)
        thread = engine.accept(newer)
        background.add_task(investigate_safely, newer)
        return {"incident_id": newer.incident.incident_id, "incident_version": newer.incident.incident_version,
                "investigation_id": thread}

    # ---------------- events (report Table 9): outbox, at-least-once ----------------
    @app.get("/v1/events")
    def events(after: int = 0, limit: int | None = None, _: str = Depends(require())):
        page = cfg.api.events_page if limit is None else limit
        rows = store.events_after(after, max(1, min(page, cfg.api.events_page_max)))
        return {"events": [e for _, e in rows], "cursor": rows[-1][0] if rows else after}

    # ---------------- reviewed outcomes -> candidate cases (report 9.3) ----------------
    cases_port = None
    if settings.cases_url and settings.cases_curation_key:
        from ..adapters.http import HttpCasesPort
        cases_port = HttpCasesPort(settings.cases_url, timeout_s=settings.http_timeout_s,
                                   headers={"X-API-Key": settings.cases_curation_key.get_secret_value()})

    def record_outcome(investigation_id: str, body: c.ReviewedOutcome) -> dict:
        """A cause verified by a person becomes a candidate card for the case library (challenge goal 4); used by the
        approval service's route and by the platform's 'Record the true cause'."""
        from ..coordination.curation import CurationRefused, curate
        state = engine.snapshot(investigation_id)
        if state is None or state.get("proposal") is None:
            raise EngineError("NOT_FOUND", f"no proposal for {investigation_id}")
        try:
            cand = curate(body, c.Proposal.model_validate(state["proposal"]), state,
                          card_ttl_days=cfg.curation.card_ttl_days, benchmark_mode=settings.benchmark_mode)
        except CurationRefused as exc:
            raise EngineError("PRECONDITION_FAILED", str(exc)) from None
        audit.append({"type": "outcome_reviewed", "incident_id": body.incident_id, "outcome_id": body.outcome_id,
                      "verified_cause": body.verified_cause, "source": body.source, "candidate_id": cand.candidate_id})
        if vault is not None:                # waits for a client or an operator: only their approval seals a card
            try:
                vault.register_candidate(cand.model_dump(mode="json"))
            except Exception:  # noqa: BLE001 - a vault that cannot take it never touches the case
                log.exception("candidate card could not be registered in the vault")
        submitted = cases_port.submit(cand) if cases_port else {"status": "not_submitted: no case library configured"}
        return {"candidate": cand.model_dump(mode="json"), "library": submitted}

    @app.post("/v1/investigations/{investigation_id}/outcome")
    def outcome(investigation_id: str, body: c.ReviewedOutcome, _: str = Depends(require("approvals"))):
        return record_outcome(investigation_id, body)

    # ---------------- the simulated inspector (design 2026-11-27, 5.5): reports on approved inspections ----------------
    def _thread_of(incident_id: str) -> str | None:
        threads = store.threads_of(incident_id)
        return threads[-1] if threads else None

    @app.get("/v1/inspections")
    def inspection_tickets(status: str | None = None, _: str = Depends(require("inspector", "ops"))):
        return [{**t, "investigation_id": _thread_of(t["incident_id"])} for t in store.inspections(status)]

    @app.post("/v1/inspections/{ticket_id}/report")
    def inspection_report(ticket_id: str, body: dict, _: str = Depends(require("inspector"))):
        import secrets
        ticket = next((t for t in store.inspections() if t["ticket_id"] == ticket_id), None)
        if ticket is None:
            raise HTTPException(404, f"no inspection ticket {ticket_id}")
        if ticket["status"] != "open" or not store.inspection_report(ticket_id):
            raise HTTPException(409, f"inspection ticket {ticket_id} is already {ticket['status']}")
        finding = body.get("finding") if body.get("finding") in c.HYPOTHESIS_FAMILY else None
        thread = _thread_of(ticket["incident_id"])
        st = (engine.snapshot(thread) if thread else None) or {}
        kept = {h["kind"] for h in st.get("hyps") or [] if h.get("status") != "eliminated"}
        confirmed = bool(finding and finding in kept)
        audit.append({"type": "inspection_reported", "incident_id": ticket["incident_id"], "ticket_id": ticket_id,
                      "node_id": ticket["node_id"], "finding": finding, "detail": str(body.get("detail") or "")[:200],
                      "source": str(body.get("source") or ""), "simulated": True, "confirmed": confirmed})
        closed = _close_work_order(ticket, finding, str(body.get("detail") or ""))
        card = None
        if finding and thread and st.get("proposal"):
            prop = c.Proposal.model_validate(st["proposal"])
            evidence = list(prop.evidence_ids) or sorted((st.get("evidence") or {}).keys())[:1]
            try:
                card = record_outcome(thread, c.ReviewedOutcome(
                    outcome_id=f"O-{secrets.token_hex(4)}", incident_id=prop.incident_id,
                    incident_version=prop.incident_version, verified_cause=finding, evidence_ids=evidence,
                    reviewer_id="simulated-inspector", source="simulated_inspection", decided_at=clock.now()))
            except Exception as exc:  # noqa: BLE001 - the finding is recorded; a card that cannot be made is said so
                card = {"status": f"no card: {type(exc).__name__}: {exc}"[:200]}
        return {"ticket_id": ticket_id, "finding": finding, "confirmed": confirmed, "card": card,
                "work_order": closed}

    # ---------------- work orders: what a person does once an action is approved (contract 2.7.0) ----------------
    from ..coordination import workorders as WO

    def _close_work_order(ticket: dict, finding: str | None, detail: str) -> str | None:
        """The inspector's report closes the work order that asked for the visit, with the finding as its outcome."""
        wo = store.workorder_by_action(ticket["action_hash"])
        if wo is None:
            return None
        note = f"inspection reported: {finding or 'no finding'}" + (f" ({detail[:120]})" if detail else "")
        outcome, now_row = WO.set_status(store, wo["work_order_id"], "done", note, clock.now())
        if outcome == "updated":
            audit.append({"type": "workorder_status", "work_order_id": wo["work_order_id"],
                          "incident_id": wo["incident_id"], "from": wo["status"], "to": "done", "via": "inspection_report",
                          "ticket_id": ticket["ticket_id"], "finding": finding, "role": "inspector"})
        return wo["work_order_id"]

    WO_READ = ("operator", "client", "ops", "tech_manager", "inspector")
    WO_WRITE = ("operator", "client")

    @app.get("/v1/workorders")
    def list_work_orders(status: str | None = None, incident_id: str | None = None,
                         _: str = Depends(require(*WO_READ))):
        if status is not None and status not in WO.STATUSES:
            raise HTTPException(422, f"status is one of {', '.join(WO.STATUSES)}")
        rows = store.workorders(status, incident_id)
        return {"work_orders": [WO.as_contract(w).model_dump(mode="json") for w in rows],
                "counts": {s: sum(1 for w in store.workorders() if w["status"] == s) for s in WO.STATUSES}}

    @app.get("/v1/workorders/{work_order_id}")
    def get_work_order(work_order_id: str, _: str = Depends(require(*WO_READ))):
        wo = store.workorder_get(work_order_id)
        if wo is None:
            raise HTTPException(404, f"no work order {work_order_id}")
        return WO.as_contract(wo).model_dump(mode="json")

    @app.post("/v1/workorders/{work_order_id}/status")
    def set_work_order_status(work_order_id: str, body: c.WorkOrderStatusIn, role: str = Depends(require(*WO_WRITE))):
        outcome, wo = WO.set_status(store, work_order_id, str(body.status), body.note, clock.now())
        if outcome == "missing":
            raise HTTPException(404, f"no work order {work_order_id}")
        if outcome == "refused":
            raise HTTPException(409, f"work order {work_order_id} is {wo['status']}: it cannot become {body.status}")
        if outcome == "updated":
            audit.append({"type": "workorder_status", "work_order_id": work_order_id, "incident_id": wo["incident_id"],
                          "to": str(body.status), "role": role, "note": body.note[:200], "via": "operator"})
        return {"changed": outcome == "updated", "work_order": WO.as_contract(wo).model_dump(mode="json")}

    @app.get("/v1/inspections/closed-by-agent")
    def closed_by_agent(_: str = Depends(require("inspector", "ops"))):
        """The cases the agent closed alone on a confirming check: for the after-the-fact evaluation (counts only)."""
        out = []
        for e in audit.read():
            if e.get("type") == "outcome_reviewed" and e.get("source") in ("check_confirmed", "weighed"):
                inc = store.incident_get(e["incident_id"]) or {}
                out.append({"incident_id": e["incident_id"], "verified_cause": e.get("verified_cause"),
                            "node_id": (inc.get("node_ids") or [None])[0]})
        return out

    # ---------------- quality effects (report Table 15) ----------------
    @app.get("/v1/quality")
    def quality(node_id: str | None = None, status: str | None = None, _: str = Depends(require())):
        return executor.ledger.effects(node_id, status)

    class RevertIn(BaseModel):
        reason: str

    @app.post("/v1/quality/{action_hash}/revert")
    def revert(action_hash: str, body: RevertIn, _: str = Depends(require("ops"))):
        n = executor.ledger.revert(action_hash, body.reason)
        audit.append({"type": "effect_reverted", "action_hash": action_hash, "reason": body.reason[:200], "count": n})
        return {"reverted": n}

    # ---------------- operator interface (report 8.4): reads here, decisions through the approval service ----------
    if settings.operator_api_key is not None:
        from .operator import build_router as operator_router
        from .platform import build_router as platform_router
        app.include_router(operator_router(engine, store, settings, require, cfg))
        app.include_router(platform_router(engine, store, audit, settings, require, ports, scope=scope, bus=bus,
                                           role_of=role_of, record_outcome=record_outcome, vault=vault, clock=clock))

    # ---------------- the customer's space (/v1/me, /v1/customer/*): keys bound to one house ----------------
    from .customer import build_router as customer_router
    from .platform import load_platform_config
    app.include_router(customer_router(engine, store, audit, settings, ports, scope, clock, identity,
                                       load_platform_config(settings.platform_config_path)))

    # ---------------- secure Noosphere cards: approval, alerts, ledger, demo controls ----------------
    from .security import router as security_router
    app.include_router(security_router(vault, audit, require, settings, bus=bus, role_of=role_of))

    # ---------------- test bench (dev / demo only) ----------------
    if settings.testbench:
        import types

        from energymind_testbench.api import build_router   # separate package: never in production images

        def llm_factory(revoked: bool = False):
            if not revoked:
                return build_llm(settings, clock)
            from pydantic import SecretStr

            from ..llm.client import GroqLLM
            # a REAL call with a key the provider refuses: the agent's degraded path, not a simulated failure
            return GroqLLM(settings.model_copy(update={"groq_api_key": SecretStr("gsk_revoked_by_the_test_bench")}),
                           clock)

        app.include_router(build_router(types.SimpleNamespace(
            engine=engine, coordinator=coordinator, store=store, audit=audit, policy=policy, settings=settings,
            clock=clock, llm_factory=llm_factory)))

    # ---------------- operators ----------------
    @app.get("/v1/incidents/rejected")
    def rejected(_: str = Depends(require("ops"))):
        return store.rejected_list()

    @app.post("/v1/admin/maintenance")
    def run_maintenance(_: str = Depends(require("ops"))):
        return maintenance()

    if settings.dev_cors:                    # the Next dev server only (EM_DEV_CORS=1); never on in production
        from fastapi.middleware.cors import CORSMiddleware
        app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"], allow_methods=["*"],
                           allow_headers=["*"])

    return app
