"""The investigation engine: a LangGraph StateGraph between the detector and the policy.

validate -> plan <-> act -> retrieve -> propose -> policy -> dispatch -> await (interrupt: a human decides) -> end

Durability: LangGraph checkpoints the whole state synchronously after every node (`durability="sync"`) and is the single
source of truth; a crash replays at most one node, and every side effect inside a node is idempotent. The human pause is
a LangGraph `interrupt()`; a decision is a `Command(resume=...)`. LangGraph does not lock a thread against concurrent
workers, so every operation on an investigation runs under a lease (one owner, wall-clock TTL, renewed at each node):
a worker that lost its lease stops before touching the state. A small status table in the `Store` is only a projection
used to find stuck or waiting threads; it is never trusted over the checkpoint.

Guarantees (plan section 14): always a proposal or a terminal state; an action runs at most once; nothing runs
without a policy decision, an audit trace of the intent, and (for humans-only actions) a matching approval; the
detector's label and confidence are copied, never changed; a real grid event is never "repaired".
"""
from __future__ import annotations

import copy
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import energymind_contracts as c

from ..infra.audit import AuditUnavailable
from ..case.catalog import CHECKS, LAWS
from ..infra.checkpointing import make_checkpointer
from ..infra.clock import Clock
from ..infra.gateway import Budget, CallContext, Ports, ToolGateway
from ..case.hypotheses import (apply_physics_evidence, apply_symptoms, count_independent_sources, ensure_rival_families,
                          equipment_causes, from_strings, open_families, update_hypotheses)
from ..case.attribution import pick_attribution
from ..case.inquiry import Inquiry, primary_of, verdict_hash, window_ref
from ..case.context_intake import from_grid_context, from_verdict, parse_node_context
from energymind_contracts.law_catalog import law_requirements
from ..coordination.signature import build_signature
from ..llm.client import LLMUnavailable
from ..llm.explainer import draft_explanation
from ..llm.packet import build_packet
from ..llm.planner import choose_check
from ..case.planner import could_rule_out, candidate_checks, plan_next
from ..coordination.policy import validate_approval
from ..case.catalog import REASONING
from ..case.field_actions import ACTIONS
from ..infra.events import envelope
from ..case.proposal_builder import NoSafeAction, build_proposal, fallback_proposal
from ..infra.runtime_config import RuntimeConfig, default_config
from ..coordination.scope import HmacScope
from ..infra.store import Store


from .common import (ACTIVE, ALL_CRASH_POINTS, GRAPH_NODES, NODES, STEP_STATUS, _EXEC_LOCKS, _EXEC_LOCKS_GUARD, EngineError,
                     GraphState, LostRace, SimulatedCrash, _lock_for, lease_name)
from .execution import ExecutionSteps
from .intake import IntakeSteps
from .investigation import InvestigationSteps
from .proposal import ProposalSteps
from .agentic import AgenticSteps, AgentRuntime


class Engine(IntakeSteps, AgenticSteps, InvestigationSteps, ProposalSteps, ExecutionSteps):
    def __init__(self, ports: Ports, store: Store, clock: Clock, audit, policy: dict, scope: HmacScope, *,
                 crash=None, repeat_counter=None, coordinator=None, llm=None, language: str = "fr", checkpointer=None,
                 lease_ttl_s: float | None = None, lease_wait_s: float | None = None, execution_mode: str = "active",
                 config: RuntimeConfig | None = None, agent: AgentRuntime | None = None):
        if execution_mode not in ("active", "shadow"):
            raise ValueError("execution_mode must be 'active' or 'shadow'")
        self.execution_mode = execution_mode    # shadow: policy is evaluated and logged, nothing is ever executed
        self.cfg = config or default_config()   # every number the engine acts on (configs/agent.yaml)
        self._llm_health = {"ok": True, "last_error": "", "at": None}
        self.ports, self.store, self.clock, self.audit, self.policy, self.scope = ports, store, clock, audit, policy, scope
        self.llm = llm      # legacy structured client (unused by the agent loop)
        self.agent = agent  # the agent loop; None = every investigation ends "agent unavailable" (never scripted)
        self.gateway = ToolGateway(ports, clock, audit, store, scope)
        self.crash = crash or (lambda point: None)
        self.coordinator = coordinator
        self.repeat_counter = repeat_counter or (coordinator.repeat_count if coordinator else (lambda node, channels: 0))
        self.language = language
        self.lease_ttl_s = self.cfg.leases.ttl_s if lease_ttl_s is None else lease_ttl_s
        self.lease_wait_s = self.cfg.leases.wait_s if lease_wait_s is None else lease_wait_s
        self.owner = f"{os.getpid()}-{uuid.uuid4().hex[:10]}"
        self._rlocks: dict[str, threading.RLock] = {}
        self._rlocks_guard = threading.Lock()
        self._depth: dict[str, int] = {}
        path = Path(store.path)
        self._checkpointer = checkpointer or make_checkpointer(str(path.with_name(path.stem + ".graph.sqlite")))
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ the graph
    def _build_graph(self):
        g = StateGraph(GraphState)
        for name in GRAPH_NODES:
            g.add_node(name, self._wrap(name))
        g.add_edge(START, "validate")
        targets = {**{n: n for n in GRAPH_NODES}, END: END}
        for name in GRAPH_NODES:
            g.add_conditional_edges(name, self._route, targets)
        return g.compile(checkpointer=self._checkpointer, name="energymind-investigation")

    @staticmethod
    def _route(gs: GraphState) -> str:
        step = gs["s"]["step"]
        return END if step == "done" else step

    def _wrap(self, name: str):
        def node(gs: GraphState) -> dict:
            s = copy.deepcopy(gs["s"])
            self.crash(f"before:{name}")
            if not self.store.acquire_lease(lease_name(s["thread"]), self.owner, self.lease_ttl_s):   # renews if ours
                raise LostRace(s["thread"])      # another worker owns this investigation now: touch nothing
            getattr(self, f"_n_{name}")(s)
            self.crash(f"after:{name}")
            self._project(s)
            return {"s": s}
        return node

    def config(self, thread: str) -> dict:
        return {"configurable": {"thread_id": thread}, "recursion_limit": self.cfg.investigation.recursion_limit}

    # ------------------------------------------------------------------ leases
    @contextmanager
    def _lease(self, thread: str, wait_s: float | None = None):
        name = lease_name(thread)
        with self._rlocks_guard:
            rlock = self._rlocks.setdefault(name, threading.RLock())
        with rlock:
            if self._depth.get(name, 0) == 0:
                limit = time.monotonic() + (self.lease_wait_s if wait_s is None else wait_s)
                while not self.store.acquire_lease(name, self.owner, self.lease_ttl_s):
                    if time.monotonic() >= limit:
                        raise EngineError("DEPENDENCY_UNAVAILABLE", f"investigation {thread} is being handled by another worker")
                    time.sleep(0.02)
            self._depth[name] = self._depth.get(name, 0) + 1
            try:
                yield
            finally:
                self._depth[name] -= 1
                if self._depth[name] == 0:
                    self.store.release_lease(name, self.owner)

    # ------------------------------------------------------------------ public API
    def accept(self, req: c.InvestigationRequest) -> str:
        """Durably accept a request BEFORE any work: if the process dies now, recover_all still investigates it."""
        inc = req.incident
        thread = f"INV-{inc.incident_id}-{inc.incident_version}"
        self.store.inbox_put(thread, req.model_dump_json())
        return thread

    def investigate(self, req: c.InvestigationRequest) -> c.InvestigationResource:
        t0 = time.perf_counter()
        inc = req.incident
        thread = self.accept(req)
        with self._lease(thread):
            snap = self.graph.get_state(self.config(thread))
            try:
                if not snap.values:
                    # discoverable by recover_all/watchdog even if the process dies inside the very first node
                    self.store.project(thread, inc.incident_id, inc.incident_version, "evidence_received",
                                       req.constraints.deadline.isoformat())
                    try:
                        self.graph.invoke({"s": self._initial(req, thread)}, self.config(thread), durability="sync")
                    finally:
                        if self.graph.get_state(self.config(thread)).values:     # first checkpoint exists
                            self.store.inbox_done(thread)
                else:
                    self.store.inbox_done(thread)
                    self._continue(thread, snap)
            except LostRace:
                pass
        out = self.resource(thread)
        if not snap.values:   # first run of this thread: its wall time is the investigation latency (report 11.1)
            self._trace({"type": "investigation_timing", "incident_id": inc.incident_id, "thread": thread,
                         "seconds": round(time.perf_counter() - t0, 3), "state": out.state})
        return out

    def run(self, thread: str) -> c.InvestigationResource:
        """Continue an unfinished investigation from its last checkpoint (no-op if finished or waiting for a human)."""
        with self._lease(thread):
            snap = self.graph.get_state(self.config(thread))
            if not snap.values:
                raise EngineError("NOT_FOUND", f"no investigation {thread}")
            try:
                self._continue(thread, snap)
            except LostRace:
                pass
        return self.resource(thread)

    def _continue(self, thread: str, snap) -> bool:
        if snap.next and snap.values["s"]["step"] != "await":
            self.graph.invoke(None, self.config(thread), durability="sync")
            return True
        return False

    def _state(self, thread: str) -> dict | None:
        snap = self.graph.get_state(self.config(thread))
        return snap.values["s"] if snap.values else None

    def snapshot(self, thread: str) -> dict | None:
        """The full investigation state as stored in the LangGraph checkpoint (evidence, decisions, executions)."""
        return self._state(thread)

    def resource(self, thread: str) -> c.InvestigationResource:
        state = self._state(thread)
        if state is None:
            body = self.store.inbox_get(thread)
            if body is None:
                raise EngineError("NOT_FOUND", f"no investigation {thread}")
            # accepted (durable in the inbox), first checkpoint not written yet: it exists and is about to start
            req = c.InvestigationRequest.model_validate_json(body)
            return c.InvestigationResource(
                investigation_id=thread, incident_id=req.incident.incident_id,
                incident_version=req.incident.incident_version, state="evidence_received", checks_used=0,
                llm_calls_used=0, trace_id=f"T-{req.incident.incident_id}-{req.incident.incident_version}",
                updated_at=self.clock.now())
        status = self._status_of(state)
        req = self._req(state)
        proposal = c.Proposal.model_validate(state["proposal"]) if state["proposal"] else None
        return c.InvestigationResource(
            investigation_id=thread, incident_id=req.incident.incident_id,
            incident_version=req.incident.incident_version, state=status, checks_used=min(state["checks_used"], 3),
            llm_calls_used=state["llm_calls"], proposal=proposal,
            pending_approval_action_hashes=self._pending(state) if status == "awaiting_approval" else [],
            trace_id=f"T-{req.incident.incident_id}-{req.incident.incident_version}", updated_at=self.clock.now(),
            error=state["error"])

    # ------------------------------------------------------------------ state helpers
    def _initial(self, req: c.InvestigationRequest, thread: str) -> dict:
        return {"thread": thread, "step": "validate", "request": req.model_dump(mode="json"), "hyps": [],
                "evidence": {}, "evidence_ids": [], "contradiction_ids": [], "missing": [], "results": [],
                "checks_run": [], "used_checks": [], "failed_checks": [], "prior_outcomes": [], "pending_check": None,
                "checks_used": 0, "attempts": 0, "supported_checks": [], "sources": 0, "repeat_count": 0,
                "stop_reason": None, "retrieved": [], "cases": [], "llm_calls": 0, "degraded": False,
                "proposal": None, "decisions": {}, "context": None, "context_source": None, "context_gaps": [],
                "inventory": {}, "input_gaps": [], "data_gaps": [], "law_report": None, "law_screen": None,
                # until the law screen has run: an unscored (physics-only) case is capped from the start
                "lead_basis": "scored" if primary_of(req.incident).scored else "physics_unscored",
                "executed": {}, "resolved": {}, "error": None, "final": None,
                "incident_id": req.incident.incident_id, "incident_version": req.incident.incident_version,
                "deadline": req.constraints.deadline.isoformat(),
                "policy_version": self.policy["version"], "workflow_version": self.cfg.identity.workflow_version,
                "config_version": self.cfg.version, "reasoning_version": REASONING.version,
                "actions_version": ACTIONS.version}

    def _req(self, state: dict) -> c.InvestigationRequest:
        """The request as every step reads it. A verdict that names NO channel (the ML owner's detector leaves them
        empty) is investigated on every channel family the reasoning knows: a missing field rules nothing out. The
        model's attribution is never used to narrow them (report 7.3: it is model behaviour, not evidence)."""
        req = c.InvestigationRequest.model_validate(state["request"])
        if all(x.channels for x in (*req.incident.verdicts, *req.incident.leads)):
            return req
        every = sorted(set().union(*(REASONING.channel_sets[k] for k in REASONING.investigate_when_unnamed)))
        fill = lambda x: x if x.channels else x.model_copy(update={"channels": every})        # noqa: E731
        # a physics lead (contract 2.5.0) that names no channel gets the same default as a verdict that names none
        return req.model_copy(update={"incident": req.incident.model_copy(update={
            "verdicts": [fill(v) for v in req.incident.verdicts], "leads": [fill(x) for x in req.incident.leads]})})

    def _status_of(self, state: dict) -> str:
        return state["final"] if state["step"] == "done" else STEP_STATUS[state["step"]]

    def _project(self, s: dict) -> None:
        self.store.project(s["thread"], s["incident_id"], s["incident_version"], self._status_of(s), s["deadline"])

    def _trace(self, entry: dict) -> None:
        try:
            self.audit.append(entry)
        except AuditUnavailable:
            pass  # tracing never blocks reading; execution has its own stricter rule

    # ------------------------------------------------------------------ helpers over state
    def _hyps(self, state: dict) -> list[c.Hypothesis]:
        return [c.Hypothesis.model_validate(h) for h in state["hyps"]]

    def _set_hyps(self, state: dict, hyps, *, source: str | None = None, outcome: str | None = None,
                  evidence_id: str | None = None) -> None:
        """Store the causes; with `source`, also trace what this piece of evidence changed (the console streams it:
        every checkpoint says which causes it supported or ruled out, and on which evidence)."""
        name = lambda h: f"{h.kind}:{h.channel}" if h.channel else h.kind        # noqa: E731
        before = {name(c.Hypothesis.model_validate(h)): h["status"] for h in state.get("hyps") or []}
        state["hyps"] = [h.model_dump(mode="json") for h in hyps]
        if source is None:
            return
        after = {name(h): h.status for h in hyps}
        changed = lambda st: sorted(k for k, v in after.items() if v == st and before.get(k) != st)  # noqa: E731
        self._trace({"type": "hypotheses_updated", "incident_id": state["incident_id"], "source": source,
                     "outcome": outcome, "evidence_id": evidence_id, "supported": changed("supported"),
                     "eliminated": changed("eliminated"),
                     "still_open": sorted(k for k, v in after.items() if v != "eliminated")})

    def _records(self, state: dict) -> list[c.EvidenceRecord]:
        return [c.EvidenceRecord.model_validate(r) for r in state["evidence"].values()]

    def _ctx(self, state: dict, req: c.InvestigationRequest) -> CallContext:
        return CallContext(
            scope_token=req.scope_token, allowed_tools=[str(t) for t in req.constraints.allowed_tools],
            deadline=req.constraints.deadline, incident_id=req.incident.incident_id,
            incident_version=req.incident.incident_version,
            budget=Budget(max_checks=req.constraints.max_checks, max_attempts=self.cfg.investigation.max_attempts,
                          checks_used=state["checks_used"], attempts=state["attempts"]))

    @staticmethod
    def _sync(state: dict, ctx: CallContext) -> None:
        state["checks_used"], state["attempts"] = ctx.budget.checks_used, ctx.budget.attempts

    def attribution_of(self, thread: str) -> dict | None:
        st = self.snapshot(thread)
        return self._attribution(st) if st else None

    def _attribution(self, state: dict) -> dict | None:
        """The ML owner's attribution (embedded, else posted later): shown, never evidence."""
        p = primary_of(self._req(state).incident)
        v = p.verdict
        if v is None:             # a physics-only case: no detector ran, so there is no model attribution to show
            return None
        late = ((self.store.incident_get(v.incident_id) or {}).get("attributions") or {}).get(p.node_id)
        try:
            return pick_attribution(v, late=late, top=self.cfg.claims.top_attributions)
        except Exception:  # noqa: BLE001 - a broken attribution never stops an investigation
            return None

    def _inquiry(self, state: dict) -> Inquiry:
        return Inquiry(
            request=self._req(state), hyps=self._hyps(state), evidence_ids=list(state["evidence_ids"]),
            checks_run=[c.CheckSummary.model_validate(x) for x in state["checks_run"]],
            contradiction_ids=list(state["contradiction_ids"]), missing=list(state["missing"]),
            data_gaps=list(state.get("data_gaps", [])),
            attribution=self._attribution(state),
            results=[c.CheckResult.model_validate(x) for x in state["results"]], sources=state["sources"],
            repeat_count=state["repeat_count"], retrieved_case_ids=list(state["retrieved"]),
            stop_reason=state["stop_reason"], lead_basis=state.get("lead_basis", "scored"),
            model_disagrees=bool(state.get("model_disagrees")), model_confirmed=bool(state.get("model_confirmed")),
            belief=state.get("belief"), supported_answers=int(state.get("supported_answers", 0)),
            belief_prior=state.get("belief_prior"),
            simulations=[c.SimulationResult.model_validate(x) for x in state.get("simulations", [])],
            law_results=[c.LawResult.model_validate(x) for x in (state.get("law_report") or {}).get("results", [])],
            law_evidence_id=(state.get("law_report") or {}).get("evidence_id"),
            evidence_notes={eid: {"kind": r.get("kind"), "produced_by": r.get("produced_by"),
                                  "summary": r.get("summary") or {}} for eid, r in (state.get("evidence") or {}).items()})

    def _add_evidence(self, state: dict, rec: c.EvidenceRecord) -> None:
        state["evidence"][rec.evidence_id] = rec.model_dump(mode="json")
        if rec.evidence_id not in state["evidence_ids"]:
            state["evidence_ids"].append(rec.evidence_id)
        suspect = f"meter:{primary_of(self._req(state).incident).node_id}"
        state["sources"] = count_independent_sources(self._records(state), suspect_meter=suspect,
                                                     inferred_meters=state.get("inferred_meters", []))

    # ------------------------------------------------------------------ nodes
    def _llm_failed(self, exc: Exception) -> None:
        self._llm_health = {"ok": False, "last_error": f"{type(exc).__name__}: {exc}"[:300],
                            "at": self.clock.now().isoformat()}

    def _llm_succeeded(self) -> None:
        self._llm_health = {"ok": True, "last_error": "", "at": self.clock.now().isoformat()}

    def llm_health(self) -> dict:
        """{'ok', 'last_error', 'at', 'configured'}; 'configured' is False when the service runs without an LLM."""
        return {**self._llm_health, "configured": self.llm is not None}

    def _topology_changed(self, state: dict, req: c.InvestigationRequest) -> bool:
        """Re-read the snapshot from the SAME source it was pinned from (node context or grid context)."""
        pinned = state.get("topology_snapshot_id")
        node = primary_of(req.incident).node_id
        port = getattr(self.ports, "node_context", None)
        grid = getattr(self.ports, "grid", None)
        if not pinned:
            return False
        # the case's own token may have expired by the time a person decides (it lives deadline + extra): this read
        # gets a short token of its own, for this one node only
        inc = req.incident
        token = self.scope.issue(inc.incident_id, inc.incident_version, [node], inc.feeder_id,
                                 ttl_s=self.cfg.coordination.scope_ttl_extra_s)
        try:
            if state.get("context_source") == "node_context" and port is not None:
                ctx, _ = parse_node_context(port.get_node_context(node, token))
                current = ctx.topology_snapshot_id if ctx else None
            elif grid is not None:
                current = c.GridContext.model_validate(grid.get_grid(node, token)).topology_snapshot_id
            else:
                return False
        except Exception:  # noqa: BLE001 - cannot verify: the approval waits rather than acting on an unknown grid
            raise EngineError("DEPENDENCY_UNAVAILABLE", "grid service unavailable: cannot confirm the topology") from None
        if current is None:
            raise EngineError("DEPENDENCY_UNAVAILABLE", "node context without a snapshot: cannot confirm the topology")
        return current != pinned

    def stale_reason(self, thread: str) -> str | None:
        """Why a paused investigation can no longer be decided (resume would refuse it), or None: a pinned version
        changed during the pause, or the incident has a newer version."""
        state = self._state(thread)
        if state is None:
            return "missing"
        changed = self._pinned_changes(state)
        if changed:
            return f"{', '.join(changed)} changed during the pause"
        inc = self._req(state).incident
        if self.store.latest_version(inc.incident_id) != inc.incident_version:
            return "a newer incident version exists"
        return None

    def _pinned_changes(self, state: dict) -> list[str]:
        """Pinned versions that differ now from when the investigation started (old checkpoints lack the newer ones)."""
        now = {"policy": self.policy["version"], "workflow": self.cfg.identity.workflow_version,
               "config": self.cfg.version, "reasoning": REASONING.version, "actions": ACTIONS.version}
        return [k for k, v in now.items() if state.get(f"{k}_version", v) != v]

    # ---- optional LLM (never authoritative: it picks among candidates and words text that is then verified) ----
