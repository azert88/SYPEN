"""The investigation as an agent loop (sypen design 5.3): `investigate` runs ONE LLM turn per graph step and routes to
itself until the agent submits a proposal, so every turn is a checkpoint.

The tools the LLM calls are methods here (`tool_<name>`). The evidence ones reuse the engine's existing steps (law
screen, checks, simulation, retrieval), so every study-backed rule that moves a cause is applied exactly as before:
the LLM chooses what to look at and argues, it never sets a cause's status.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import timedelta

import energymind_contracts as c

from ..case.inquiry import primary_of, window_ref
from ..case.remaining import unfinished_checks
from ..case.planner import could_rule_out
from ..case.catalog import REASONING
from ..harness.case_file import CaseFile
from ..harness.loop import AgentLoop
from ..harness.spec import AgentSpec
from ..harness.tools import ToolEnv, ToolOutcome


@dataclass
class AgentRuntime:
    """What the engine needs to run the agent: the loop (LLM, tools, prompt) and its spec."""
    loop: AgentLoop
    spec: AgentSpec


def _ctx_summary(ctx: c.NodeContext, *, top_neighbours: int) -> dict:
    node = ctx.asset.asset_id
    own = next((m for m in ctx.meters if m.location.asset_id == node), None)
    boundary = ctx.boundary.meter_id if ctx.boundary else None
    chans = lambda m: [f"{ch.channel}/{ch.phase}" + (f" (computed from {'+'.join(ch.derived_from)})"  # noqa: E731
                                                     if ch.derived_from else "") for ch in m.channels]
    path = [{"branch": b.branch_id, "type": b.type, "r_ohm": b.r_ohm, "x_ohm": b.x_ohm, "length_km": b.length_km}
            for b in ctx.supply_path]
    neighbours = [{"asset_id": n.asset_id, "meter_id": n.meter_id, "relation": str(n.relation),
                   "phase": str(n.phase) if n.phase else None, "same_zone": n.same_zone,
                   "electrical_distance_ohm": n.electrical_distance_ohm, "r_common_ohm": n.r_common_ohm,
                   "independent": bool(n.has_independent_meter) and not n.inferred
                                  and (own is None or (n.meter_id != own.meter_id
                                       and (n.gateway_id is None or n.gateway_id != own.gateway_id))),
                   "has_pv": n.has_pv, "inferred": n.inferred}
                  for n in ctx.neighbours[:top_neighbours]]
    neighbours = [{k: v for k, v in n.items() if v not in (None, False, "")} for n in neighbours]
    path = [{k: v for k, v in b.items() if v is not None} for b in path]
    return {"node": node, "asset_type": str(ctx.asset.asset_type), "feeder": ctx.asset.feeder_id,
            "zone": ctx.asset.zone_id, "equipment_class": ctx.asset.equipment_class, "pv_kwp": ctx.asset.pv_kwp,
            "battery_kwh": ctx.asset.battery_kwh, "snapshot": ctx.topology_snapshot_id,
            "own_meter": {"meter_id": own.meter_id, "channels": chans(own), "cadence_s": own.cadence_s} if own else None,
            "boundary_meter": boundary, "supply_path": path, "neighbours": neighbours,
            "neighbours_total": len(ctx.neighbours), "zone_members": len(ctx.zone.asset_buses) if ctx.zone else 0}


class AgenticSteps:
    _agent_local = threading.local()

    # ------------------------------------------------------------------ the graph node
    def _scope_assets(self, state: dict, req: c.InvestigationRequest) -> set[str]:
        assets = set(req.incident.node_ids)
        if state.get("context"):
            ctx = c.NodeContext.model_validate(state["context"])
            assets |= {n.asset_id for n in ctx.neighbours if n.asset_id}
            if ctx.zone is not None:
                assets |= set(ctx.zone.asset_buses)
        return assets

    def _open_case(self, state: dict, req: c.InvestigationRequest) -> CaseFile:
        v = primary_of(req.incident)
        laws = (state.get("inventory") or {}).get("laws") or {}
        brief = {"node_id": v.node_id, "detector_label": v.label, "detector_confidence": v.confidence,
                 "suspect_channels": v.channels, "window": [v.start.isoformat(), v.end.isoformat()],
                 "other_nodes_in_incident": sorted(set(req.incident.node_ids) - {v.node_id}),
                 "opened_by": "physics" if not v.scored else "detector",
                 "context_source": state.get("context_source"), "context_gaps": state.get("context_gaps", [])[:8],
                 "laws_checkable": sorted(k for k, x in laws.items() if not x["missing"]),
                 "laws_not_checkable": {k: x["missing"][:3] for k, x in laws.items() if x["missing"]},
                 "verdict_missing": list(v.missing)[:8], "write_explanation_in": self.language}
        att = self._attribution(state)
        if att:
            brief["detector_top_features (model behaviour, not a cause)"] = att
        case = CaseFile(incident_id=req.incident.incident_id, brief=brief)
        asked = (self.store.incident_get(req.incident.incident_id) or {}).get("operator_questions") or []
        for q in asked:
            case.operator_questions.append(q["question"])
            prev = q.get("previous") or {}
            if prev.get("summary"):
                case.notes.append(f"Your conclusion on version {prev.get('version')}: {prev['summary']}"[:500])
        return case

    def ask(self, thread: str, question: str, operator_id: str) -> c.InvestigationRequest:
        """An operator's question to the agent: a new incident version whose case file starts with the question and
        the previous conclusion; the old version is superseded (an approval is bound to its version). Returns the new
        request; the caller investigates it."""
        from .common import EngineError
        state = self._state(thread)
        if state is None:
            raise EngineError("NOT_FOUND", f"no investigation {thread}")
        status = self._status_of(state)
        if status not in ("awaiting_approval", "closed", "unresolved"):
            raise EngineError("PRECONDITION_FAILED", f"investigation is {status}: ask once the agent has concluded")
        if self.coordinator is None:
            raise EngineError("DEPENDENCY_UNAVAILABLE", "questions need the incident coordinator")
        req = self._req(state)
        draft = state.get("agent_draft") or state.get("agent_draft_rejected") or {}
        previous = {"version": req.incident.incident_version, "summary": draft.get("summary"),
                    "recommendation": state.get("agent_recommendation")}
        self._trace({"type": "operator_question", "incident_id": req.incident.incident_id, "investigation_id": thread,
                     "operator_id": operator_id, "question": question[:500]})
        remaining = max(0, req.constraints.max_checks - state["checks_used"])
        newer = self.coordinator.add_question(req.incident.incident_id, question, previous, remaining_checks=remaining)
        if status == "awaiting_approval":
            self._supersede(thread, f"superseded by version {newer.incident.incident_version}: operator question")
        return newer

    def trace_of(self, thread: str) -> dict:
        """What the operator page shows of the agent: every turn (reasoning, tool, arguments, result, evidence id)."""
        from .common import EngineError
        state = self._state(thread)
        if state is None:
            raise EngineError("NOT_FOUND", f"no investigation {thread}")
        case = state.get("case_file") or {}
        return {"investigation_id": thread, "state": self._status_of(state), "turns": case.get("turns", []),
                "steps": case.get("steps", 0), "tokens": case.get("tokens_used", 0),
                "operator_questions": case.get("operator_questions", []), "notes": case.get("notes", []),
                "recommendation": state.get("agent_recommendation"), "draft": state.get("agent_draft"),
                "claim_checks": state.get("claim_checks", []),
                "agent_unavailable": state.get("agent_unavailable"), "error": state.get("error"),
                "agent": {"model": self.agent.spec.model if self.agent else None,
                          "spec": self.agent.spec.name if self.agent else None}}

    def _agent_stop_reason(self, state: dict, req: c.InvestigationRequest) -> str | None:
        """Why the investigation stopped short, for the proposal: the same rule the planner used (deadline, tool
        failures, diagnostics spent while a check could still rule a cause out), now applied after the agent."""
        v = primary_of(req.incident)
        left = (req.constraints.deadline - self.clock.now()).total_seconds()
        remaining = req.constraints.max_checks - state["checks_used"]
        finish = self.agent.spec.finish_reserve_s if self.agent else 0.0     # the agent was told to conclude
        forced = ("deadline" if left < self.cfg.investigation.reserve_s + finish
                  else "tool_failure" if state["attempts"] >= self.cfg.investigation.max_attempts
                  else "budget_exhausted" if remaining <= 0 else None)
        if forced == "budget_exhausted" and state["failed_checks"]:
            forced = "tool_failure"
        if forced and (forced != "budget_exhausted" or could_rule_out(
                self._hyps(state), state["supported_checks"], set(state["used_checks"]), channels=v.channels,
                prior_outcomes=state["prior_outcomes"])):
            return forced
        return None

    def _not_finished(self, state: dict, req: c.InvestigationRequest, case: CaseFile, left_s: float) -> bool:
        """Design 5.3: the agent submitted while a check it has could still rule out an open cause: return the
        submission once, naming those checks. Never on its last turn, never without budget."""
        v = primary_of(req.incident)
        spec = self.agent.spec
        todo = unfinished_checks(
            self._hyps(state), state["supported_checks"], used=set(state["used_checks"]), channels=v.channels,
            checks_left=req.constraints.max_checks - state["checks_used"], nudges_used=case.unfinished_nudges,
            nudges_allowed=self.cfg.investigation.unfinished_nudges,
            last_turn=case.steps >= spec.max_turns - 1 or left_s < spec.finish_reserve_s,
            prior_outcomes=state["prior_outcomes"])
        if not todo:
            return False
        if state.get("belief"):          # the check expected to tell the most first (design 2026-11-28)
            from ..case.belief import best_checks
            ranked = [k for k, _ in best_checks(state["belief"], todo, state.get("case_channel"),
                                                alpha=self.cfg.investigation.belief_alpha)]
            todo = ranked + [k for k in todo if k not in ranked]
        case.unfinished_nudges += 1
        still = [f"{h.kind}:{h.channel}" if h.channel else h.kind for h in self._hyps(state) if h.status != "eliminated"]
        case.nudge = (f"Not finished yet: {', '.join(todo)} could still rule out one of the open causes "
                      f"({', '.join(still)}). Run the one that separates them best, then submit again. If you judge "
                      "none of them relevant here, submit again and say why in your summary.")
        self._trace({"type": "agent_not_finished", "incident_id": req.incident.incident_id, "checks": todo,
                     "open": still})
        return True

    def agent_budget(self) -> dict:
        """The agent's model and its live LLM budget (the platform's header)."""
        if self.agent is None:
            return {"model": None, "spec": None}
        lim = getattr(self.agent.loop.llm, "limiter", None)
        return {"model": self.agent.spec.model, "spec": self.agent.spec.name,
                **(lim.snapshot() if lim is not None else {})}

    def agent_state(self) -> dict | None:
        """The investigation state while an agent turn runs on this thread (None otherwise)."""
        return getattr(self._agent_local, "state", None)

    def _n_investigate(self, state: dict) -> None:
        req = self._req(state)
        if self.agent is None:
            state["agent_unavailable"] = "no agent configured: set GROQ_API_KEY and the llm block of agent.yaml"
            state["stop_reason"] = state.get("stop_reason") or "tool_failure"
            state["step"] = "propose"
            return
        case = CaseFile.model_validate(state["case_file"]) if state.get("case_file") else self._open_case(state, req)
        state["max_checks"] = req.constraints.max_checks
        left = (req.constraints.deadline - self.clock.now()).total_seconds() - self.cfg.investigation.reserve_s
        env = ToolEnv(engine=self, state=state, scope_assets=self._scope_assets(state, req))
        from ..llm.explainer import must_mention
        state["must_mention"] = must_mention(self._inquiry(state))     # what the claim check will require
        self._agent_local.state = state
        try:
            # earliest deadline first: concurrent investigations share one tokens-per-minute budget, and the one
            # closest to its deadline gets the next LLM turn (the limiter serves lower priority values first)
            r = self.agent.loop.step(case, env, deadline=time.monotonic() + max(0.0, left),
                                     priority=int(req.constraints.deadline.timestamp()))
        finally:
            self._agent_local.state = None
        state["case_file"] = case.model_dump(mode="json")
        state["llm_calls"] = case.steps
        if not r.done:
            state["step"] = "investigate"
            return
        if r.proposal_draft is not None and self._not_finished(state, req, case, left):
            state["case_file"] = case.model_dump(mode="json")
            state["step"] = "investigate"
            return
        if r.proposal_draft is not None:
            state["agent_draft"] = r.proposal_draft
        else:
            state["agent_unavailable"] = r.unavailable_reason
        state["stop_reason"] = state.get("stop_reason") or self._agent_stop_reason(state, req)
        self._trace({"type": "agent_finished", "incident_id": req.incident.incident_id, "turns": case.steps,
                     "tokens": case.tokens_used, "submitted": r.proposal_draft is not None,
                     "unavailable": (r.unavailable_reason or "")[:300]})
        state["step"] = "propose"

    # ------------------------------------------------------------------ tools (called by the registry)
    def _keep_step(self, state: dict, fn) -> None:
        """The reused steps set state['step'] for the old chain; inside a tool the agent decides what is next."""
        step = state["step"]
        try:
            fn()
        finally:
            state["step"] = step

    def tool_get_node_context(self, state: dict, args) -> ToolOutcome:
        req = self._req(state)
        v = primary_of(req.incident)
        top = self.cfg.laws.min_neighbours * 3
        if args.node_id == v.node_id:
            if not state.get("context"):
                return ToolOutcome(ok=False, error="no context for the node")
            ctx = c.NodeContext.model_validate(state["context"])
            return ToolOutcome(ok=True, summary={**_ctx_summary(ctx, top_neighbours=top),
                                                 "source": state.get("context_source"),
                                                 "gaps": state.get("context_gaps", [])[:8],
                                                 "checks_supported": state.get("supported_checks", [])})
        port = getattr(self.ports, "node_context", None)
        if port is None:
            return ToolOutcome(ok=False, error="graph context service not configured")
        from ..case.context_intake import parse_node_context
        ctx, gaps = parse_node_context(port.get_node_context(args.node_id, req.scope_token,
                                                             snapshot=state.get("topology_snapshot_id")))
        if ctx is None:
            return ToolOutcome(ok=False, error=f"context of {args.node_id} unusable: {'; '.join(gaps[:3])}")
        return ToolOutcome(ok=True, summary={**_ctx_summary(ctx, top_neighbours=top), "gaps": gaps[:8]})

    def tool_explore_grid(self, state: dict, args) -> ToolOutcome:
        port = getattr(self.ports, "graph_explore", None)
        if port is None:
            return ToolOutcome(ok=False, error="grid graph explorer not configured")
        req = self._req(state)
        out = port.explore(args.node_id, args.relation, args.depth, req.scope_token)
        return ToolOutcome(ok=True, summary=out)

    def tool_get_measurements(self, state: dict, args) -> ToolOutcome:
        port = getattr(self.ports, "measurements", None)
        if port is None:
            return ToolOutcome(ok=False, error="measurement store not configured")
        req = self._req(state)
        v = primary_of(req.incident)
        span = v.end - v.start
        start, end = {"incident": (v.start, v.end), "hour_before": (v.start - timedelta(hours=1), v.start),
                      "day_before": (v.start - timedelta(days=1), v.end - timedelta(days=1))}[args.window]
        if end <= start:
            end = start + span
        channels = list(dict.fromkeys(ch.split("/", 1)[0].strip().lower() for ch in args.channels))   # 'v/L1' -> 'v'
        batch = port.measurements(c.MeasurementQuery(meter_ids=[f"meter:{n}" for n in args.node_ids],
                                                     channels=channels, start=start, end=end,
                                                     scope_token=req.scope_token))
        out: dict = {"window": [start.isoformat(), end.isoformat()], "series": {}}
        for s in batch.series:
            out["series"][f"{s.meter_id}/{s.channel}/{s.phase}"] = [x for x in s.values if x is not None]
        if batch.unavailable:
            out["unavailable"] = list(batch.unavailable)[:10]
        return ToolOutcome(ok=True, summary=out)

    def tool_evaluate_laws(self, state: dict, args) -> ToolOutcome:
        if state.get("law_screen") is None:
            self._keep_step(state, lambda: self._n_law_screen(state))
        screen = state.get("law_screen") or {}
        rep = state.get("law_report")
        if rep is None:
            return ToolOutcome(ok=False, error=f"law screen {screen.get('status', 'not run')}: "
                                               f"{screen.get('reason', '')}"[:300])
        wanted = set(args.laws)
        laws = {}
        for x in rep["results"]:
            if wanted and x["law_id"] not in wanted:
                continue
            row = {"status": x["status"]}
            for k in ("observed", "expected", "tolerance", "statistic"):
                if x.get(k) is not None:
                    row[k] = x[k]
            if x["status"] == "not_applicable":
                row["missing"] = (x.get("missing") or [])[:3]
            if x.get("fallback"):
                row["fallback"] = x["fallback"]
            laws[x["law_id"]] = row
        return ToolOutcome(ok=True, evidence_id=rep["evidence_id"],
                           summary={"laws": laws, "violated": screen.get("violated"), "verified": screen.get("verified"),
                                    "symptoms": [s.get("kind") for s in rep.get("symptoms", [])][:5],
                                    "already_evaluated": "once per investigation"})

    def _hyp_changes(self, before: list[dict], after: list[dict]) -> dict:
        b = {f"{h['kind']}:{h.get('channel') or ''}": h["status"] for h in before}
        return {k.rstrip(":"): st for h in after if b.get(k := f"{h['kind']}:{h.get('channel') or ''}") != (st := h["status"])}

    def tool_run_check(self, state: dict, args) -> ToolOutcome:
        if args.check_id not in state.get("supported_checks", []):
            return ToolOutcome(ok=False, error=f"{args.check_id} is not supported for this node; supported: "
                                               f"{', '.join(state.get('supported_checks', []))}")
        if args.check_id in state.get("used_checks", []):
            return ToolOutcome(ok=False, error=f"{args.check_id} already ran in this investigation")
        primary = primary_of(self._req(state).incident).node_id
        if args.node_id != primary:
            return ToolOutcome(ok=False, error=f"checks run on the investigated node {primary}; "
                                               "neighbours are compared inside the check")
        before = list(state["hyps"])
        n = len(state["results"])
        state["pending_check"] = args.check_id
        self._keep_step(state, lambda: self._n_act(state))
        if len(state["results"]) == n:
            return ToolOutcome(ok=False, error=f"{args.check_id} failed or was refused (budget or deadline)")
        res = state["results"][-1]
        return ToolOutcome(ok=True, evidence_id=res["evidence_id"],
                           summary={"check": args.check_id, "outcome": res["outcome"],
                                    "supported": res["check"]["supported"], "statistic": res.get("statistic"),
                                    "why": res["check"].get("note") or None,
                                    "causes_changed": self._hyp_changes(before, state["hyps"])})

    def tool_simulate_hypothesis(self, state: dict, args) -> ToolOutcome:
        if state.get("sim_attempted"):
            return ToolOutcome(ok=False, error="one simulation per investigation, already used")
        spec = (REASONING.simulation.get("templates") or {}).get(args.hypothesis)
        if spec is None:
            return ToolOutcome(ok=False, error=f"no simulation template for {args.hypothesis}; available: "
                                               f"{', '.join(REASONING.simulation.get('templates') or {})}")
        if getattr(self.ports, "simulation", None) is None:
            return ToolOutcome(ok=False, error="simulation service not configured")
        before = list(state["hyps"])
        req = self._req(state)
        state["pending_sim"] = {"template": spec["template"], "hypothesis": args.hypothesis}
        self._keep_step(state, lambda: self._n_simulate(state, req, primary_of(req.incident)))
        sims = state.get("simulations") or []
        if not sims:
            return ToolOutcome(ok=False, error="simulation failed or was refused")
        s = sims[-1]
        return ToolOutcome(ok=True, evidence_id=s["evidence_id"],
                           summary={"hypothesis": args.hypothesis, "solver": s.get("solver_status"),
                                    "fit_residual": s.get("fit_residual"),
                                    "causes_changed": self._hyp_changes(before, state["hyps"])})

    def tool_search_cases(self, state: dict, args) -> ToolOutcome:
        if getattr(self.ports, "retrieval", None) is None:
            return ToolOutcome(ok=False, error="case index not configured")
        state["case_query_text"] = args.query
        self._keep_step(state, lambda: self._n_retrieve(state))
        state["retrieval_attempted"] = True
        hits = [{"case_id": h["case_id"], "summary": (h.get("summary") or "")[:200], "score": h.get("score"),
                 "outcome": h.get("verified_cause") or h.get("outcome")} for h in state.get("cases", [])]
        return ToolOutcome(ok=True, summary={"cases": hits, "note": "hints from reviewed cases, never proof"})

    def tool_get_explanation(self, state: dict, args) -> ToolOutcome:
        att = self._attribution(state)
        if not att:
            return ToolOutcome(ok=False, error="no detector attribution for this verdict")
        return ToolOutcome(ok=True, summary={"attribution": att, "caution": "model behaviour, not a physical cause"})

    def tool_note(self, state: dict, args) -> ToolOutcome:
        return ToolOutcome(ok=True, summary={"noted": True})
