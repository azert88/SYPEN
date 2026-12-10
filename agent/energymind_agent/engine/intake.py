"""Graph steps that take the input in: validate, context, assess (what the context lets us check)."""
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
from energymind_contracts import kind_of
from ..case.catalog import base_channel
from ..case.belief import prior
from ..case.catalog import CHECKS, LAWS, base_channel
from ..infra.checkpointing import make_checkpointer
from ..infra.clock import Clock
from ..infra.gateway import Budget, CallContext, Ports, ToolGateway
from ..case.hypotheses import (apply_physics_evidence, apply_symptoms, count_independent_sources, ensure_rival_families,
                          equipment_causes, from_strings, open_families, update_hypotheses)
from ..case.attribution import pick_attribution
from ..case.inquiry import Inquiry, Primary, primary_of, verdict_hash, window_ref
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
from ..infra.events import envelope
from ..case.proposal_builder import NoSafeAction, build_proposal, fallback_proposal
from ..infra.runtime_config import RuntimeConfig, default_config
from ..coordination.scope import HmacScope
from ..infra.store import Store


from .common import (ACTIVE, ALL_CRASH_POINTS, GRAPH_NODES, NODES, STEP_STATUS, _EXEC_LOCKS, _EXEC_LOCKS_GUARD, EngineError,
                     GraphState, LostRace, SimulatedCrash, _lock_for, lease_name)


class IntakeSteps:
    def _n_validate(self, state: dict) -> None:
        req = self._req(state)
        inc, v = req.incident, primary_of(req.incident)
        latest = self.store.register_version(inc.incident_id, inc.incident_version)
        if latest > inc.incident_version:
            state.update(final="superseded", step="done", error=f"superseded by version {latest}")
            return
        if not all(self.scope.check(req.scope_token, n) for n in inc.node_ids):
            state.update(final="rejected_input", step="done", error="scope token invalid or does not cover the incident")
            self._trace({"type": "input_rejected", "incident_id": inc.incident_id, "reason": "scope"})
            return
        ctx = self._ctx(state, req)
        got = self.gateway.call(c.ToolName.GET_ASSET_CONTEXT, c.AssetContextRequest(
            asset_id=v.node_id, topology_snapshot_id=inc.topology_snapshot_id, scope_token=req.scope_token), ctx=ctx)
        if got.status == "ok":
            state["supported_checks"] = list(got.value.supported_checks)
        else:
            state["supported_checks"], state["degraded"] = [], True
        # the watch's own law report, when the store holds it for exactly this node and window (the same match the law
        # screen uses): not asked of the evidence service, and declared here so it stays the case's evidence even when
        # the screen is skipped
        held = self._lead_report(req, v)
        wanted = [e for e in dict.fromkeys([*v.evidence_ids, *inc.feeder_evidence_ids])
                  if not (held and e == held.evidence_id)][:20]
        records: list[c.EvidenceRecord] = []
        if wanted:
            ev = self.gateway.call(c.ToolName.GET_EVIDENCE, c.EvidenceRequest(
                evidence_ids=wanted, scope_token=req.scope_token), ctx=ctx)
            if ev.status == "ok":
                records = list(ev.value)
            elif not (ev.status == "error" and "404" in ev.error and not set(wanted) & set(inc.feeder_evidence_ids)):
                # (live walk 2026-11-28) a 404 for the detector's own evidence (declared below) is not a failure;
                # evidence the feeder should hold, or the service down, is
                state["degraded"] = True
        have = {r.evidence_id for r in records}
        # the detector's own evidence is always declared, with only its own meter as lineage; a physics-only case
        # has no detector run to declare (its law evidence is fetched above)
        for eid in ((v.evidence_ids or [f"E-{inc.incident_id}-v{inc.incident_version}"]) if v.verdict else []):
            if eid not in have:
                records.append(c.EvidenceRecord(
                    evidence_id=eid, kind="model_run",
                    produced_by=v.verdict.model_run_id or v.verdict.model_version or "detector",
                    source_lineage=[f"meter:{v.node_id}", f"window:{window_ref(v)}"], window_id=window_ref(v),
                    content_hash=verdict_hash(v),
                    created_at=self.clock.now()))
        if held is not None:
            records.append(c.EvidenceRecord(
                evidence_id=held.evidence_id, kind="physics_check", produced_by="law-engine",
                source_lineage=[f"meter:{v.node_id}", f"window:{window_ref(v)}"], window_id=window_ref(v),
                content_hash=c.sha256_of(held), created_at=self.clock.now(),
                summary={x.law_id: x.status for x in held.results}))
        for r in records:
            self._add_evidence(state, r)
        per_phase = any(ch.rsplit("_", 1)[-1] in ("l1", "l2", "l3") for ch in v.channels)
        hyps = from_strings(ensure_rival_families(list(v.verdict.hypotheses) if v.verdict else [], v.channels,
                                                  per_phase=per_phase))
        self._set_hyps(state, hyps)
        # design 5.3: the detector's suspected fault is a lead for the agent (shown in its case file), never evidence
        state["model_suspect"] = kind_of(v.verdict.hypotheses[0]) if v.verdict and v.verdict.hypotheses else None
        state["model_confidence"] = v.verdict.confidence if v.verdict else None
        # design 2026-11-28: the weighing starts from the detector's own per-cause probabilities (uniform without them)
        state["case_channel"] = base_channel((v.channels or ["p"])[0])
        state["supported_answers"] = 0
        state["belief"] = prior(hyps, (v.verdict.window or {}).get("cause_probs") if v.verdict else None,
                                floor=self.cfg.investigation.belief_prior_floor)
        state["belief_prior"] = dict(state["belief"])
        self._trace_belief(state, inc.incident_id, "detector", "start")
        # (the verdict's own physics checks are applied in `assess`, once the context says whether their channels
        # are measured or computed) the source is what opened the case; no confidence is logged when none was given
        self._trace({"type": "hypotheses_initial", "incident_id": req.incident.incident_id,
                     "source": "verdict" if v.verdict else "physics", "label": v.label, **self._scored(v),
                     "causes": [f"{h.kind}:{h.channel}" if h.channel else h.kind for h in hyps]})
        state["missing"] = list(v.missing)
        state["repeat_count"] = self.repeat_counter(v.node_id, v.channels)
        stored = self.store.incident_get(inc.incident_id) or {}
        state["input_gaps"] = [g for n in inc.node_ids for g in (stored.get("input_gaps") or {}).get(n, [])]
        if state["input_gaps"]:
            self._trace({"type": "input_salvaged", "incident_id": inc.incident_id, "gaps": state["input_gaps"][:20]})
        self._sync(state, ctx)
        state["step"] = "context"

    @staticmethod
    def _scored(v: Primary) -> dict:
        """The confidence for a trace entry, only when the detector gave one."""
        return {"confidence": v.confidence} if v.scored else {}

    def _n_context(self, state: dict) -> None:
        """The node's context, best source first: NodeContext (2.2.0) -> GridContext (2.1.0) -> the verdict alone.
        Whatever arrives is parsed part by part; what is dropped is recorded (plan 2026-11-10 section 2)."""
        req = self._req(state)
        v = primary_of(req.incident)
        gaps: list[str] = []
        ctx, source = None, None
        port = getattr(self.ports, "node_context", None)
        if port is not None:
            try:
                raw = port.get_node_context(v.node_id, req.scope_token, snapshot=req.incident.topology_snapshot_id)
                ctx, more = parse_node_context(raw)
                gaps += more
                source = "node_context" if ctx is not None else None
            except Exception as exc:  # noqa: BLE001 - the graph may be down; the investigation goes on
                gaps.append(f"node context unavailable ({type(exc).__name__})")
        if ctx is None:
            g = self._grid_context(state, req, v)
            if g is not None:
                ctx, source = from_grid_context(g), "grid_context"
        if ctx is None:
            ctx, source = from_verdict(v), "verdict_only"
            state["degraded"] = True
        state["context"], state["context_source"], state["context_gaps"] = ctx.model_dump(mode="json"), source, gaps
        if ctx.topology_snapshot_id:
            state["topology_snapshot_id"] = ctx.topology_snapshot_id
        state["equipment_class"] = ctx.asset.equipment_class or state.get("equipment_class", "")
        state["inferred_meters"] = sorted({n.meter_id for n in ctx.neighbours if n.inferred and n.meter_id})
        suspect = f"meter:{v.node_id}"
        state["sources"] = count_independent_sources(self._records(state), suspect_meter=suspect,
                                                     inferred_meters=state["inferred_meters"])
        self._trace({"type": "context", "incident_id": req.incident.incident_id, "source": source,
                     "snapshot": ctx.topology_snapshot_id, "gaps": gaps[:20]})
        state["step"] = "assess"

    @staticmethod
    def _computed_relation(ctx: c.NodeContext, check_id: str) -> str | None:
        """Why a verdict relation is not evidence on this meter (a channel computed from the others), else None."""
        base = check_id.rsplit("_", 1)[0] if check_id.rsplit("_", 1)[-1] in ("l1", "l2", "l3") else check_id
        chans = REASONING.verdict_relations.get(base)
        meter = next((m for m in ctx.meters if m.location.asset_id == ctx.asset.asset_id), None)
        if not chans or meter is None:
            return None
        derived = sorted({ch.channel for ch in meter.channels
                          if ch.channel in chans and ch.derived_from and set(ch.derived_from) <= chans})
        return f"{', '.join(derived)} computed from the other channels of the relation" if derived else None

    def _n_assess(self, state: dict) -> None:
        """What can be checked with what arrived: every physical law, applicable or not and why (shared catalogue)."""
        ctx = c.NodeContext.model_validate(state["context"])
        req = self._req(state)
        v = primary_of(req.incident)
        context_gaps = list(state["context_gaps"])        # what the graph could not give (before verdict notes)
        usable = []
        for ch in v.physics_checks:
            ignored = self._computed_relation(ctx, ch.check_id)
            if ignored:
                state["context_gaps"].append(f"verdict physics check {ch.check_id} ignored: {ignored}")
            else:
                usable.append(ch)
        # a physics-only case may have no evidence id at all (its law report is not in the evidence service)
        first = next(iter(v.evidence_ids or state["evidence_ids"]), None)
        if first is not None:
            self._set_hyps(state, apply_physics_evidence(self._hyps(state), usable, first, v.channels),
                           source="verdict physics relations", outcome=", ".join(
                               f"{ch.check_id} {'held' if ch.passed else 'violated'}" for ch in usable if ch.supported)
                           or "none evaluated", evidence_id=first)
        own = next((m for m in ctx.meters if m.location.asset_id == ctx.asset.asset_id), None)
        # the channels as the detector named them, before `_req` fills in the empty ones
        declared = primary_of(c.InvestigationRequest.model_validate(state["request"]).incident).channels
        named = {base_channel(x) for x in declared}
        sets = REASONING.channel_sets
        shows = set().union(*(sets.get(k, frozenset()) for k in ("power", "battery", "pv")))
        # the customer's equipment shows on power, battery and PV channels: a voltage-only verdict is not about it
        node_chans = [ch.channel for ch in (own.channels if own else [])] if (not named or named & shows) else []
        hyps, added = equipment_causes(self._hyps(state), node_chans)
        if added:      # the node has this equipment (its meter reports it): its own faults are possible causes
            self._set_hyps(state, hyps)
            self._trace({"type": "hypotheses_initial", "incident_id": req.incident.incident_id, "source": "equipment",
                         "label": v.label, **self._scored(v), "causes": added})
        laws = law_requirements(ctx, min_neighbours=self.cfg.laws.min_neighbours)
        state["inventory"] = {
            "context_source": state["context_source"],
            "laws": {law: {"missing": missing, "fallback": fb} for law, (missing, fb) in laws.items()},
            "parts": {"meters": len(ctx.meters), "neighbours": len(ctx.neighbours), "boundary": ctx.boundary is not None,
                      "supply_path": len(ctx.supply_path), "zone": ctx.zone is not None}}
        # the proposal names the data that would let it check more: each law it could not check and what that law
        # needs, and every context gap (plan section 2.7: every gap appears in the proposal's `missing`)
        # kept apart from `missing` (data requests): never the recommended next check, and the explanation already shows
        # them in its law table
        unnamed = [] if declared else [
            "verdict: no channel named by the detector, so every channel family is investigated"]
        state["data_gaps"] = list(dict.fromkeys(
            unnamed + [f"{law}: {', '.join(m)}" for law, (m, _) in sorted(laws.items()) if m] + context_gaps))
        self._footprint(state, req, ctx)
        self._trace({"type": "inventory", "incident_id": req.incident.incident_id,
                     "applicable": sorted(k for k, x in laws.items() if not x[0])})
        state["step"] = "investigate"

    def _footprint(self, state: dict, req: c.InvestigationRequest, ctx: c.NodeContext) -> None:
        """How many houses of the node's zone alarm in this incident: supports causes, never rules one out, never a
        source (other houses' detections, not measurements; lineage holds node ids, not meters)."""
        node = primary_of(req.incident).node_id
        members = set(ctx.boundary.zone_members) if ctx.boundary and ctx.boundary.zone_members else \
            ({n.asset_id for n in ctx.neighbours} | {node} if ctx.neighbours else set())
        if members <= {node}:                                # nobody else to compare with
            state["data_gaps"].append("footprint: the node's zone or neighbours (to see who else alarms)")
            return
        alarming = set(req.incident.node_ids) & members
        share = len(alarming) / len(members)
        outcome = ("footprint_single" if alarming <= {node} else
                   "footprint_zone" if share >= self.cfg.footprint.zone_share else "footprint_several")
        eid = f"E-FP-{req.incident.incident_id}-v{req.incident.incident_version}"
        self._add_evidence(state, c.EvidenceRecord(
            evidence_id=eid, kind="feeder_check", produced_by="footprint",
            source_lineage=[f"node:{n}" for n in sorted(alarming)] or [f"node:{node}"],
            content_hash=c.sha256_of({"alarming": sorted(alarming), "members": sorted(members)}),
            created_at=self.clock.now(), summary={"outcome": outcome, "alarming": len(alarming),
                                                  "members": len(members)}))
        kinds = REASONING.footprint.get(outcome, frozenset())
        hyps = [h.model_copy(update={"status": "supported", "supporting_evidence_ids": [*h.supporting_evidence_ids, eid]})
                if h.kind in kinds and h.status != "eliminated" else h for h in self._hyps(state)]
        state["footprint"] = outcome
        self._set_hyps(state, hyps, source="footprint", evidence_id=eid,
                       outcome=f"{outcome}: {len(alarming)} of {len(members)} houses of the zone alarm")

    def _grid_context(self, state: dict, req: c.InvestigationRequest, v: Primary) -> c.GridContext | None:
        """The grid around the suspect from the 2.1.0 GridContext: the fallback when no NodeContext is usable."""
        grid = getattr(self.ports, "grid", None)
        if grid is None:
            return None
        try:
            return c.GridContext.model_validate(grid.get_grid(v.node_id, req.scope_token))
        except Exception as exc:  # noqa: BLE001 - without it the investigation goes on, flagged as degraded
            state["degraded"] = True
            self._trace({"type": "grid_context_unavailable", "incident_id": req.incident.incident_id,
                         "error": f"{type(exc).__name__}"[:100]})
            return None

