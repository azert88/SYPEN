"""Graph steps that gather evidence: the law screen, the planner, checks, simulation, retrieval, and the optional LLM helpers."""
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
from ..case.lead import apply_lead_result
from ..case.belief import restrict, update
from ..infra.checkpointing import make_checkpointer
from ..infra.clock import Clock
from ..infra.gateway import Budget, CallContext, Ports, ToolGateway
from ..case.hypotheses import (apply_physics_evidence, apply_symptoms, count_independent_sources, ensure_rival_families,
                          equipment_causes, from_strings, open_families, update_hypotheses)
from ..case.attribution import pick_attribution
from ..case.inquiry import Inquiry, Primary, derived_window_ref, own_physics_lead, primary_of, verdict_hash, window_ref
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


class InvestigationSteps:
    def _lead_report(self, req: c.InvestigationRequest, v: Primary) -> c.LawReport | None:
        """The report the physics watch already computed for exactly this node and window, when the store has it:
        the law engine is then not called a second time on the same data."""
        lead = next((x for x in req.incident.leads if x.origin == "physics" and x.law_evidence_id
                     and x.node_id == v.node_id and x.start == v.start and x.end == v.end), None)
        if lead is None:
            return None
        try:
            raw = self.store.evidence_get(lead.law_evidence_id)
            rep = c.LawReport.model_validate(raw) if raw is not None else None
        except ValueError:            # an unreadable stored report is as good as none: the tool runs as today
            return None
        if rep is None or rep.asset_id != v.node_id or rep.evidence_id != lead.law_evidence_id:
            return None                 # a record that is not the lead's own (another node, another evidence id)
        # the report must cover THIS window: a lead merged over several windows keeps only its newest report, which
        # says nothing about the first part of the span (the law engine writes `window:{id}` into the lineage)
        covered = {window_ref(v), derived_window_ref(v.node_id, v.start, v.end)}
        return rep if any(f"window:{w}" in rep.source_lineage for w in covered) else None

    @staticmethod
    def _lead_basis(req: c.InvestigationRequest, v: Primary, screen: dict) -> str:
        """Why this case may act: `physics_unscored` (no detector score), `model_only` (the detector alone suspects
        this house, no physics lead is on it, and the law screen, which ran, found no violated law), else `scored`.
        Decided per investigated house (spec 5.4): another house's physics lead does not lift the cap. The policy
        caps the first two."""
        if not v.scored:
            return "physics_unscored"
        if own_physics_lead(req.incident, v.node_id) is None and screen.get("status") == "ok" and screen.get("violated") == 0:
            return "model_only"     # (model_confirmed, once the suspect's check confirmed it: see _basis_kept)
        return "scored"

    def _check_start(self, v: Primary):
        """A check spans the alarm's own window, or `check_window_steps` data steps when that is shorter, ending where
        the alarm ends: the checks need several samples and were calibrated on 3 to 12 steps (live walk and final
        review 2026-11-28). The step is the readings' (config), never the window's own length."""
        from datetime import timedelta
        cfg = self.cfg.investigation
        return min(v.start, v.end - timedelta(minutes=cfg.check_window_steps * cfg.data_step_minutes))

    def _weigh(self, state: dict, incident_id: str | None, source: str, outcome: str, supported: bool, *,
               trace: bool = True, hyps=None) -> None:
        """Hard rules first (restrict to the causes still alive), then the measured likelihood of this answer."""
        if not state.get("belief"):
            return
        cfg = self.cfg.investigation
        b = restrict(state["belief"], hyps if hyps is not None else self._hyps(state))
        state["belief"] = update(b, source, outcome, state.get("case_channel"), alpha=cfg.belief_alpha)
        state["supported_answers"] = state.get("supported_answers", 0) + int(bool(supported))
        if trace and incident_id:
            self._trace_belief(state, incident_id, source, outcome)

    def _trace_belief(self, state: dict, incident_id: str, source: str, outcome: str) -> None:
        top = sorted(state["belief"].items(), key=lambda kv: -kv[1])[:4]
        self._trace({"type": "belief_updated", "incident_id": incident_id, "source": source, "outcome": outcome,
                     "top": [[k, round(p, 3)] for k, p in top]})

    @staticmethod
    def _basis_kept(state: dict, basis: str) -> str:
        """A check already confirmed the model's suspect: a later law screen that finds the case model_only does not
        take that back (design 5.4)."""
        return "model_confirmed" if basis == "model_only" and state.get("model_confirmed") else basis

    def _n_law_screen(self, state: dict) -> None:
        """One call to the law engine on the node's context (contract 2.2.0): every law verified, violated or not
        applicable. Costs one of the three diagnostics; skipped (and said so) when no law is checkable. A report the
        physics watch already holds for this very window is reused without a call."""
        req = self._req(state)
        v = primary_of(req.incident)
        state["lead_basis"] = self._basis_kept(state, self._lead_basis(req, v, {}))   # until the screen has run
        applicable = [k for k, x in state["inventory"]["laws"].items() if not x["missing"]]
        allowed = c.ToolName.EVALUATE_LAWS.value in [str(t) for t in req.constraints.allowed_tools]
        rep = self._lead_report(req, v) if applicable else None
        if rep is None:
            if not applicable or not allowed or getattr(self.ports, "laws", None) is None:
                state["law_screen"] = {"status": "skipped", "reason": "no law checkable with the context received"
                                       if not applicable else "law engine not available"}
                state["step"] = "plan"
                return
            ctx = self._ctx(state, req)
            r = self.gateway.call(c.ToolName.EVALUATE_LAWS, c.LawRequest(
                asset_id=v.node_id, window_id=window_ref(v), start=v.start, end=v.end,
                context=c.NodeContext.model_validate(state["context"]), scope_token=req.scope_token,
                idempotency_key=f"{state['thread']}:laws"), ctx=ctx)
            self._sync(state, ctx)
            if r.status != "ok":
                state["law_screen"] = {"status": r.status, "reason": r.error[:200]}
                state["step"] = "plan"
                return
            rep = r.value
        state["law_report"] = rep.model_dump(mode="json")
        suspect = f"meter:{v.node_id}"
        corroborating = sorted({m for x in rep.results if x.law_id in LAWS and LAWS[x.law_id].corroborates
                                and x.status == "violated" for m in x.meters if m != suspect})
        self._add_evidence(state, c.EvidenceRecord(
            evidence_id=rep.evidence_id, kind="physics_check", produced_by="law-engine",
            source_lineage=[suspect, f"window:{window_ref(v)}", *corroborating], window_id=window_ref(v),
            content_hash=c.sha256_of(rep), created_at=self.clock.now(),
            summary={x.law_id: x.status for x in rep.results}))
        hyps = self._hyps(state)
        for x in rep.results:
            if x.status == "not_applicable":
                continue                                    # never evidence of anything
            # the meters the law compared the node with make it independent evidence for ruling causes out; they
            # count as SOURCES for automation (the evidence record above) only when a comparison was violated
            lineage = [suspect, *(m for m in x.meters if m != suspect)]
            hyps = update_hypotheses(hyps, c.CheckResult(
                request_check_id=x.law_id, evidence_id=rep.evidence_id, check=x.check, outcome=x.status,
                source_lineage=lineage, duration_ms=0), suspect, v.channels, state["prior_outcomes"],
                inferred_meters=state.get("inferred_meters", []), supports_only=x.fallback is not None)
        for x in rep.results:            # design 2026-11-28: each law answer weighs too (a fallback result does not)
            if x.status != "not_applicable" and x.fallback is None:
                self._weigh(state, None, x.law_id, x.status, x.status in ("verified", "violated"), trace=False,
                            hyps=hyps)
        if rep.symptoms:                 # contract 2.4.0: supports only (the suspect's own meter)
            hyps = apply_symptoms(hyps, rep.symptoms, rep.evidence_id)
        counts = {s: sum(1 for x in rep.results if x.status == s) for s in ("violated", "verified", "not_applicable")}
        self._set_hyps(state, hyps, source="law_screen", evidence_id=rep.evidence_id,
                       outcome=", ".join(f"{x.law_id} {x.status}" for x in rep.results if x.status != "not_applicable")
                       or "no law evaluable")
        if state.get("belief"):
            state["belief"] = restrict(state["belief"], self._hyps(state))
            self._trace_belief(state, req.incident.incident_id, "law_screen", f"{counts['violated']} violated, "
                               f"{counts['verified']} verified")
        state["checks_run"].append(c.CheckSummary(
            check_id="law_screen", evidence_id=rep.evidence_id,
            outcome=f"{counts['violated']} violated, {counts['verified']} verified, "
                    f"{counts['not_applicable']} not applicable").model_dump(mode="json"))
        state["law_screen"] = {"status": "ok", **counts}
        state["lead_basis"] = self._basis_kept(state, self._lead_basis(req, v, state["law_screen"]))
        thermal = next((x.status for x in rep.results if x.law_id == "L12_thermal_loading"), None)
        state["consequence_grade"] = {"violated": "overload", "verified": "none"}.get(thermal)
        self._trace({"type": "law_screen", "incident_id": req.incident.incident_id, "evidence_id": rep.evidence_id,
                     **{x.law_id: x.status for x in rep.results}})
        state["step"] = "plan"

    # ---- LLM health: a failing LLM never stops an investigation, but it must be visible (/readyz, metrics) ----
    def _llm_ok(self, state: dict, req: c.InvestigationRequest) -> bool:
        left = (req.constraints.deadline - self.clock.now()).total_seconds()
        return self.llm is not None and state["llm_calls"] < req.constraints.max_llm_calls and left >= self.cfg.investigation.reserve_s

    def _trace_llm(self, req: c.InvestigationRequest, purpose: str, res, status: str, accepted: bool, why: str = "") -> None:
        entry = {"type": "llm_call", "incident_id": req.incident.incident_id, "purpose": purpose, "status": status,
                 "accepted": accepted, "why": why[:200]}
        if res is not None:   # hashes only: neither the prompt nor the answer is ever written to the log
            entry.update(model=res.model, prompt_hash=res.prompt_hash, input_hash=res.input_hash,
                         output_hash=res.output_hash, prompt_tokens=res.prompt_tokens,
                         completion_tokens=res.completion_tokens, latency_ms=res.latency_ms)
        self._trace(entry)

    def _ask_planner(self, state: dict, req: c.InvestigationRequest, cands, *, allow_stop: bool):
        inq = self._inquiry(state)
        packet = build_packet(inq, candidates=cands)
        state["llm_calls"] += 1
        try:
            choice = choose_check(self.llm, packet, [cid for cid, _ in cands], allow_stop=allow_stop,
                                  deadline=req.constraints.deadline)
        except Exception as exc:  # noqa: BLE001 - an LLM adapter may fail in any way; the rules carry on
            self._llm_failed(exc)
            self._trace_llm(req, "plan", None, "error", False, f"{type(exc).__name__}: {exc}")
            return None
        self._llm_succeeded()
        self._trace_llm(req, "plan", choice.result, "ok", choice.valid, choice.reason)
        return choice

    def _llm_explanation(self, state: dict, req: c.InvestigationRequest, inq: Inquiry) -> c.Explanation | None:
        cases = [c.CaseHit.model_validate(h) for h in state["cases"]]
        state["llm_calls"] += 1
        try:
            out = draft_explanation(self.llm, inq, build_packet(inq, cases=cases), self.language,
                                    deadline=req.constraints.deadline, rel_tol=self.cfg.claims.rel_tol)
        except Exception as exc:  # noqa: BLE001
            self._llm_failed(exc)
            self._trace_llm(req, "explain", None, "error", False, f"{type(exc).__name__}: {exc}")
            return None
        self._llm_succeeded()
        state["llm_calls"] += out.calls - 1             # a repaired draft cost a second call
        self._trace_llm(req, "explain", out.result, "ok", out.explanation is not None, "; ".join(out.reasons))
        return out.explanation

    def _n_plan(self, state: dict) -> None:
        req = self._req(state)
        v, th = primary_of(req.incident), self.policy["thresholds"]
        hyps = self._hyps(state)
        left = (req.constraints.deadline - self.clock.now()).total_seconds()
        remaining = req.constraints.max_checks - state["checks_used"]
        forced = ("deadline" if left < self.cfg.investigation.reserve_s
                  else "tool_failure" if state["attempts"] >= self.cfg.investigation.max_attempts
                  else "budget_exhausted" if remaining <= 0 else None)
        if forced == "budget_exhausted" and state["failed_checks"]:
            forced = "tool_failure"
        # an unscored (physics-only) primary never reaches an auto-action threshold: no source is demanded for it
        need_source = (open_families(hyps) == {"measurement"} and v.scored
                       and v.confidence >= th["auto_quarantine_min"]
                       and state["sources"] < self.policy["over_trust"]["min_evidence_sources"])
        d = plan_next(hyps, state["supported_checks"], set(state["used_checks"]), 1 if forced else remaining,
                      channels=v.channels, missing=v.missing, need_independent_source=need_source,
                      prior_outcomes=state["prior_outcomes"])
        if d.next_step == "run_check" and not forced:
            chosen, by = d.check_id, "rules"       # the rules' choice is the default and the guard
            if self._llm_ok(state, req):
                cands = candidate_checks(hyps, state["supported_checks"], set(state["used_checks"]),
                                         channels=v.channels, missing=v.missing, need_independent_source=need_source,
                                         prior_outcomes=state["prior_outcomes"])
                # the LLM only orders the candidates: whether to stop is the rules' decision, so a lazy or hostile
                # model cannot switch the investigation off
                choice = self._ask_planner(state, req, cands, allow_stop=False)
                if choice is not None and choice.valid and choice.check_id:
                    chosen, by = choice.check_id, "llm"
            self._trace({"type": "plan", "incident_id": req.incident.incident_id, "next": "run_check",
                         "check": chosen, "chosen_by": by, "reason": d.reason if by == "rules" else
                         f"the LLM ordered the rules' candidates; rules would have run {d.check_id}",
                         "checks_left": remaining})
            state["pending_check"], state["step"] = chosen, "act"
            return
        if forced and d.next_step == "run_check" and (forced != "budget_exhausted" or could_rule_out(
                hyps, state["supported_checks"], set(state["used_checks"]), channels=v.channels,
                prior_outcomes=state["prior_outcomes"])):
            # time or budget cut the investigation short while a check could still rule a cause out; when what was
            # left could only support a cause, the honest stop is "ambiguous" (review 2026-11-11)
            state["stop_reason"] = forced
        elif not forced and self._simulation_wanted(state, req, hyps, v):
            self._trace({"type": "plan", "incident_id": req.incident.incident_id, "next": "simulate",
                         "reason": f"no check separates the open families: simulate {state['pending_sim']['hypothesis']}"})
            state["step"] = "act"
            return
        self._trace({"type": "plan", "incident_id": req.incident.incident_id, "next": "stop",
                     "reason": state.get("stop_reason") or d.reason or "nothing left to run",
                     "still_open": sorted({h.kind for h in hyps if h.status != "eliminated"})})
        state["step"] = "retrieve"

    def _simulation_wanted(self, state: dict, req: c.InvestigationRequest, hyps, v: Primary) -> bool:
        """One approved simulation when no check can separate the causes still open across families (report 8.2)."""
        if (self.ports.simulation is None or state.get("simulations") or state.get("pending_sim")
                or state.get("sim_attempted")
                or c.ToolName.SIMULATE_HYPOTHESIS.value not in [str(t) for t in req.constraints.allowed_tools]
                or len(open_families(hyps)) < 2):
            return False
        bases = {ch.split("_")[0] for ch in v.channels}
        sets = {"v": {"v"}, "power": {"p", "i", "q", "s"}}
        open_kinds = [h.kind for h in hyps if h.status != "eliminated"]
        for kind, spec in REASONING.simulation.get("templates", {}).items():
            if kind in open_kinds and bases & sets[spec["channels"]]:
                state["pending_sim"] = {"template": spec["template"], "hypothesis": kind}
                return True
        return False

    def _n_simulate(self, state: dict, req: c.InvestigationRequest, v: Primary) -> None:
        sim = state.pop("pending_sim")
        ctx = self._ctx(state, req)
        r = self.gateway.call(c.ToolName.SIMULATE_HYPOTHESIS, c.SimulationRequest(
            template_id=sim["template"], hypothesis=sim["hypothesis"], target_asset_id=v.node_id,
            bounded_parameters={"window_start_ts": v.start.timestamp(), "window_end_ts": v.end.timestamp()},
            topology_snapshot_id=state.get("topology_snapshot_id") or req.incident.topology_snapshot_id or "unknown",
            scope_token=req.scope_token), ctx=ctx, idem_key=f"{state['thread']}:sim:{sim['template']}")
        self._sync(state, ctx)
        state["sim_attempted"] = True             # one simulation per investigation, success or not
        if r.status != "ok":
            state["failed_checks"].append(f"simulate:{sim['template']}")
            return
        res: c.SimulationResult = r.value
        state["simulations"] = [*state.get("simulations", []), res.model_dump(mode="json")]
        self._add_evidence(state, c.EvidenceRecord(
            evidence_id=res.evidence_id, kind="simulation", produced_by=sim["template"],
            source_lineage=[f"sim:{sim['template']}"], content_hash=c.sha256_of(res), created_at=self.clock.now()))
        good = (res.solver_status.startswith("ok") and res.fit_residual == res.fit_residual
                and res.fit_residual <= REASONING.simulation.get("support_max_residual", 0.0))
        if good:   # a fit only SUPPORTS; it never eliminates and never counts as a source
            hyps = [h.model_copy(update={"status": "supported",
                                          "supporting_evidence_ids": [*h.supporting_evidence_ids, res.evidence_id]})
                    if h.kind == sim["hypothesis"] and h.status != "eliminated" else h for h in self._hyps(state)]
            self._set_hyps(state, hyps, source=f"simulation {sim['template']}", evidence_id=res.evidence_id,
                           outcome=f"fit residual {res.fit_residual:.3g}")

    def _n_act(self, state: dict) -> None:
        req = self._req(state)
        inc, v = req.incident, primary_of(req.incident)
        if state.get("pending_sim"):
            self._n_simulate(state, req, v)
            state["step"] = "plan"
            return
        check_id = state["pending_check"]
        ctx = self._ctx(state, req)
        r = self.gateway.call(c.ToolName.RUN_SUPPORTED_CHECK, c.CheckRequest(
            check_id=check_id, window_id=window_ref(v), target_asset_id=v.node_id, scope_token=req.scope_token,
            parameters={"start": self._check_start(v).isoformat(), "end": v.end.isoformat(),
                        "channel": (v.channels or ["v"])[0]},
            idempotency_key=f"{state['thread']}:check:{check_id}"), ctx=ctx)
        self._sync(state, ctx)
        state["used_checks"].append(check_id)
        state["pending_check"] = None
        if r.status in ("ok", "unsupported"):
            res: c.CheckResult = r.value
            # an unevaluated check carries no meter: its lineage can never be counted as an independent source
            lineage = list(res.source_lineage) if res.check.supported else \
                [t for t in res.source_lineage if not t.startswith(("meter:", "gateway:"))] + [f"unsupported:{check_id}"]
            self._add_evidence(state, c.EvidenceRecord(
                evidence_id=res.evidence_id,
                kind="feeder_check" if CHECKS[check_id].lineage == "independent" else "physics_check",
                produced_by=check_id, source_lineage=lineage, content_hash=c.sha256_of(res),
                created_at=self.clock.now()))
            state["results"].append(res.model_dump(mode="json"))
            state["checks_run"].append(c.CheckSummary(
                check_id=check_id, evidence_id=res.evidence_id,
                outcome=res.outcome if r.status == "ok" else "unsupported",
                note=res.check.note).model_dump(mode="json"))
            pending_weigh = (check_id, res.outcome if r.status == "ok" else "unsupported", res.check.supported)
            if r.status == "ok":
                hyps = update_hypotheses(self._hyps(state), res, f"meter:{v.node_id}", v.channels,
                                         state["prior_outcomes"], inferred_meters=state.get("inferred_meters", []))
                state["prior_outcomes"].append(res.outcome)
                self._set_hyps(state, hyps, source=check_id, outcome=res.outcome, evidence_id=res.evidence_id)
                self._note_contradiction(state, v, hyps, res.evidence_id)
                tested = apply_lead_result(state, check_id, res.outcome)     # the model's suspect, tested (5.3)
                if tested:
                    self._trace({**tested, "incident_id": inc.incident_id, "evidence_id": res.evidence_id})
            self._weigh(state, inc.incident_id, *pending_weigh)        # after the hard rules (design 2026-11-28)
        else:
            state["failed_checks"].append(check_id)
        state["step"] = "plan"

    @staticmethod
    def _note_contradiction(state: dict, v: Primary, hyps: list[c.Hypothesis], evidence_id: str) -> None:
        """Keep visible when fresh evidence rules out the family the detector's label points to."""
        fam = {"measurement_problem": {"measurement"}, "physical_event": {"grid", "asset"}}.get(v.label)
        if fam and not any(c.HYPOTHESIS_FAMILY[h.kind] in fam and h.status != "eliminated" for h in hyps):
            if evidence_id not in state["contradiction_ids"]:
                state["contradiction_ids"].append(evidence_id)

    def _n_retrieve(self, state: dict) -> None:
        req = self._req(state)
        if self.ports.retrieval is not None:
            v = primary_of(req.incident)
            ctx = self._ctx(state, req)
            results = [c.CheckResult.model_validate(x) for x in state["results"]]
            r = self.gateway.call(c.ToolName.RETRIEVE_CASES, c.CaseQuery(
                incident_id=req.incident.incident_id, incident_version=req.incident.incident_version,
                signature=build_signature(v, results), equipment_class=state.get("equipment_class") or None,
                text_query=(state.get("case_query_text") or None),
                top_k=self.cfg.investigation.retrieval_top_k, scope_token=req.scope_token), ctx=ctx)
            if r.status == "ok":   # cases are hints: they never eliminate a hypothesis or count as a source
                cert: c.EvidenceCertificate = r.value
                now = self.clock.now()
                if cert.incident_version != req.incident.incident_version or cert.expires_at <= now:
                    self._trace({"type": "certificate_ignored", "incident_id": req.incident.incident_id,
                                 "reason": "expired" if cert.expires_at <= now else "other incident version"})
                else:
                    usable = [h for h in cert.hits if h.review_status == "approved" and h.valid_until > now]
                    state["retrieved"] = [h.case_id for h in usable]
                    state["cases"] = [h.model_dump(mode="json") for h in usable]
                    for cid in cert.contradictions:
                        if cid not in state["contradiction_ids"]:
                            state["contradiction_ids"].append(cid)
                    state["missing"] = list(dict.fromkeys([*state["missing"], *cert.missing_facts]))
        state["step"] = "propose"

