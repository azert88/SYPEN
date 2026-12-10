"""The case file: the agent's working memory for one investigation, kept in the checkpointed graph state.

Each turn the LLM is shown a fresh rendering of it (the incident, the causes with the evidence the harness applied,
the newest tool results first-kept, notes, operator questions, budget left) instead of an ever-growing chat history:
the memory is the case file, so a long investigation stays within the per-minute token cap.
"""
from __future__ import annotations

import json

from pydantic import BaseModel

_CHARS_PER_TOKEN = 4


class TurnRecord(BaseModel):
    n: int = 0
    reasoning: str | None = None
    content: str | None = None
    tool: str | None = None
    args: dict | None = None
    result_summary: str | None = None
    evidence_id: str | None = None
    ok: bool = True
    tokens: int = 0
    latency_ms: int = 0


class CaseFile(BaseModel):
    incident_id: str
    brief: dict
    unfinished_nudges: int = 0          # submissions returned as "not finished yet" (design 5.3)
    turns: list[TurnRecord] = []
    notes: list[str] = []
    operator_questions: list[str] = []
    steps: int = 0                    # LLM calls made
    tokens_used: int = 0
    nudge: str | None = None

    def record_result(self, *, tool: str | None, args: dict | None, ok: bool, summary: str | None,
                      evidence_id: str | None = None, reasoning: str | None = None, content: str | None = None,
                      tokens: int = 0, latency_ms: int = 0) -> TurnRecord:
        rec = TurnRecord(n=self.steps, reasoning=reasoning, content=content, tool=tool, args=args,
                         result_summary=summary, evidence_id=evidence_id, ok=ok, tokens=tokens, latency_ms=latency_ms)
        self.turns.append(rec)
        return rec

    # ------------------------------------------------------------------ what the LLM reads
    @staticmethod
    def _causes(state: dict) -> str:
        rows = []
        for h in state.get("hyps") or []:
            name = f"{h['kind']}:{h['channel']}" if h.get("channel") else h["kind"]
            ids = [*(h.get("supporting_evidence_ids") or []), *(h.get("eliminating_evidence_ids") or [])]
            rows.append(f"- {name}: {h.get('status', 'open')}" + (f" (evidence {', '.join(ids[-3:])})" if ids else ""))
        return "\n".join(rows) or "- none listed yet"

    @staticmethod
    def _budget(state: dict, turns_left: int | None) -> str:
        parts = []
        if turns_left is not None:
            parts.append(f"turns left: {turns_left}")
        if "checks_used" in state and state.get("max_checks") is not None:
            parts.append(f"diagnostics left (laws/checks/simulation): {state['max_checks'] - state['checks_used']}")
        if state.get("used_checks"):
            parts.append(f"checks already run: {', '.join(state['used_checks'])}")
        if state.get("supported_checks"):
            label = "checks this node supports"
            if state.get("belief"):     # review 2026-12-09: a quoted study rate would fail the claim check
                label += " (~ = how often it answered in the study: a planning estimate from the study, not " \
                         "evidence: do not cite)"
            parts.append(f"{label}: {', '.join(CaseFile._with_chance(state))}")
        return "; ".join(parts) or "unknown"

    @staticmethod
    def _with_chance(state: dict) -> list[str]:
        """Plan 2026-12-09: each check with how likely it is to answer here (measured 'unsupported' counts)."""
        if not state.get("belief"):
            return list(state["supported_checks"])
        from ..case.belief import answer_chance
        from ..infra.runtime_config import default_config
        alpha = default_config().investigation.belief_alpha
        out = []
        for chk in state["supported_checks"]:
            p = answer_chance(state["belief"], chk, state.get("case_channel"), alpha=alpha)
            out.append(chk if p is None else f"{chk} (~{p * 100:.0f} %)")
        return out

    @staticmethod
    def _weighs(state: dict) -> str:
        """Design 2026-11-28: the probability per cause, and the check expected to tell the most (the agent decides)."""
        from ..case.belief import best_checks
        from ..infra.runtime_config import default_config
        alpha = default_config().investigation.belief_alpha
        top = sorted(state["belief"].items(), key=lambda kv: -kv[1])[:4]
        line = ", ".join(f"{k.replace('_', ' ')} {p * 100:.0f} %" for k, p in top)
        left = [x for x in state.get("supported_checks") or [] if x not in set(state.get("used_checks") or [])]
        best = best_checks(state["belief"], left, state.get("case_channel"), alpha=alpha) if left else []
        if best and best[0][1] > 0:
            line += f". The check expected to tell you most: {best[0][0]}."
        return line

    @staticmethod
    def _context(state: dict) -> str:
        """Plan 2026-12-09 (Grounder): what intake already knows of the house, so the model does not spend a turn on it."""
        import energymind_contracts as c

        from ..engine.agentic import _ctx_summary
        ctx = c.NodeContext.model_validate(state["context"])
        s = _ctx_summary(ctx, top_neighbours=len(ctx.neighbours))
        if state.get("context_source") == "verdict_only" or not (s["own_meter"] or s["boundary_meter"]
                                                                  or s["neighbours"]):
            return "only the alarm is known: no grid context (no meters, no neighbours) was available"
        own = s["own_meter"]
        parts = [f"{s['node']}: {s['asset_type']}" + (f" on feeder {s['feeder']}" if s["feeder"] else ""),
                 f"own meter {own['meter_id']} ({', '.join(own['channels'])})" if own else "no own meter known",
                 f"upstream meter {s['boundary_meter']}" if s["boundary_meter"] else "no upstream meter known"]
        shown = [f"{n['asset_id']} (independent)" if n.get("independent") else n["asset_id"]
                 for n in s["neighbours"][:6]]
        more = s["neighbours_total"] - len(shown)
        parts.append("neighbours: " + (", ".join(shown) + (f" +{more} more" if more > 0 else "") if shown else "none"))
        return "; ".join(parts)[:600]

    @staticmethod
    def _lead(state: dict) -> str:
        """Design 5.3: what the detector suspects and the check that tests it. A lead to test, never evidence."""
        from ..case.lead import lead_for
        kind = state["model_suspect"]
        conf = state.get("model_confidence")
        line = f"the detector suspects {kind.replace('_', ' ')}" + (f" ({conf * 100:.1f} %)" if conf is not None else "")
        lead = lead_for(kind)
        if lead:
            return (line + f". The check that tests it is {lead.check} ({lead.confirms} confirms it, {lead.contradicts} "
                    "contradicts it). It is a lead, not evidence: test it before you conclude.")
        return line + ". No check tests it directly: separate it from its rivals with the evidence you gather."

    def render(self, state: dict, max_tokens: int, *, turns_left: int | None = None) -> str:
        budget = max_tokens * _CHARS_PER_TOKEN
        head = [f"# Incident {self.incident_id}", json.dumps(self.brief, ensure_ascii=False, default=str)]
        if state.get("context"):
            head += ["## The house on the grid", self._context(state)]
        head += ["## Causes (status set only by evidence the system applied)", self._causes(state)]
        if state.get("model_suspect"):
            head += ["## The model's suspect", self._lead(state)]
        if state.get("belief"):
            head += ["## The evidence weighs (estimates from measured checks)", self._weighs(state)]
        if state.get("must_mention"):
            # the claim check refuses an explanation that leaves one out (llm/explainer.must_mention): said up front,
            # it saves the repair turn every case used to spend (results/agent/harness_effect_v4.md)
            head += ["## Your explanation must name (open causes, checks that could not answer, violated laws)",
                     ", ".join(state["must_mention"])]
        if state.get("missing"):
            head += ["## Data the system could not use", ", ".join(map(str, state["missing"][:15]))]
        if self.operator_questions:
            head += ["## Operator questions (answer them)", *[f"- {q}" for q in self.operator_questions[-3:]]]
        if self.notes:
            head += ["## Your notes", *[f"- {n}" for n in self.notes[-5:]]]
        tail = ["## Budget", self._budget(state, turns_left)]
        fixed = "\n".join(head + tail)
        room = budget - len(fixed) - 200
        results: list[str] = []
        for t in reversed(self.turns):            # newest first: the oldest results are the first to go
            if t.tool is None and not t.content:
                continue
            line = (f"- turn {t.n} {t.tool}({json.dumps(t.args, ensure_ascii=False)}) -> {t.result_summary}"
                    if t.tool else f"- turn {t.n} you said: {t.content[:300]}")
            if len(line) > room:
                break
            results.append(line)
            room -= len(line) + 1
        omitted = len([t for t in self.turns if t.tool or t.content]) - len(results)
        body = ["## Tool results so far (newest last)"]
        if omitted:
            body.append(f"({omitted} older results omitted; their evidence is applied to the causes above)")
        body += list(reversed(results)) or ["- none yet"]
        return "\n".join(head + body + tail)[:budget]
