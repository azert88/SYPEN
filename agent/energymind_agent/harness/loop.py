"""The agent loop: one LLM turn per call of `step` (the engine checkpoints between steps).

A step renders the case file, asks the LLM what to do, runs each tool it called through the registry (validated,
scoped, never raising), records every call in the case file and the audit chain, and ends when the LLM submits a
proposal. On the last turn only `submit_proposal` is offered and forced. An unreachable LLM ends the investigation as
unavailable: the evidence gathered so far is kept, and nothing pretends to be the agent's conclusion.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from ..infra.audit import AuditUnavailable
from ..llm.client import LLMUnavailable
from .case_file import CaseFile
from .spec import AgentSpec
from .summaries import summarise
from .tools import ToolEnv, ToolRegistry

_RULES = """
Rules the system enforces (you cannot change them):
- You can only look and reason. No tool executes an action, sets a confidence or approves anything.
- A cause's status (open, supported, eliminated) changes only when the system applies evidence from a tool result.
  Writing that a cause is ruled out does not rule it out.
- Diagnostics (evaluate_laws, run_check, simulate_hypothesis) are limited; the context, measurement, graph, case and
  note tools are free but cost turns.
- Finish with submit_proposal. Cite only numbers and evidence ids that appear in tool results.
""".strip()

_NUDGE = ("You answered without calling a tool. Call the tool you need next, or call submit_proposal if the evidence "
          "is enough.")
_FORCED = "This is your last turn: call submit_proposal now with what the evidence shows."


@dataclass
class StepResult:
    done: bool
    proposal_draft: dict | None = None
    unavailable_reason: str | None = None


class AgentLoop:
    def __init__(self, spec: AgentSpec, llm, registry: ToolRegistry, audit, *, prompts_dir: str | Path):
        self.spec, self.llm, self.registry, self.audit = spec, llm, registry, audit
        prompt = (Path(prompts_dir) / spec.prompt_file).read_text(encoding="utf-8")
        self.system = prompt.strip() + "\n\n" + _RULES

    def _audit(self, entry: dict) -> None:
        try:
            self.audit.append(entry)
        except AuditUnavailable:
            pass             # reading and reasoning continue; actions are gated on the audit by the engine

    def _forced(self, case: CaseFile, deadline: float) -> bool:
        return (case.steps >= self.spec.max_turns - 1
                or case.tokens_used + self.spec.per_call_token_cap > self.spec.max_total_tokens
                or deadline - time.monotonic() < self.spec.finish_reserve_s)

    def step(self, case: CaseFile, env: ToolEnv, *, deadline: float, priority: int = 1) -> StepResult:
        if case.steps > self.spec.max_turns:
            return StepResult(done=True, unavailable_reason="no proposal: the turn budget is spent")
        forced = self._forced(case, deadline)
        offered = ["submit_proposal"] if forced else list(self.spec.tools)
        turns_left = max(0, self.spec.max_turns - case.steps)
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": case.render(env.state, self.spec.render_tokens, turns_left=turns_left)}]
        nudge = _FORCED if forced else case.nudge
        if nudge:
            messages.append({"role": "user", "content": nudge})
        choice = {"type": "function", "function": {"name": "submit_proposal"}} if forced else "auto"
        try:
            reply = self.llm.complete(messages, self.registry.schemas(offered), tool_choice=choice, priority=priority,
                                      deadline=deadline)
        except LLMUnavailable as exc:
            self._audit({"type": "agent_unavailable", "incident_id": case.incident_id, "step": case.steps,
                         "reason": str(exc)[:300]})
            return StepResult(done=True, unavailable_reason=str(exc))
        case.steps += 1
        tokens = reply.prompt_tokens + reply.completion_tokens
        case.tokens_used += tokens
        case.nudge = None
        if not reply.tool_calls:
            case.record_result(tool=None, args=None, ok=True, summary=None, reasoning=reply.reasoning,
                               content=reply.content, tokens=tokens, latency_ms=reply.latency_ms)
            self._audit({"type": "agent_turn", "incident_id": case.incident_id, "n": case.steps, "tool": None,
                         "ok": True, "tokens": tokens, "latency_ms": reply.latency_ms,
                         "said": (reply.content or "")[:500], "reasoning": (reply.reasoning or "")[:1000]})
            if forced:
                return StepResult(done=True, unavailable_reason="no proposal: the LLM did not submit on its last turn")
            case.nudge = _NUDGE
            return StepResult(done=False)
        for i, call in enumerate(reply.tool_calls[: self.spec.max_calls_per_turn]):
            out = self.registry.run(env, call, offered=set(offered))
            try:
                args = json.loads(call.arguments or "{}")
            except json.JSONDecodeError:
                args = {"unparsed": call.arguments[:200]}
            if call.name == "note" and out.ok:
                case.notes.append(str(args.get("text", ""))[:500])
            share = tokens if i == 0 else 0
            case.record_result(tool=call.name, args=args if isinstance(args, dict) else {"value": args}, ok=out.ok,
                               summary=summarise(out, self.spec.result_chars), evidence_id=out.evidence_id,
                               reasoning=reply.reasoning if i == 0 else None, content=reply.content if i == 0 else None,
                               tokens=share, latency_ms=reply.latency_ms if i == 0 else 0)
            self._audit({"type": "agent_turn", "incident_id": case.incident_id, "n": case.steps, "tool": call.name,
                         "args": args if call.name != "submit_proposal" else {"proposed_action": args.get("proposed_action")},
                         "ok": out.ok, "error": (out.error or "")[:300], "evidence_id": out.evidence_id,
                         "result": summarise(out, self.spec.result_chars) if call.name != "submit_proposal" else "",
                         "tokens": share, "latency_ms": reply.latency_ms if i == 0 else 0,
                         "reasoning": (reply.reasoning or "")[:1000] if i == 0 else ""})
            if out.ok and out.terminal_payload is not None:
                return StepResult(done=True, proposal_draft=out.terminal_payload)
        if forced and case.steps > self.spec.max_turns:
            return StepResult(done=True, unavailable_reason="no proposal: the forced submission was invalid")
        return StepResult(done=False)
