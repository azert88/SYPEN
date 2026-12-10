"""LLM planner: chooses among candidate checks the rules already consider useful. Never invents a check."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import energymind_contracts as c

from .client import LLMResult
from .packet import Packet
from .prompts import load_prompt


@dataclass
class PlanChoice:
    valid: bool
    check_id: str | None
    stop: bool
    result: LLMResult
    reason: str = ""


def choose_check(llm, packet: Packet, candidates: list[str], *, allow_stop: bool, deadline: datetime) -> PlanChoice:
    """Raises LLMUnavailable if the call fails. An answer outside the rules is returned with valid=False (it still cost
    tokens, so the caller records it) and the caller uses the deterministic planner instead."""
    prompt = load_prompt("planner_v1")
    res = llm.structured(c.PlannerDecision, prompt.text, f"<evidence_packet>{packet.text}</evidence_packet>",
                         purpose="plan", deadline=deadline)
    d = res.obj
    if d.next_step == "stop":
        return PlanChoice(allow_stop, None, True, res, "" if allow_stop else "stop not allowed: an independent source is needed")
    if d.next_step == "run_check" and d.check_id in candidates:
        return PlanChoice(True, d.check_id, False, res)
    return PlanChoice(False, d.check_id, False, res, f"{d.next_step}/{d.check_id} is not a candidate")
