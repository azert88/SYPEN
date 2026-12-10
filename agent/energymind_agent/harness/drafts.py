"""What the agent submits at the end of an investigation (the `submit_proposal` tool's arguments).

It carries no confidence, no authority and no approval. `proposed_action` is the agent's recommendation: the engine
keeps it only if the evidence allows it (the proposal builder's safe set), and the policy decides whether it may run.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

import energymind_contracts as c

ACTIONS = tuple(a.value for a in c.ActionType)
CAUSES = tuple(h.value for h in c.HypothesisKind)


class ProposalDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=10, max_length=400,
                         description="One or two sentences for the operator: what you concluded and why.")
    explanation: str = Field(min_length=20, max_length=2000,
                             description="Plain-language explanation citing only numbers and ids from the evidence; "
                                         "name every violated law and every cause still open.")
    proposed_action: Literal[ACTIONS] = Field(description="The single action you recommend.")
    open_causes: list[Literal[CAUSES]] = Field(default_factory=list, max_length=12,
                                              description="Causes the evidence has not ruled out.")
    evidence_ids: list[str] = Field(default_factory=list, max_length=20,
                                    description="Evidence ids (from tool results) your conclusion rests on.")
    recommended_check: str | None = Field(default=None, max_length=200,
                                          description="What a person should check next, if anything.")
    escalation_reason: str | None = Field(default=None, max_length=300,
                                          description="Why a person must decide, if they must.")
