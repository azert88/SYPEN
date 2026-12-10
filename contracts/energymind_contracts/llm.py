"""Schemas the LLM (Groq) is allowed to produce. INTERNAL to the agent, but published so
the team can audit exactly what the model can and cannot say.

Design rule: the LLM never fills a Proposal directly. It fills one of these small
objects; deterministic code validates it and builds the Proposal.

Groq constraints (checked 2026-11-05, console.groq.com/docs/structured-outputs):
- strict mode (constrained decoding) only on some models, incl. openai/gpt-oss-20b/120b;
- strict mode: every property required, additionalProperties false, optional = union with null;
- structured outputs cannot be combined with tool use or streaming in the same call,
  so the agent uses structured decisions + its own tool gateway, not native tool calling.
"""
from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, Field

from .common import ContractModel, HypothesisKind


class PlannerDecision(ContractModel):
    """What to do next in the investigation loop."""

    next_step: Literal["run_check", "simulate", "retrieve_cases", "stop"]
    check_id: str | None = Field(description="must be one of the allowed checks given in the prompt")
    simulation_template_id: str | None
    target_hypotheses: list[HypothesisKind] = Field(description="hypotheses this step should separate")
    reason: str = Field(max_length=400)


class DraftClaim(ContractModel):
    claim: str = Field(max_length=300)
    evidence_id: str
    cited_numbers: list[float]


class ExplanationDraft(ContractModel):
    """Grounded explanation; every number must appear in the evidence packet."""

    text: str = Field(max_length=1500)
    claims: list[DraftClaim]
    recommended_check: str | None


def groq_strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema -> schema accepted by Groq `strict: true`.

    Value constraints (pattern, lengths, bounds) are stripped from what is sent to Groq;
    Pydantic re-applies them when the response is parsed, so nothing is lost.
    """
    schema = copy.deepcopy(model.model_json_schema())
    stripped = ("default", "pattern", "maxLength", "minLength", "maxItems", "minItems",
                "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")

    def fix(node: Any) -> None:
        if isinstance(node, dict):
            for key in stripped:
                if not isinstance(node.get(key), dict):
                    node.pop(key, None)
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"].keys())
                node["additionalProperties"] = False
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)

    fix(schema)
    return schema
