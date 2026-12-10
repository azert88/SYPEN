"""AgentSpec: one agent = a prompt, a tool subset, a budget and a model (configs/agents.yaml).

Approach C (supervisor + specialists, last phase) is more specs plus a delegation tool; nothing here changes.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class AgentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    model: str
    prompt_file: str
    tools: list[str] = Field(min_length=1)
    max_turns: int = Field(ge=1)
    max_total_tokens: int = Field(ge=1000)
    deadline_s: int = Field(ge=10)
    per_call_token_cap: int = Field(ge=500)
    render_tokens: int = Field(default=2500, ge=500)
    result_chars: int = Field(default=900, ge=100)
    max_calls_per_turn: int = Field(default=3, ge=1)
    finish_reserve_s: float = Field(default=60, ge=0)   # below this time left, the next turn may only submit


def load_specs(path: str | Path, *, llm_cfg: dict) -> dict[str, AgentSpec]:
    """`model_ref: llm.model` resolves against the `llm` block of agent.yaml, so the model is named once."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    out = {}
    for name, body in (raw.get("agents") or {}).items():
        body = dict(body)
        ref = body.pop("model_ref", None)
        if ref:
            section, key = ref.split(".", 1)
            if section != "llm":
                raise ValueError(f"{name}: model_ref must point into the llm block, got {ref!r}")
            body["model"] = llm_cfg[key]
        out[name] = AgentSpec(name=name, **body)
    return out
