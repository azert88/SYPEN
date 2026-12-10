"""The tool registry: the only way the agent's LLM reaches the system.

Every call is parsed, validated against its typed arguments, scope-checked (a node outside the incident's zone is
refused before any handler runs) and run; any failure is returned to the LLM as a tool error so the loop continues.
Nothing here executes an action, sets a confidence or approves: those fields do not exist on any argument model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from .groq_client import ToolCallReq

_SCOPED_FIELDS = ("node_id", "node_ids")


class ToolOutcome(BaseModel):
    ok: bool
    summary: dict = {}
    evidence_id: str | None = None
    error: str | None = None
    terminal_payload: dict | None = None     # submit_proposal's validated draft


@dataclass
class ToolEnv:
    engine: Any                       # the Engine (tool handlers reuse its evidence logic)
    state: dict                       # the investigation's graph state
    scope_assets: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: type[BaseModel]
    handler: Callable[[ToolEnv, BaseModel], ToolOutcome]
    terminal: bool = False


def _strip_titles(schema: dict) -> dict:
    """Pydantic's titles are noise to the LLM and cost tokens."""
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(x) for x in schema]
    return schema


class ToolRegistry:
    def __init__(self):
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"tool {spec.name} registered twice")
        self._specs[spec.name] = spec

    def names(self) -> list[str]:
        return list(self._specs)

    def spec(self, name: str) -> ToolSpec:
        return self._specs[name]

    def schemas(self, names: list[str]) -> list[dict]:
        out = []
        for n in names:
            s = self._specs[n]
            params = _strip_titles(s.args.model_json_schema())
            params.setdefault("properties", {})
            out.append({"type": "function", "function": {"name": s.name, "description": s.description[:300],
                                                         "parameters": params}})
        return out

    def run(self, env: ToolEnv, call: ToolCallReq, *, offered: set[str] | None = None) -> ToolOutcome:
        spec = self._specs.get(call.name)
        if spec is None:
            return ToolOutcome(ok=False, error=f"unknown tool {call.name!r}; available: {', '.join(self._specs)}")
        if offered is not None and call.name not in offered:
            return ToolOutcome(ok=False, error=f"tool {call.name} is not offered on this turn")
        try:
            raw = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as exc:
            return ToolOutcome(ok=False, error=f"arguments are not valid JSON: {exc.msg}")
        try:
            args = spec.args.model_validate(raw)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:5])
            return ToolOutcome(ok=False, error=f"invalid arguments: {problems}")
        for f in _SCOPED_FIELDS:
            value = getattr(args, f, None)
            for node in ([value] if isinstance(value, str) else value or []):
                if node not in env.scope_assets:
                    return ToolOutcome(ok=False, error=f"out_of_scope: {node}")
        try:
            return spec.handler(env, args)
        except Exception as exc:  # noqa: BLE001 - a tool may fail in any way; the LLM is told and the loop goes on
            return ToolOutcome(ok=False, error=f"{type(exc).__name__}: {str(exc)[:300]}")
