"""The investigation tools (sypen design 5.3). Each handler delegates to the engine (`Engine.tool_<name>`), which reuses
the evidence logic that applies study-backed rules to the hypotheses; the LLM only chooses what to look at.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..case.catalog import CHECKS, LAWS
from .drafts import CAUSES, ProposalDraft
from .tools import ToolEnv, ToolOutcome, ToolRegistry, ToolSpec

CHECK_IDS = tuple(CHECKS)
LAW_IDS = tuple(LAWS)
RELATIONS = ("supply_path", "zone", "same_bus", "meters", "equipment")
WINDOWS = ("incident", "hour_before", "day_before")


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NodeArgs(_Args):
    node_id: str = Field(description="Asset id, e.g. the incident's node or one of its neighbours.")


class ExploreArgs(_Args):
    node_id: str
    relation: Literal[RELATIONS] = Field(description="supply_path: cables to the transformer; zone: everything behind "
                                                     "the boundary meter; same_bus: assets on the node's bus; meters: "
                                                     "meters and channels; equipment: PV, battery, ratings.")
    depth: int = Field(default=1, ge=1, le=3)


class MeasurementArgs(_Args):
    node_ids: list[str] = Field(min_length=1, max_length=6)
    channels: list[str] = Field(min_length=1, max_length=4, description="e.g. v, p, q, pv, soc")
    window: Literal[WINDOWS] = Field(default="incident", description="incident: the verdict's window; hour_before; "
                                                                     "day_before: same time the previous day.")


class LawArgs(_Args):
    node_id: str
    laws: list[Literal[LAW_IDS]] = Field(default_factory=list, description="Empty = every law the context allows.")


class CheckArgs(_Args):
    check_id: Literal[CHECK_IDS]
    node_id: str


class SimulateArgs(_Args):
    hypothesis: Literal[CAUSES] = Field(description="The cause to simulate on the grid model.")


class CasesArgs(_Args):
    query: str = Field(min_length=3, max_length=300, description="What you are looking for, in words.")


class NoArgs(_Args):
    pass


class NoteArgs(_Args):
    text: str = Field(min_length=1, max_length=500)


def _delegate(name: str):
    def handler(env: ToolEnv, args: BaseModel) -> ToolOutcome:
        return getattr(env.engine, f"tool_{name}")(env.state, args)
    return handler


def _submit(env: ToolEnv, args: ProposalDraft) -> ToolOutcome:
    return ToolOutcome(ok=True, summary={"submitted": True}, terminal_payload=args.model_dump(mode="json"))


_TOOLS: list[tuple[str, str, type[BaseModel], bool]] = [
    ("get_node_context", "The node's grid context from the graph: meters and channels, supply path, electrical "
                         "neighbours ranked by impedance (independent or not), ratings, what is missing.", NodeArgs, False),
    ("explore_grid", "Walk the grid graph around a node along one relation (depth 1-3).", ExploreArgs, False),
    ("get_measurements", "Statistics (min/median/max/change) of measured channels for up to 6 nodes over a window. "
                         "Never raw series.", MeasurementArgs, False),
    ("evaluate_laws", "Evaluate the physical laws the node's context allows (Ohm, Kirchhoff on the zone, cable drop, "
                      "voltage sensitivity, PV/battery bounds, thermal): verified, violated or not applicable with "
                      "what is missing. Costs one diagnostic.", LawArgs, False),
    ("run_check", "Run one supported feeder check on the node (neighbour/upstream voltage, power balance, PV "
                  "neighbours, load context, frozen run, replay match, noise, second meter, planned maintenance). "
                  "Costs one diagnostic.", CheckArgs, False),
    ("simulate_hypothesis", "Simulate one cause on the grid model and compare with what was measured. Supports a "
                            "cause, never rules one out. Costs one diagnostic.", SimulateArgs, False),
    ("search_cases", "Search reviewed past cases compatible with this node. Hints only.", CasesArgs, False),
    ("get_explanation", "The detector's SHAP/LIME attributions for this verdict (model behaviour, not a cause).",
     NoArgs, False),
    ("note", "Write a working note to the case file (your reasoning so far).", NoteArgs, False),
    ("submit_proposal", "Finish: submit your conclusion, explanation and recommended action.", ProposalDraft, True),
]
TOOL_NAMES = [t[0] for t in _TOOLS]


def build_registry() -> ToolRegistry:
    reg = ToolRegistry()
    for name, desc, args, terminal in _TOOLS:
        reg.register(ToolSpec(name=name, description=desc, args=args,
                              handler=_submit if terminal else _delegate(name), terminal=terminal))
    return reg
