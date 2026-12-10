"""The tool registry (plan Task 6): what the LLM can call, how a bad call is answered, and what can never be a tool."""
from __future__ import annotations

import json

import jsonschema
import pytest
from pydantic import BaseModel

from energymind_agent.harness.groq_client import ToolCallReq
from energymind_agent.harness.summaries import summarise
from energymind_agent.harness.tools import ToolEnv, ToolOutcome, ToolRegistry, ToolSpec
from energymind_agent.harness.toolset import TOOL_NAMES, build_registry

SPEC_TOOLS = {"get_node_context", "explore_grid", "get_measurements", "evaluate_laws", "run_check",
              "simulate_hypothesis", "search_cases", "get_explanation", "note", "submit_proposal"}
FORBIDDEN = {"confidence", "action", "approve", "approval", "authority", "status", "decision"}


class NodeArgs(BaseModel):
    node_id: str


def env(scope=("house_07", "house_08")) -> ToolEnv:
    return ToolEnv(engine=None, state={}, scope_assets=set(scope))


def registry_with(calls: list) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(ToolSpec(name="peek", description="Look at one node.", args=NodeArgs,
                          handler=lambda e, a: calls.append(a.node_id) or ToolOutcome(ok=True, summary={"seen": a.node_id})))
    return reg


def call(name: str, args) -> ToolCallReq:
    return ToolCallReq(id="c1", name=name, arguments=args if isinstance(args, str) else json.dumps(args))


def test_the_toolset_is_exactly_the_spec_list():
    assert set(TOOL_NAMES) == SPEC_TOOLS
    assert set(build_registry().names()) == SPEC_TOOLS


def test_every_tool_schema_is_valid_json_schema_and_named_as_spec():
    reg = build_registry()
    for s in reg.schemas(reg.names()):
        assert s["type"] == "function"
        fn = s["function"]
        assert fn["name"] in SPEC_TOOLS and 0 < len(fn["description"]) <= 300
        jsonschema.Draft202012Validator.check_schema(fn["parameters"])
        assert fn["parameters"]["type"] == "object"


def test_no_tool_args_model_has_an_action_confidence_or_approval_field():
    reg = build_registry()
    for name in reg.names():
        spec = reg.spec(name)
        if spec.terminal:          # submit_proposal names a proposed action: checked by the policy, never executed
            assert {"confidence", "approve", "approval", "authority", "decision"}.isdisjoint(spec.args.model_fields)
            continue
        assert FORBIDDEN.isdisjoint(spec.args.model_fields), name


def test_bad_json_args_is_a_tool_error():
    calls: list = []
    out = registry_with(calls).run(env(), call("peek", "{node_id: house_07"))
    assert not out.ok and "arguments" in out.error and calls == []


def test_args_that_fail_validation_are_a_tool_error():
    calls: list = []
    out = registry_with(calls).run(env(), call("peek", {"node": "house_07"}))
    assert not out.ok and "node_id" in out.error and calls == []


def test_unknown_tool_is_a_tool_error():
    out = registry_with([]).run(env(), call("delete_everything", {}))
    assert not out.ok and "unknown tool" in out.error


def test_out_of_scope_node_is_a_tool_error_not_a_call():
    calls: list = []
    out = registry_with(calls).run(env(), call("peek", {"node_id": "house_99"}))
    assert not out.ok and out.error == "out_of_scope: house_99"
    assert calls == []


def test_in_scope_call_runs_the_handler():
    calls: list = []
    out = registry_with(calls).run(env(), call("peek", {"node_id": "house_07"}))
    assert out.ok and calls == ["house_07"] and out.summary == {"seen": "house_07"}


def test_a_handler_that_raises_is_a_tool_error_not_a_crash():
    reg = ToolRegistry()
    reg.register(ToolSpec(name="boom", description="Fails.", args=NodeArgs,
                          handler=lambda e, a: (_ for _ in ()).throw(RuntimeError("store down"))))
    out = reg.run(env(), call("boom", {"node_id": "house_07"}))
    assert not out.ok and "store down" in out.error


def test_only_offered_tools_can_run():
    calls: list = []
    out = registry_with(calls).run(env(), call("peek", {"node_id": "house_07"}), offered={"note"})
    assert not out.ok and "not offered" in out.error and calls == []


def test_summary_never_contains_a_raw_series():
    series = [230.0 + i * 0.01 for i in range(96)]
    out = ToolOutcome(ok=True, evidence_id="E-1", summary={"channels": {"v": series}})
    text = summarise(out, max_chars=800)
    assert text.startswith('{"evidence_id": "E-1"')
    nums = [t for t in text.replace(",", " ").replace("]", " ").replace("[", " ").split() if t.replace(".", "").isdigit()]
    assert len(nums) <= 6


def test_summary_is_cut_to_max_chars():
    out = ToolOutcome(ok=True, summary={"text": "x" * 5000})
    assert len(summarise(out, max_chars=400)) <= 400


def test_an_error_summary_names_the_error():
    assert "out_of_scope" in summarise(ToolOutcome(ok=False, summary={}, error="out_of_scope: h9"), max_chars=200)


def test_a_summary_cut_to_size_stays_valid_json_and_says_what_was_dropped():
    big = {"node": "house_12", "neighbours": [{"asset_id": f"house_{i:02d}", "meter_id": f"meter:house_{i:02d}",
                                               "relation": "SAME_FEEDER"} for i in range(30)], "zone": "Z-1"}
    text = summarise(ToolOutcome(ok=True, evidence_id="E-9", summary=big), max_chars=400)
    d = json.loads(text)
    assert len(text) <= 400 and d["evidence_id"] == "E-9" and d["node"] == "house_12"
    assert "neighbours" in d["truncated"]
