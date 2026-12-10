"""The agent loop (plan Task 7): one LLM turn per step, the tool the LLM chose runs, the budget forces a conclusion,
an unavailable LLM ends the case honestly. The LLM here is a test double that replays a fixed list of turns: it stands
in for Groq only in these tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from energymind_agent.harness.case_file import CaseFile
from energymind_agent.harness.groq_client import LLMTurn, ToolCallReq
from energymind_agent.harness.loop import AgentLoop, StepResult
from energymind_agent.harness.spec import AgentSpec, load_specs
from energymind_agent.harness.tools import ToolEnv, ToolOutcome
from energymind_agent.harness.toolset import build_registry
from energymind_agent.infra.audit import JsonlAudit
from energymind_agent.infra.clock import SystemClock
from energymind_agent.llm.client import LLMUnavailable

AGENT_DIR = Path(__file__).resolve().parents[1]

DRAFT = {"summary": "The voltage sensor of house_07 reads 9 V high; the grid is fine.",
         "explanation": "L6 and L7 were violated on evidence E-L1 while every neighbour stayed normal; sensor_bias "
                        "and service_connection_fault stay open.",
         "proposed_action": "request_inspection", "open_causes": ["sensor_bias", "service_connection_fault"],
         "evidence_ids": ["E-L1"]}


def tc(name, args, i=0):
    return ToolCallReq(id=f"call-{i}", name=name, arguments=json.dumps(args))


class ReplayLLM:
    """Test double: returns the given turns in order and records what it was offered."""

    def __init__(self, turns):
        self.turns, self.offered, self.messages, self.choices = list(turns), [], [], []

    def complete(self, messages, tools, *, tool_choice="auto", priority=1, deadline):
        self.offered.append([t["function"]["name"] for t in tools])
        self.messages.append(messages)
        self.choices.append(tool_choice)
        item = self.turns.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeEngine:
    """Stands in for the Engine's tool_* methods: records calls, moves one hypothesis like a law screen would."""

    def __init__(self):
        self.calls = []

    def tool_evaluate_laws(self, state, args):
        self.calls.append(("evaluate_laws", args.node_id))
        state["hyps"] = [{**h, "status": "eliminated"} if h["kind"] == "grid_voltage_event" else h for h in state["hyps"]]
        return ToolOutcome(ok=True, evidence_id="E-L1", summary={"L6_branch_kvl": "violated"})

    def tool_note(self, state, args):
        self.calls.append(("note", args.text))
        return ToolOutcome(ok=True, summary={"noted": True})

    def tool_get_node_context(self, state, args):
        self.calls.append(("get_node_context", args.node_id))
        return ToolOutcome(ok=True, summary={"neighbours": ["house_08"]})


def turn(*calls, content=None, tokens=(500, 50)):
    return LLMTurn(content=content, reasoning="considering the voltage laws", tool_calls=list(calls),
                   prompt_tokens=tokens[0], completion_tokens=tokens[1], model="m", latency_ms=5)


def setup(tmp_path, llm, **spec_kw):
    spec = AgentSpec(name="investigator", model="m", prompt_file="investigator.md", tools=build_registry().names(),
                     max_turns=spec_kw.get("max_turns", 6), max_total_tokens=spec_kw.get("max_total_tokens", 60000),
                     deadline_s=600, per_call_token_cap=spec_kw.get("per_call_token_cap", 7000))
    audit = JsonlAudit(tmp_path / "audit.jsonl", SystemClock())
    loop = AgentLoop(spec, llm, build_registry(), audit, prompts_dir=AGENT_DIR / "energymind_agent" / "llm" / "prompts")
    state = {"incident_id": "I-1", "hyps": [{"kind": "grid_voltage_event", "status": "open"},
                                            {"kind": "sensor_bias", "status": "open"}]}
    case = CaseFile(incident_id="I-1", brief={"node_id": "house_07", "label": "unresolved", "confidence": 0.45})
    env = ToolEnv(engine=FakeEngine(), state=state, scope_assets={"house_07", "house_08"})
    return loop, case, env, audit


def run(loop, case, env, n=10) -> StepResult:
    for _ in range(n):
        r = loop.step(case, env, deadline=1e12)
        if r.done:
            return r
    raise AssertionError("loop did not finish")


def test_each_step_runs_the_tool_the_llm_chose(tmp_path):
    llm = ReplayLLM([turn(tc("evaluate_laws", {"node_id": "house_07"})), turn(tc("submit_proposal", DRAFT))])
    loop, case, env, _ = setup(tmp_path, llm)
    r = run(loop, case, env)
    assert r.proposal_draft["proposed_action"] == "request_inspection"
    assert env.engine.calls == [("evaluate_laws", "house_07")]
    assert [t.tool for t in case.turns] == ["evaluate_laws", "submit_proposal"]
    assert case.turns[0].evidence_id == "E-L1" and case.turns[0].reasoning == "considering the voltage laws"


def test_llm_text_cannot_change_a_hypothesis_status(tmp_path):
    llm = ReplayLLM([turn(tc("note", {"text": "sensor_bias is ruled out"}), content="sensor_bias is ruled out"),
                     turn(tc("submit_proposal", DRAFT))])
    loop, case, env, _ = setup(tmp_path, llm)
    run(loop, case, env)
    assert {h["kind"]: h["status"] for h in env.state["hyps"]}["sensor_bias"] == "open"


def test_the_tool_result_is_shown_to_the_llm_on_the_next_turn(tmp_path):
    llm = ReplayLLM([turn(tc("evaluate_laws", {"node_id": "house_07"})), turn(tc("submit_proposal", DRAFT))])
    loop, case, env, _ = setup(tmp_path, llm)
    run(loop, case, env)
    second = json.dumps(llm.messages[1])
    assert "E-L1" in second and "L6_branch_kvl" in second
    assert "eliminated" in second           # the hypothesis table reflects the harness-applied evidence


def test_a_bad_tool_call_is_answered_and_the_loop_continues(tmp_path):
    llm = ReplayLLM([turn(tc("evaluate_laws", {"node_id": "house_99"})), turn(tc("submit_proposal", DRAFT))])
    loop, case, env, _ = setup(tmp_path, llm)
    r = run(loop, case, env)
    assert r.proposal_draft and env.engine.calls == []
    assert not case.turns[0].ok and "out_of_scope" in case.turns[0].result_summary
    assert "out_of_scope" in json.dumps(llm.messages[1])


def test_a_turn_without_a_tool_call_is_recorded_and_nudged(tmp_path):
    llm = ReplayLLM([turn(content="Let me think about the neighbours first."), turn(tc("submit_proposal", DRAFT))])
    loop, case, env, _ = setup(tmp_path, llm)
    run(loop, case, env)
    assert case.turns[0].tool is None and case.turns[0].content.startswith("Let me think")
    assert "submit_proposal" in json.dumps(llm.messages[1][-1])


def test_budget_end_forces_submit_only(tmp_path):
    llm = ReplayLLM([turn(tc("note", {"text": f"n{i}"}, i)) for i in range(3)] + [turn(tc("submit_proposal", DRAFT))])
    loop, case, env, _ = setup(tmp_path, llm, max_turns=4)
    r = run(loop, case, env)
    assert r.proposal_draft is not None
    assert llm.offered[-1] == ["submit_proposal"]
    assert llm.choices[-1] == {"type": "function", "function": {"name": "submit_proposal"}}
    assert all(len(o) > 1 for o in llm.offered[:-1])


def test_token_budget_end_also_forces_submit_only(tmp_path):
    llm = ReplayLLM([turn(tc("note", {"text": "a"}), tokens=(9000, 500)), turn(tc("submit_proposal", DRAFT))])
    loop, case, env, _ = setup(tmp_path, llm, max_total_tokens=12000, per_call_token_cap=7000)
    run(loop, case, env)
    assert llm.offered[-1] == ["submit_proposal"]


def test_still_no_proposal_after_the_forced_turn_is_unavailable(tmp_path):
    llm = ReplayLLM([turn(content="I refuse.")])
    loop, case, env, _ = setup(tmp_path, llm, max_turns=1)
    r = loop.step(case, env, deadline=1e12)
    assert r.done and r.proposal_draft is None and "no proposal" in r.unavailable_reason


def test_quota_exhausted_midway_ends_agent_unavailable_with_evidence_kept(tmp_path):
    llm = ReplayLLM([turn(tc("evaluate_laws", {"node_id": "house_07"})), LLMUnavailable("deadline: budget back in 50s")])
    loop, case, env, _ = setup(tmp_path, llm)
    r = run(loop, case, env)
    assert r.done and r.proposal_draft is None and "deadline" in r.unavailable_reason
    assert case.turns[0].evidence_id == "E-L1"
    assert {h["kind"]: h["status"] for h in env.state["hyps"]}["grid_voltage_event"] == "eliminated"


def test_render_stays_under_cap_with_40_tool_results(tmp_path):
    case = CaseFile(incident_id="I-1", brief={"node_id": "house_07"})
    for i in range(40):
        case.record_result(tool="get_measurements", args={"node_ids": ["house_07"]}, ok=True,
                           summary='{"evidence_id": "E%d", "v": {"median": 231.2}}' % i + " " * 300, evidence_id=f"E{i}")
    text = case.render({"hyps": [{"kind": "sensor_bias", "status": "open"}]}, max_tokens=2500)
    assert len(text) // 4 <= 2500
    assert "E39" in text                       # the newest results are kept, the oldest dropped first


def test_every_turn_is_in_the_audit_chain_and_chain_verifies(tmp_path):
    llm = ReplayLLM([turn(tc("evaluate_laws", {"node_id": "house_07"})), turn(tc("submit_proposal", DRAFT))])
    loop, case, env, audit = setup(tmp_path, llm)
    run(loop, case, env)
    turns = [r for r in audit.read() if r["type"] == "agent_turn"]
    assert [t["tool"] for t in turns] == ["evaluate_laws", "submit_proposal"]
    assert audit.verify()


def test_case_file_round_trips_through_json_for_checkpoints(tmp_path):
    llm = ReplayLLM([turn(tc("evaluate_laws", {"node_id": "house_07"})), turn(tc("submit_proposal", DRAFT))])
    loop, case, env, _ = setup(tmp_path, llm)
    run(loop, case, env)
    again = CaseFile.model_validate_json(case.model_dump_json())
    assert again == case


def test_agent_specs_load_from_config():
    specs = load_specs(AGENT_DIR / "configs" / "agents.yaml", llm_cfg={"model": "openai/gpt-oss-120b"})
    inv = specs["investigator"]
    assert inv.model == "openai/gpt-oss-120b" and "submit_proposal" in inv.tools
    assert set(inv.tools) <= set(build_registry().names())
    assert (AGENT_DIR / "energymind_agent" / "llm" / "prompts" / inv.prompt_file).exists()


def test_the_prompt_names_no_node_and_no_scripted_answer():
    text = (AGENT_DIR / "energymind_agent" / "llm" / "prompts" / "investigator.md").read_text(encoding="utf-8")
    import re
    assert not re.search(r"house_\d+|H\d{2}\b|meter:", text)
    assert "submit_proposal" in text


def test_little_time_left_forces_submit_only(tmp_path):
    """When the deadline leaves room for about one paced LLM call, the agent must conclude rather than time out."""
    llm = ReplayLLM([turn(tc("submit_proposal", DRAFT))])
    loop, case, env, _ = setup(tmp_path, llm)
    import time
    r = loop.step(case, env, deadline=time.monotonic() + loop.spec.finish_reserve_s / 2)
    assert llm.offered[-1] == ["submit_proposal"] and r.proposal_draft is not None


def test_plenty_of_time_offers_every_tool(tmp_path):
    llm = ReplayLLM([turn(tc("note", {"text": "a"}))])
    loop, case, env, _ = setup(tmp_path, llm)
    import time
    loop.step(case, env, deadline=time.monotonic() + loop.spec.finish_reserve_s * 10)
    assert len(llm.offered[-1]) > 1


def test_each_audited_turn_carries_its_result_summary_for_the_live_page(tmp_path):
    llm = ReplayLLM([turn(tc("evaluate_laws", {"node_id": "house_07"})), turn(tc("submit_proposal", DRAFT))])
    loop, case, env, audit = setup(tmp_path, llm)
    run(loop, case, env)
    first = next(r for r in audit.read() if r["type"] == "agent_turn")
    assert "E-L1" in first["result"] and "L6_branch_kvl" in first["result"]


# ---------------------------------------------------------------- the house on the grid (plan 2026-12-09, Task 4)
_EX = Path(__file__).resolve().parents[2] / "contracts" / "examples"


def _full_context():
    from energymind_agent.case.context_intake import parse_node_context
    ctx, _ = parse_node_context(json.loads((_EX / "26_node_context.json").read_text(encoding="utf-8")))
    return ctx


def test_the_case_file_shows_the_context_intake_already_has():
    text = CaseFile(incident_id="I-1", brief={"node_id": "H12"}).render(
        {"context": _full_context().model_dump(mode="json"), "context_source": "node_context"}, 2500)
    head = text.split("## Tool results")[0]
    assert "## The house on the grid" in head
    assert "H13 (independent)" in head and "meter:J1" in head and "meter:H12" in head
    assert "H11 (independent)" not in head and "H11" in head      # it shares H12's gateway gw-7: no independent witness
    assert "P7 (independent)" not in head                 # an inferred neighbour with no own meter is no witness


def test_a_verdict_only_context_says_nothing_is_known():
    from energymind_agent.case.context_intake import from_verdict
    from helpers import verdict
    text = CaseFile(incident_id="I-1", brief={}).render(
        {"context": from_verdict(verdict()).model_dump(mode="json"), "context_source": "verdict_only"}, 2500)
    assert "no grid context" in text and "neighbours: none" not in text


def test_a_large_context_stays_short_and_keeps_the_causes():
    ctx = _full_context()
    many = [ctx.neighbours[0].model_copy(update={"asset_id": f"H{k:02d}", "meter_id": f"meter:H{k:02d}"})
            for k in range(20, 60)]
    big = ctx.model_copy(update={"neighbours": many})
    text = CaseFile(incident_id="I-1", brief={}).render(
        {"context": big.model_dump(mode="json"), "context_source": "node_context",
         "hyps": [{"kind": "sensor_bias", "status": "open"}]}, 2500)
    section = text.split("## The house on the grid")[1].split("##")[0]
    assert len(section) <= 600 and "+34 more" in section and "sensor_bias: open" in text


# ---------------------------------------------------------------- what the explanation must name (plan 2026-12-09 follow-up)
def test_the_case_file_lists_what_the_explanation_must_name():
    text = CaseFile(incident_id="I-1", brief={}).render(
        {"must_mention": ["sensor_bias", "neighbour_pv_consistency"]}, 2500)
    head = text.split("## Tool results")[0]
    assert "## Your explanation must name" in head
    assert "sensor_bias" in head and "neighbour_pv_consistency" in head
    assert "## Your explanation must name" not in CaseFile(incident_id="I-1", brief={}).render({}, 2500)


def test_the_model_is_shown_every_term_the_claim_check_will_require(tmp_path):
    from doubles import PlannerLLM
    from env import Env, planner_agent
    from energymind_agent.llm.explainer import must_mention

    class Recording(PlannerLLM):
        seen: list[str] = []

        def complete(self, messages, tools, **kw):
            self.seen += [m["content"] for m in messages if m["role"] == "user" and "## Causes" in m["content"]][-1:]
            return super().complete(messages, tools, **kw)

    env = Env(tmp_path)
    holder: list = []
    llm = Recording(lambda: holder[0], proposed_action="request_inspection")
    eng = env.engine(agent=planner_agent(lambda: holder[0], env.audit, llm=llm))
    holder.append(eng)
    eng.investigate(env.request)
    st = eng.snapshot(env.thread)
    required = must_mention(eng._inquiry(st))
    assert "## Your explanation must name" in llm.seen[-1]
    section = llm.seen[-1].split("## Your explanation must name")[1].split("##")[0]
    assert required and all(term in section for term in required)
