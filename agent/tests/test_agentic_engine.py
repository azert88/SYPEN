"""The engine runs the agent loop (plan Task 8)."""
from __future__ import annotations

from doubles import PlannerLLM
from env import Env, effect_actions, planner_agent
from test_quality_and_curation import advisory_env

import energymind_contracts as c


def test_agent_unavailable_flags_only(tmp_path):
    env = Env(tmp_path)
    res = env.engine(agent=None).investigate(env.request)
    p = res.proposal
    assert p.status == "fallback"
    assert {a.action for a in p.proposed_actions} <= {"flag_sample", "request_inspection"}
    assert "agent unavailable" in (res.error or "")
    assert effect_actions(env) <= {"flag_sample"}


def test_a_more_cautious_agent_drops_the_data_repairs(tmp_path):
    env = advisory_env(tmp_path)
    holder: list = []
    agent = planner_agent(lambda: holder[0], env.audit, llm=PlannerLLM(lambda: holder[0],
                                                                       proposed_action="request_inspection"))
    eng = env.engine(agent=agent)
    holder.append(eng)
    res = eng.investigate(env.request)
    acts = {a.action for a in res.proposal.proposed_actions}
    assert not acts & set(c.DATA_REPAIR_ACTIONS)
    assert eng.snapshot(env.thread)["agent_recommendation"]["outcome"] == "narrowed"


def test_the_agent_trace_is_in_the_audit(tmp_path):
    env = Env(tmp_path)
    env.engine().investigate(env.request)
    turns = [r for r in env.audit.read() if r["type"] == "agent_turn"]
    assert turns and turns[-1]["tool"] == "submit_proposal"
    assert env.audit.verify()


class _SubmitTwice(PlannerLLM):
    """Investigates like the planner, then submits a draft with an invented number, then a grounded one."""

    def __init__(self, engine_ref):
        super().__init__(engine_ref, proposed_action="flag_sample")
        self.submits = 0

    def _turn(self, name, args):
        if name != "submit_proposal":
            return super()._turn(name, args)
        from energymind_agent.llm.explainer import must_mention
        self.submits += 1
        eng = self.engine_ref()
        terms = must_mention(eng._inquiry(eng.agent_state()))
        text = ("The meter reads 999 V above its neighbours." if self.submits == 1 else
                "The evidence does not separate the causes; still open or unevaluated: " + ", ".join(terms) + ".")
        return super()._turn(name, {"summary": "Readings flagged pending a person's review.", "explanation": text,
                                    "proposed_action": "flag_sample"})


def test_claim_check_failure_gets_one_repair_turn(tmp_path):
    env = Env(tmp_path)
    holder: list = []
    llm = _SubmitTwice(lambda: holder[0])
    eng = env.engine(agent=planner_agent(lambda: holder[0], env.audit, llm=llm))
    holder.append(eng)
    res = eng.investigate(env.request)
    checks = [r for r in env.audit.read() if r["type"] == "claim_check"]
    assert checks and checks[0]["passed"] is False and checks[0]["repair"] is True
    assert any("999" in f for f in checks[0]["failures"])
    assert llm.submits == 2
    assert res.proposal.explanation.generator == "llm" and res.proposal.explanation.claim_check == "passed"


def test_each_agent_turn_is_a_checkpoint(tmp_path):
    from energymind_agent.engine.common import SimulatedCrash
    env = Env(tmp_path)
    seen = {"n": 0}

    def crash(point):
        if point == "before:investigate":
            seen["n"] += 1
            if seen["n"] == 3:
                raise SimulatedCrash(point)

    try:
        env.engine(crash=crash).investigate(env.request)
    except SimulatedCrash:
        pass
    eng = env.engine()
    mid = eng.snapshot(env.thread)
    assert mid["case_file"]["steps"] == 2                 # two turns saved before the crash
    done_tools = [t["tool"] for t in mid["case_file"]["turns"]]
    res = eng.investigate(env.request)                    # resumes from the checkpoint
    final = eng.snapshot(env.thread)["case_file"]["turns"]
    assert [t["tool"] for t in final][:2] == done_tools    # the saved turns are not redone
    assert res.proposal is not None


def test_measurement_channels_written_as_channel_slash_phase_are_queried_by_channel(tmp_path):
    """The context summary labels channels 'v/L1'; the store is queried by channel name ('v'), phases come back."""
    import energymind_contracts as c
    from energymind_agent.harness.toolset import MeasurementArgs

    class Store:
        def __init__(self):
            self.queries = []

        def measurements(self, q):
            self.queries.append(q)
            return c.MeasurementBatch(series=[], unavailable=[])

    env = Env(tmp_path)
    store = Store()
    eng = env.engine(measurements=store)
    state = eng._initial(env.request, env.thread)
    out = eng.tool_get_measurements(state, MeasurementArgs(node_ids=["H12"], channels=["v/L1", "v/L2", "p"]))
    assert out.ok and store.queries[0].channels == ["v", "p"]


def test_llm_turns_are_scheduled_earliest_deadline_first(tmp_path):
    """Concurrent investigations share one tokens-per-minute budget: the one closest to its deadline goes first."""
    class Recording(PlannerLLM):
        def complete(self, messages, tools, *, tool_choice="auto", priority=1, deadline):
            self.priorities = [*getattr(self, "priorities", []), priority]
            return super().complete(messages, tools, tool_choice=tool_choice, priority=priority, deadline=deadline)

    env = Env(tmp_path)
    holder: list = []
    llm = Recording(lambda: holder[0])
    eng = env.engine(agent=planner_agent(lambda: holder[0], env.audit, llm=llm))
    holder.append(eng)
    eng.investigate(env.request)
    assert set(llm.priorities) == {int(env.request.constraints.deadline.timestamp())}
