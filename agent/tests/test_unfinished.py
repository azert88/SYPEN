"""'Not finished yet' (design 5.3): a submission while a check the agent has could still rule out an open cause is
returned once, with those checks named. Never on the last turn, never without budget, at most once."""
from __future__ import annotations

import energymind_contracts as c
from energymind_agent.case.hypotheses import from_strings
from energymind_agent.case.remaining import checks_that_could_rule_out, unfinished_checks

from doubles import PlannerLLM
from env import Env, planner_agent

HYPS = from_strings(["frozen_or_dropout:p", "delay_or_replay:p", "sensor_bias:p", "falsified_reporting:p"])
SUPPORTED = ["frozen_run", "noise_level", "replay_match"]


def test_checks_that_could_rule_out_name_the_useful_unused_checks():
    got = checks_that_could_rule_out(HYPS, SUPPORTED, used=set(), channels=["p"])
    assert "replay_match" in got and got == sorted(got)
    assert checks_that_could_rule_out(HYPS, SUPPORTED, used=set(SUPPORTED), channels=["p"]) == []


def test_no_nudge_when_no_check_could_rule_anything_out():
    assert unfinished_checks(HYPS, SUPPORTED, used=set(SUPPORTED), channels=["p"], checks_left=3, nudges_used=0,
                             nudges_allowed=1, last_turn=False) == []


def test_no_nudge_on_the_last_turn_without_budget_or_once_used():
    kw = dict(used=set(), channels=["p"], nudges_allowed=1)
    assert unfinished_checks(HYPS, SUPPORTED, checks_left=3, nudges_used=0, last_turn=True, **kw) == []
    assert unfinished_checks(HYPS, SUPPORTED, checks_left=0, nudges_used=0, last_turn=False, **kw) == []
    assert unfinished_checks(HYPS, SUPPORTED, checks_left=3, nudges_used=1, last_turn=False, **kw) == []
    assert unfinished_checks(HYPS, SUPPORTED, checks_left=3, nudges_used=0, last_turn=False, **kw)


class SubmitsAtOnce(PlannerLLM):
    """Submits on its very first turn, then behaves like the planner double."""

    def complete(self, messages, tools, **kw):
        if self.calls == 0:
            return self._turn("submit_proposal", {"summary": "submitting before any check", "explanation": "a draft written before any evidence was gathered",
                                                  "proposed_action": "flag_sample"})
        return super().complete(messages, tools, **kw)


def test_a_submission_with_a_useful_check_left_is_returned_once(tmp_path):
    env = Env(tmp_path, truth="frozen_or_dropout", label="measurement_problem", conf=0.99,
              hypotheses=("frozen_or_dropout:p", "delay_or_replay:p", "sensor_bias:p"), channels=("p",))
    holder = []
    agent = planner_agent(lambda: holder[0], env.audit, llm=SubmitsAtOnce(lambda: holder[0]))
    eng = env.engine(agent=agent)
    holder.append(eng)
    res = eng.investigate(env.request)
    nudges = [e for e in env.audit.read() if e["type"] == "agent_not_finished"]
    assert len(nudges) == 1 and nudges[0]["checks"]
    st = eng.snapshot(env.thread)
    assert st["used_checks"] and res.proposal is not None
