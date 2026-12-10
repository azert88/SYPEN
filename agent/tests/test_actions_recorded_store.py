"""The ranked actions and their values on the RECORDED demo store (26 November 2026, demo/store): real checkpoints of
real investigations, replayed through the current proposal builder without any model call. Nothing here is invented:
what the recorded evidence supports is proposed and priced, and what it does not support is not."""
from __future__ import annotations

import math
import shutil
from datetime import timedelta
from pathlib import Path

import pytest

import energymind_contracts as c
from energymind_agent.case import field_actions as FA
from energymind_agent.case.proposal_builder import build_proposal
from energymind_agent.coordination.policy import load_policy
from energymind_agent.coordination.scope import HmacScope
from energymind_agent.engine import Engine
from energymind_agent.infra.audit import JsonlAudit
from energymind_agent.infra.checkpointing import make_checkpointer
from energymind_agent.infra.clock import FakeClock
from energymind_agent.infra.gateway import Ports
from energymind_agent.infra.store import Store

from helpers import NOW, POLICY_PATH

DEMO = Path(__file__).resolve().parents[2] / "demo" / "store" / "agent"
pytestmark = pytest.mark.skipif(not (DEMO / "agent.db").exists(), reason="no recorded demo store")


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    for name in ("agent.db", "agent.graph.sqlite", "audit.jsonl"):
        shutil.copy(DEMO / name, d / name)
    clock = FakeClock(NOW)
    store, policy = Store(d / "agent.db"), load_policy(POLICY_PATH)
    eng = Engine(Ports(), store, clock, JsonlAudit(d / "audit.jsonl", clock), policy, HmacScope(b"x", clock),
                 checkpointer=make_checkpointer(str(d / "agent.graph.sqlite")), agent=None)
    cases = {}
    for thread, _, _ in store.list_investigations(["awaiting_approval"]):
        st = eng.snapshot(thread)
        inq = eng._inquiry(st)
        # the case as recorded, offered today's vocabulary of actions (the recording predates policy-1.5)
        cons = inq.request.constraints.model_copy(update={
            "allowed_actions": [a.value for a in c.ActionType], "policy_version": policy["version"]})
        inq.request = inq.request.model_copy(update={"constraints": cons})
        cases[thread] = (inq, st)
    return cases, policy


def propose(inq, st, policy):
    return build_proposal(inq, policy, NOW, trace_id="T-demo", proposal_id="P-demo", language="en",
                          explanation=c.Proposal.model_validate(st["proposal"]).explanation)


def test_the_recording_is_there_and_readable(recorded):
    cases, _ = recorded
    assert len(cases) >= 5


def test_every_recorded_case_gets_a_valid_proposal_with_the_detectors_label_untouched(recorded):
    cases, policy = recorded
    for thread, (inq, st) in cases.items():
        p = propose(inq, st, policy)
        v = inq.primary
        assert c.proposal_violations(p, inq.request) == [] and p.status != "fallback", thread
        assert p.verdict_label == v.label and p.confidence == v.confidence
        assert [r.rank for r in p.ranked_actions] == list(range(1, len(p.ranked_actions) + 1))


def test_the_recorded_outage_gets_a_crew_and_a_notice_priced_from_its_own_footprint_and_window(recorded):
    cases, policy = recorded
    thread = next(t for t in cases if t.endswith("-2-0003-1"))
    inq, st = cases[thread]
    p = propose(inq, st, policy)
    r = {x.action: x for x in p.ranked_actions}
    assert {"dispatch_crew", "notify_customers"} <= set(r)
    fp_id, rec = next((k, v) for k, v in st["evidence"].items() if v["produced_by"] == "footprint")
    incident = inq.request.incident
    span = max(x.end for x in incident.verdicts) - min(x.start for x in incident.verdicts)
    steps = max(1, math.ceil(span / timedelta(minutes=15)))
    expected = rec["summary"]["alarming"] * steps * 15
    for name in ("dispatch_crew", "notify_customers"):
        v = r[name].value
        assert v.computable and v.unit == "customer_minutes" and v.amount == expected and v.claim_check == "passed"
        assert fp_id in v.evidence_ids and set(v.evidence_ids) <= set(st["evidence"]) | set(st["evidence_ids"])
        assert r[name].authority == "human" and r[name].work_order.where == inq.primary.node_id
    assert "flag_sample" in r                                         # the safe actions are still there, after the value


def test_the_other_recorded_cases_get_no_field_action_and_no_invented_value(recorded):
    cases, policy = recorded
    for thread, (inq, st) in cases.items():
        if thread.endswith("-2-0003-1"):
            continue
        p = propose(inq, st, policy)
        assert {a.action for a in p.proposed_actions}.isdisjoint(c.FIELD_ACTIONS), thread
        assert p.case_value is None                                   # a fault is still open: no dispatch was avoided
        for ranked in p.ranked_actions:
            assert ranked.value.computable is False and ranked.value.amount is None and ranked.value.reason


def test_replaying_a_recorded_case_gives_the_same_ranking_every_time(recorded):
    cases, policy = recorded
    for inq, st in cases.values():
        first = [x.model_dump_json() for x in propose(inq, st, policy).ranked_actions]
        assert first == [x.model_dump_json() for x in propose(inq, st, policy).ranked_actions]


def test_the_recorded_case_gives_nothing_without_the_evidence_it_rests_on(recorded):
    cases, policy = recorded
    thread = next(t for t in cases if t.endswith("-2-0003-1"))
    inq, st = cases[thread]
    stripped = FA.facts_of(inq, 15)
    no_footprint = stripped.__class__(**{**stripped.__dict__, "notes": {}})
    assert FA.V.compute("outage_customer_minutes", no_footprint, FA.ACTIONS.value)["computable"] is False
    bare = stripped.__class__(**{**stripped.__dict__, "notes": {}, "laws": ()})
    assert FA.select(FA.ACTIONS, bare, inq.hyps) == []                # the cause alone proposes nothing
    assert {p.action for p in FA.select(FA.ACTIONS, stripped, inq.hyps)} >= {"dispatch_crew", "notify_customers"}
