"""Every reasoning step is traceable (user report 2026-11-12: "it is not traceable for every checkpoint, it does not
really progress"). The audit log, which the console streams, must say for EACH piece of evidence what it changed, and for
EACH planning decision what was chosen and why, or why the investigation stopped."""
from __future__ import annotations

from env import Env


def _trace(env, kind):
    return [e for e in env.audit.read() if e.get("type") == kind]


def test_each_check_says_which_causes_it_supported_and_ruled_out(tmp_path):
    env = Env(tmp_path)
    res = env.engine().investigate(env.request)
    updates = _trace(env, "hypotheses_updated")
    checks = [x for x in res.proposal.checks_run]
    by_evidence = {u["evidence_id"]: u for u in updates if u.get("evidence_id")}
    for x in checks:
        if x.outcome == "unsupported":
            continue
        u = by_evidence.get(x.evidence_id)
        assert u is not None, f"no trace of what {x.check_id} changed"
        assert u["source"] == x.check_id and u["outcome"] == x.outcome
        assert set(u) >= {"supported", "eliminated", "still_open"}
    eliminated = {h.kind for h in res.proposal.hypotheses if h.status == "eliminated"}
    traced = {k.split(":")[0] for u in updates for k in u["eliminated"]}
    assert eliminated <= traced                         # every ruled-out cause has its moment in the trace


def test_the_starting_causes_are_traced(tmp_path):
    env = Env(tmp_path)
    env.engine().investigate(env.request)
    first = _trace(env, "hypotheses_initial")
    assert first and first[0]["causes"] and first[0]["source"] == "verdict"


def test_each_planning_decision_says_what_and_why_and_the_stop_says_why(tmp_path):
    env = Env(tmp_path)
    res = env.engine().investigate(env.request)
    plans = _trace(env, "plan")
    runs = [p for p in plans if p["next"] == "run_check"]
    assert len(runs) == res.checks_used
    assert all(p["check"] and p["reason"] and p["chosen_by"] in ("rules", "llm") for p in runs)
    stops = [p for p in plans if p["next"] != "run_check"]
    assert stops and stops[-1]["reason"]
