"""The real Groq model drives one investigation through the real loop and tools, over the test world (fake grid
services). It shows the LLM choosing tools and concluding; the grid data are the test doubles', not the dataset."""
from __future__ import annotations

import pytest
import yaml

from doubles import FakeGrid
from env import Env, planner_agent
from energymind_agent.harness.groq_client import GroqLLM, KeySlot, groq_transport
from energymind_agent.harness.wiring import api_keys
from energymind_agent.harness.ratelimit import RateLimiter
from energymind_agent.infra.config import Settings
from energymind_agent.infra.paths import REPO_ROOT

pytestmark = pytest.mark.live


def test_the_real_model_investigates_and_concludes(tmp_path):
    s = Settings()
    keys = api_keys(s.groq_api_key.get_secret_value() if s.groq_api_key else None,
                    s.groq_api_keys.get_secret_value() if s.groq_api_keys else None)
    if not keys:
        pytest.skip("GROQ_API_KEY / GROQ_API_KEYS not set")
    cfg = yaml.safe_load((REPO_ROOT / "agent" / "configs" / "agent.yaml").read_text(encoding="utf-8"))["llm"]
    # the same key pool the platform's agent rotates over (harness/wiring.py), not the first key alone
    llm = GroqLLM(cfg, slots=[KeySlot(k, RateLimiter(cfg["assumed_tpm"], cfg["assumed_rpd"]),
                                      groq_transport(k, float(cfg["timeout_s"]))) for k in keys])
    env = Env(tmp_path, deadline_s=900)
    holder: list = []
    # the fake grid gives intake the same neighbours the fake checks answer for (review 2026-12-09: without it the
    # model was told "no neighbours" while the neighbour check answered)
    eng = env.engine(agent=planner_agent(lambda: holder[0], env.audit, llm=llm), language="en", grid=FakeGrid())
    holder.append(eng)
    res = eng.investigate(env.request)
    trace = eng.trace_of(env.thread)
    tools = [t["tool"] for t in trace["turns"]]
    print("\nTOOLS:", tools)
    for t in trace["turns"]:
        print(f"- turn {t['n']} {t['tool']} {t['args']} -> {str(t['result_summary'])[:160]}")
    print("RECOMMENDATION:", trace["recommendation"])
    print("EXPLANATION:", res.proposal.explanation.generator, res.proposal.explanation.text[:600])
    import json
    out = tmp_path / "live_trace.json"        # a run never rewrites the committed results/agent/live_trace.json
    print("TRACE:", out)
    out.write_text(json.dumps({"note": "live Groq model, test-double grid services", "trace": trace,
                               "actions": [a.action for a in res.proposal.proposed_actions],
                               "explanation": res.proposal.explanation.model_dump(mode="json")},
                              indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    assert tools and len(set(tools)) >= 2              # it looked at more than one thing
    assert res.proposal is not None
    assert env.audit.verify()
