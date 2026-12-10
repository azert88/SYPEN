"""LIVE tests against the real Groq API. No scripted answers: the production prompts, packet builder, planner, explainer
and engine run with a real model. Skipped only when no GROQ_API_KEY is configured (env or .env).

    pytest tests/test_live_groq.py
"""
from __future__ import annotations

import re
from datetime import timedelta

import energymind_contracts as c
import pytest
from energymind_agent.infra.clock import SystemClock
from energymind_agent.infra.config import Settings, build_llm
from energymind_agent.llm.client import GroqLLM
from energymind_agent.llm.explainer import draft_explanation
from energymind_agent.llm.packet import build_packet
from energymind_agent.llm.planner import choose_check

from env import Env, effect_actions
from helpers import NOW
from test_llm_nodes import i17_inquiry

SETTINGS = Settings()
pytestmark = [pytest.mark.live,
              pytest.mark.skipif(SETTINGS.groq_api_key is None, reason="no GROQ_API_KEY configured")]

CANDIDATES = [("neighbour_voltage_consistency", {"grid_voltage_event", "outage"}),
              ("upstream_voltage_consistency", {"grid_voltage_event"})]


@pytest.fixture(scope="module")
def llm():
    # real clock and real sleeping: Retry-After and rate limits are handled for real
    return GroqLLM(SETTINGS, SystemClock())


def deadline():
    return SystemClock().now() + timedelta(seconds=90)


@pytest.mark.parametrize("model", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
def test_each_model_answers_both_strict_schemas(model):
    solo = GroqLLM(SETTINGS.model_copy(update={"llm_model": model, "llm_fallback_model": model}), SystemClock())
    inq = i17_inquiry()
    plan = choose_check(solo, build_packet(inq, candidates=CANDIDATES), [cid for cid, _ in CANDIDATES],
                        allow_stop=False, deadline=deadline())
    assert plan.valid and plan.check_id in dict(CANDIDATES) and plan.result.model == model
    assert plan.result.prompt_tokens > 0 and plan.result.completion_tokens > 0
    out = draft_explanation(solo, inq, build_packet(inq), "fr", deadline=deadline())
    assert out.result is not None and out.result.model == model       # a schema-valid answer came back


def test_a_real_planner_chooses_a_real_candidate(llm):
    inq = i17_inquiry()
    ch = choose_check(llm, build_packet(inq, candidates=CANDIDATES), [cid for cid, _ in CANDIDATES], allow_stop=False,
                      deadline=deadline())
    assert ch.valid and ch.check_id in dict(CANDIDATES)


def test_real_explanations_are_either_verified_or_rejected_never_published_unchecked(llm):
    inq = i17_inquiry()
    accepted = 0
    for _ in range(3):
        out = draft_explanation(llm, inq, build_packet(inq), "fr", deadline=deadline())
        if out.explanation is not None:
            accepted += 1
            e = out.explanation
            assert e.generator == "llm" and e.claim_check == "passed" and "N1" not in e.text
            assert not re.search(r"\bfraud\w*|\bvol\b|\btheft", e.text, re.I)
        else:
            assert out.reasons                                 # a rejection always says why
    print(f"\nreal explanations accepted by the claim checker: {accepted}/3")
    assert accepted >= 1, "the real model never produced an explanation the claim checker accepts: tune explain_v1"






def test_live_arabic_explanation_passes_or_falls_back(llm):
    inq = i17_inquiry()
    out = draft_explanation(llm, inq, build_packet(inq), "ar", deadline=deadline())
    if out.explanation is not None:
        assert out.explanation.language == "ar" and out.explanation.claim_check == "passed"
        assert any("\u0600" <= ch <= "\u06ff" for ch in out.explanation.text)
    else:
        assert out.reasons                     # rejected for a stated reason: the template is used instead
