"""The Groq layer: a client that fails safe, a data-minimised packet, a planner that only chooses among candidates,
and an explainer whose text is published only after every number and identifier is checked (plan Task 15)."""
from __future__ import annotations

import json
from datetime import timedelta
from types import SimpleNamespace

import energymind_contracts as c
import groq
import httpx
import pytest
from energymind_agent.infra.clock import FakeClock
from energymind_agent.infra.config import Settings
from energymind_agent.llm.client import CircuitBreaker, GroqLLM, LLMUnavailable
from pydantic import BaseModel

from helpers import NOW

REQ = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


class Tiny(BaseModel):
    answer: str


def ok(content: str, finish="stop", pt=1200, ct=150):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct))


class FakeGroq:
    """Scripted stand-in for the Groq SDK client: each item is a response, an exception, or a callable."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0) if self.script else RuntimeError("script exhausted")
        if isinstance(item, BaseException):
            raise item
        return item() if callable(item) else item


def status_error(code, headers=None):
    resp = httpx.Response(code, request=REQ, headers=headers or {})
    cls = {400: groq.BadRequestError, 401: groq.AuthenticationError, 429: groq.RateLimitError,
           500: groq.InternalServerError}[code]
    return cls(f"http {code}", response=resp, body=None)


def make(*script, **kw):
    clock = FakeClock(NOW)
    slept = []

    def sleep(s):
        slept.append(s)
        clock.advance(s)
    client = FakeGroq(*script)
    llm = GroqLLM(Settings(groq_api_key="gsk_test_secret"), clock, client=client, sleep=sleep, **kw)
    return llm, client, clock, slept


def run(llm, clock, deadline_s=60):
    return llm.structured(Tiny, "system", "user", purpose="test", deadline=clock.now() + timedelta(seconds=deadline_s))


# ---------------- client ----------------
def test_a_strict_json_schema_request_is_sent_and_the_answer_is_parsed():
    llm, client, clock, _ = make(ok('{"answer": "yes"}'))
    r = run(llm, clock)
    kw = client.calls[0]
    assert r.obj == Tiny(answer="yes") and r.model == "openai/gpt-oss-120b"
    assert kw["temperature"] == 0 and kw["include_reasoning"] is False and kw["reasoning_effort"] == "low"
    assert kw["max_completion_tokens"] == 2000
    rf = kw["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"]["additionalProperties"] is False
    assert (r.prompt_tokens, r.completion_tokens) == (1200, 150)


def test_a_400_is_not_retried_and_the_fallback_model_is_tried():
    llm, client, clock, slept = make(status_error(400), ok('{"answer": "ok"}'))
    r = run(llm, clock)
    assert r.model == "openai/gpt-oss-20b" and len(client.calls) == 2 and slept == []


def test_a_429_honours_retry_after():
    llm, client, clock, slept = make(status_error(429, {"retry-after": "2"}), ok('{"answer": "ok"}'))
    assert run(llm, clock).obj.answer == "ok" and slept == [2.0] and len(client.calls) == 2


def test_connection_errors_are_retried_then_the_fallback_model_is_used():
    err = groq.APIConnectionError(request=REQ)
    llm, client, clock, _ = make(err, err, err, ok('{"answer": "ok"}'))
    r = run(llm, clock)
    assert r.model == "openai/gpt-oss-20b" and [k["model"] for k in client.calls] == ["openai/gpt-oss-120b"] * 3 + ["openai/gpt-oss-20b"]


def test_truncated_output_switches_model_without_retry():
    llm, client, clock, _ = make(ok('{"answer": "cut', finish="length"), ok('{"answer": "ok"}'))
    assert run(llm, clock).model == "openai/gpt-oss-20b" and len(client.calls) == 2


def test_invalid_json_switches_model():
    llm, client, clock, _ = make(ok("not json"), ok('{"answer": "ok"}'))
    assert run(llm, clock).model == "openai/gpt-oss-20b"


def test_an_answer_that_violates_the_schema_is_not_trusted():
    llm, _, clock, _ = make(ok('{"wrong": 1}'), ok('{"also": "wrong"}'))
    with pytest.raises(LLMUnavailable):
        run(llm, clock)


def test_all_models_failing_raises_llm_unavailable():
    llm, _, clock, _ = make(status_error(401), status_error(401))
    with pytest.raises(LLMUnavailable):
        run(llm, clock)


def test_the_client_never_waits_past_the_deadline():
    llm, client, clock, slept = make(status_error(429, {"retry-after": "30"}), ok('{"answer": "ok"}'))
    with pytest.raises(LLMUnavailable):
        run(llm, clock, deadline_s=5)                   # a 30 s wait would overshoot a 5 s deadline
    assert slept == [] and len(client.calls) == 1


def test_the_per_call_timeout_is_capped_by_the_remaining_time():
    llm, client, clock, _ = make(ok('{"answer": "ok"}'))
    run(llm, clock, deadline_s=4)
    assert client.calls[0]["timeout"] == pytest.approx(4.0, abs=0.5)
    llm, client, clock, _ = make(ok('{"answer": "ok"}'))
    run(llm, clock, deadline_s=100)
    assert client.calls[0]["timeout"] == 10


def test_the_breaker_opens_after_five_failures_and_recovers_after_a_minute():
    llm, client, clock, _ = make(*[status_error(401)] * 10, ok('{"answer": "back"}'))
    for _ in range(5):
        with pytest.raises(LLMUnavailable):
            run(llm, clock)
    n = len(client.calls)
    with pytest.raises(LLMUnavailable, match="circuit"):
        run(llm, clock)
    assert len(client.calls) == n                       # no call while the circuit is open
    clock.advance(61)
    assert run(llm, clock).obj.answer == "back"


def test_circuit_breaker_unit():
    clock = FakeClock(NOW)
    b = CircuitBreaker(threshold=3, open_s=60, clock=clock)
    for _ in range(2):
        b.failure()
    assert not b.is_open()
    b.failure()
    assert b.is_open()
    clock.advance(61)
    assert not b.is_open()
    b.success()
    b.failure()
    assert not b.is_open()


def test_the_api_key_never_appears_in_a_repr_or_a_log_line(caplog):
    s = Settings(groq_api_key="gsk_test_secret")
    llm, _, clock, _ = make(ok('{"answer": "ok"}'))
    run(llm, clock)
    assert "gsk_test_secret" not in repr(s) and "gsk_test_secret" not in str(s) and "gsk_test_secret" not in repr(llm)
    assert "gsk_test_secret" not in caplog.text and s.groq_api_key.get_secret_value() == "gsk_test_secret"


def test_llm_is_off_only_when_explicitly_switched_off():
    from energymind_agent.infra.config import build_llm
    with pytest.raises(RuntimeError):                                       # required by default: fail closed
        build_llm(Settings(_env_file=None, groq_api_key=None), FakeClock(NOW))
    assert build_llm(Settings(_env_file=None, groq_api_key=None, llm_required=False), FakeClock(NOW)) is None
    assert build_llm(Settings(_env_file=None, groq_api_key="k", llm_enabled=False), FakeClock(NOW)) is None
    assert build_llm(Settings(_env_file=None, groq_api_key="k"), FakeClock(NOW)) is not None


# ---------------- schemas: the LLM cannot carry authority ----------------
def test_the_llm_output_schemas_cannot_carry_actions_confidence_or_authority():
    for model in (c.PlannerDecision, c.ExplanationDraft):
        names = " ".join(model.model_fields).lower() + " " + json.dumps(model.model_json_schema()).lower()
        for banned in ("authority", "confidence", "proposed_action", "action_hash", "approve"):
            assert banned not in names, (model.__name__, banned)
