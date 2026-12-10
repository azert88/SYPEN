"""The agent's Groq client: header-driven rate limiting, 429 handling, deadlines (plan Task 5). Offline: a fake transport
stands in for the HTTP call; the live round trip is test_groq_live.py."""
from __future__ import annotations

import threading

import pytest

from energymind_agent.harness.groq_client import GroqLLM, RateLimited, RawReply
from energymind_agent.harness.ratelimit import RateLimiter, parse_duration
from energymind_agent.llm.client import LLMUnavailable

CFG = {"model": "openai/gpt-oss-120b", "fallback_model": "qwen/qwen3.8-27b", "reasoning_effort": "medium",
       "assumed_tpm": 8000, "assumed_rpd": 1000, "max_wait_s": 90, "temperature": 0.2,
       "max_completion_tokens": 2048, "transient_retries": 3, "timeout_s": 60}


class FakeTime:
    def __init__(self):
        self.t = 1000.0
        self.slept: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def reply(tool=None, *, remaining_tokens="7000", reset_tokens="2.5s", prompt=100, completion=20):
    msg = {"role": "assistant", "content": None if tool else "done", "reasoning": "thinking",
           "tool_calls": [{"id": "call-1", "type": "function",
                           "function": {"name": tool, "arguments": '{"node_id": "house_07"}'}}] if tool else None}
    return RawReply(headers={"x-ratelimit-remaining-tokens": remaining_tokens, "x-ratelimit-reset-tokens": reset_tokens,
                             "x-ratelimit-remaining-requests": "999", "x-ratelimit-reset-requests": "1m26.4s"},
                    data={"model": CFG["model"], "choices": [{"message": msg}],
                          "usage": {"prompt_tokens": prompt, "completion_tokens": completion}})


@pytest.mark.parametrize("text,seconds", [("1m26.4s", 86.4), ("2.482s", 2.482), ("7.66ms", 0.00766), ("1h2m3s", 3723.0),
                                          ("0s", 0.0)])
def test_parse_groq_durations(text, seconds):
    assert parse_duration(text) == pytest.approx(seconds)


def test_limiter_blocks_until_reset_when_tokens_short():
    ft = FakeTime()
    lim = RateLimiter(assumed_tpm=8000, assumed_rpd=1000, now=ft.now, sleep=ft.sleep)
    lim.observe({"x-ratelimit-remaining-tokens": "500", "x-ratelimit-reset-tokens": "12s"}, used_tokens=0)
    lim.acquire(3000, priority=1, deadline=ft.now() + 60)
    assert sum(ft.slept) == pytest.approx(12, abs=0.6)


def test_limiter_does_not_wait_when_the_headers_say_there_is_room():
    ft = FakeTime()
    lim = RateLimiter(assumed_tpm=8000, assumed_rpd=1000, now=ft.now, sleep=ft.sleep)
    lim.observe({"x-ratelimit-remaining-tokens": "7500", "x-ratelimit-reset-tokens": "3s"}, used_tokens=0)
    lim.acquire(3000, priority=1, deadline=ft.now() + 60)
    assert sum(ft.slept) == 0


def test_deadline_passed_raises_llm_unavailable():
    ft = FakeTime()
    lim = RateLimiter(assumed_tpm=8000, assumed_rpd=1000, now=ft.now, sleep=ft.sleep)
    lim.observe({"x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "50s"}, used_tokens=0)
    with pytest.raises(LLMUnavailable, match="deadline"):
        lim.acquire(3000, priority=1, deadline=ft.now() + 10)


def test_daily_requests_exhausted_is_unavailable_until_reset():
    ft = FakeTime()
    lim = RateLimiter(assumed_tpm=8000, assumed_rpd=1000, now=ft.now, sleep=ft.sleep)
    lim.observe({"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "3h"}, used_tokens=0)
    with pytest.raises(LLMUnavailable, match="deadline"):
        lim.acquire(100, priority=1, deadline=ft.now() + 600)


def test_higher_priority_is_served_first():
    """Two waiters behind an empty bucket: the operator's question (priority 0) goes before background work (2)."""
    import time as real_time
    lim = RateLimiter(assumed_tpm=8000, assumed_rpd=1000)
    lim.observe({"x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "0.3s"}, used_tokens=0)
    order: list[str] = []

    def take(name, prio, delay):
        real_time.sleep(delay)
        lim.acquire(5000, priority=prio, deadline=real_time.monotonic() + 10)
        order.append(name)
        lim.observe({"x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "0.2s"}, used_tokens=5000)

    a = threading.Thread(target=take, args=("background", 2, 0.0))
    b = threading.Thread(target=take, args=("operator", 0, 0.05))
    a.start(); b.start(); a.join(); b.join()
    assert order == ["operator", "background"]


def test_complete_returns_the_tool_call_and_usage():
    ft = FakeTime()
    calls = []

    def transport(**kw):
        calls.append(kw)
        return reply("get_node_context")

    llm = GroqLLM(CFG, api_key="k", limiter=RateLimiter(8000, 1000, now=ft.now, sleep=ft.sleep), transport=transport,
                  now=ft.now, sleep=ft.sleep)
    turn = llm.complete([{"role": "user", "content": "x"}], [{"type": "function", "function": {"name": "get_node_context"}}],
                        deadline=ft.now() + 60)
    assert turn.tool_calls[0].name == "get_node_context"
    assert turn.tool_calls[0].arguments == '{"node_id": "house_07"}'
    assert (turn.prompt_tokens, turn.completion_tokens, turn.reasoning) == (100, 20, "thinking")
    assert calls[0]["model"] == CFG["model"] and calls[0]["reasoning_effort"] == "medium"


def test_429_retries_after_retry_after_then_succeeds():
    ft = FakeTime()
    seq = [RateLimited(retry_after_s=7.0, headers={}), reply("note")]

    def transport(**kw):
        item = seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    llm = GroqLLM(CFG, api_key="k", limiter=RateLimiter(8000, 1000, now=ft.now, sleep=ft.sleep), transport=transport,
                  now=ft.now, sleep=ft.sleep)
    turn = llm.complete([{"role": "user", "content": "x"}], [], deadline=ft.now() + 60)
    assert turn.tool_calls[0].name == "note"
    assert 7.0 in ft.slept


def test_429_past_the_deadline_is_unavailable():
    ft = FakeTime()

    def transport(**kw):
        raise RateLimited(retry_after_s=120.0, headers={})

    llm = GroqLLM(CFG, api_key="k", limiter=RateLimiter(8000, 1000, now=ft.now, sleep=ft.sleep), transport=transport,
                  now=ft.now, sleep=ft.sleep)
    with pytest.raises(LLMUnavailable):
        llm.complete([{"role": "user", "content": "x"}], [], deadline=ft.now() + 30)


def test_the_key_never_appears_in_repr():
    llm = GroqLLM(CFG, api_key="gsk_secret_value", limiter=RateLimiter(8000, 1000), transport=lambda **kw: reply())
    assert "gsk_secret_value" not in repr(llm)


def test_tokens_short_without_a_reset_header_waits_at_most_one_window():
    """Groq sometimes reports remaining tokens without a reset time: the per-minute window still refills."""
    ft = FakeTime()
    lim = RateLimiter(assumed_tpm=8000, assumed_rpd=1000, now=ft.now, sleep=ft.sleep)
    lim.observe({"x-ratelimit-remaining-tokens": "500"}, used_tokens=0)
    lim.acquire(3000, priority=1, deadline=ft.now() + 300)
    assert 0 < sum(ft.slept) <= 61


def test_after_a_refill_a_second_short_bucket_still_refills():
    ft = FakeTime()
    lim = RateLimiter(assumed_tpm=8000, assumed_rpd=1000, now=ft.now, sleep=ft.sleep)
    lim.observe({"x-ratelimit-remaining-tokens": "100", "x-ratelimit-reset-tokens": "5s"}, used_tokens=0)
    lim.acquire(7000, priority=1, deadline=ft.now() + 300)       # waits ~5 s, refills, reserves 7000
    lim.acquire(7000, priority=1, deadline=ft.now() + 300)       # 1000 left, no reset known: must still come back
    assert sum(ft.slept) <= 5 + 61 + 1


# ---------------------------------------------------------------- several keys (accounts): rotation
def _slots(ft, behaviours: dict[str, list]):
    """behaviours: {key: [reply or exception, ...]}; records which key served each call."""
    from energymind_agent.harness.groq_client import KeySlot
    served = []

    def transport_for(key):
        def t(**kw):
            item = behaviours[key].pop(0)
            if isinstance(item, Exception):
                raise item
            served.append(key)
            return item
        return t

    return [KeySlot(key, RateLimiter(8000, 1000, now=ft.now, sleep=ft.sleep), transport_for(key)) for key in behaviours], served


def test_a_rate_limited_key_hands_the_call_to_the_next_key_without_waiting():
    ft = FakeTime()
    slots, served = _slots(ft, {"gsk_aaaa1111": [RateLimited(retry_after_s=600.0, headers={})],
                                "gsk_bbbb2222": [reply("note")]})
    llm = GroqLLM(CFG, slots=slots, now=ft.now, sleep=ft.sleep)
    turn = llm.complete([{"role": "user", "content": "x"}], [], deadline=ft.now() + 60)
    assert turn.tool_calls[0].name == "note" and served == ["gsk_bbbb2222"] and not [s for s in ft.slept if s > 1]


def test_a_resting_key_is_skipped_until_its_retry_after_passes():
    ft = FakeTime()
    slots, served = _slots(ft, {"gsk_aaaa1111": [RateLimited(retry_after_s=600.0, headers={}), reply("note")],
                                "gsk_bbbb2222": [reply("note"), reply("note")]})
    llm = GroqLLM(CFG, slots=slots, now=ft.now, sleep=ft.sleep)
    for _ in range(2):
        llm.complete([{"role": "user", "content": "x"}], [], deadline=ft.now() + 60)
    assert served == ["gsk_bbbb2222", "gsk_bbbb2222"]                     # key a rests 600 s
    ft.t += 601
    slots[1].limiter.observe({"x-ratelimit-remaining-tokens": "10", "x-ratelimit-reset-tokens": "50s"}, used_tokens=0)
    llm.complete([{"role": "user", "content": "x"}], [], deadline=ft.now() + 60)
    assert served[-1] == "gsk_aaaa1111"                                   # rested, and b is short this minute


def test_the_key_with_room_is_chosen_over_one_that_must_wait():
    ft = FakeTime()
    slots, served = _slots(ft, {"gsk_aaaa1111": [reply("note")], "gsk_bbbb2222": [reply("note")]})
    slots[0].limiter.observe({"x-ratelimit-remaining-tokens": "100", "x-ratelimit-reset-tokens": "40s"}, used_tokens=0)
    GroqLLM(CFG, slots=slots, now=ft.now, sleep=ft.sleep).complete([{"role": "user", "content": "x"}], [],
                                                                    deadline=ft.now() + 60)
    assert served == ["gsk_bbbb2222"] and not ft.slept


def test_every_key_resting_past_the_deadline_is_unavailable_and_says_so():
    ft = FakeTime()
    slots, _ = _slots(ft, {"gsk_aaaa1111": [RateLimited(retry_after_s=600.0, headers={})],
                           "gsk_bbbb2222": [RateLimited(retry_after_s=900.0, headers={})]})
    with pytest.raises(LLMUnavailable, match="every key"):
        GroqLLM(CFG, slots=slots, now=ft.now, sleep=ft.sleep).complete([{"role": "user", "content": "x"}], [],
                                                                        deadline=ft.now() + 60)


def test_the_pool_budget_adds_the_keys_and_names_them_by_their_last_four_characters():
    ft = FakeTime()
    slots, _ = _slots(ft, {"gsk_aaaa1111": [], "gsk_bbbb2222": []})
    snap = GroqLLM(CFG, slots=slots, now=ft.now, sleep=ft.sleep).limiter.snapshot()
    assert snap["tokens_limit"] == 16000 and snap["tokens_remaining"] == 16000
    assert [k["key"] for k in snap["keys"]] == ["…1111", "…2222"]
    assert "gsk_aaaa1111" not in repr(snap) and "aaaa" not in repr(snap)


def test_keys_from_the_environment_are_deduplicated_and_the_single_key_kept():
    from energymind_agent.harness.wiring import api_keys
    assert api_keys("gsk_one", "gsk_two,gsk_one, gsk_three ,") == ["gsk_one", "gsk_two", "gsk_three"]
    assert api_keys("gsk_one", None) == ["gsk_one"] and api_keys(None, "gsk_x") == ["gsk_x"]


def test_a_429_with_no_retry_after_still_rests_the_key():
    # review finding: retry-after 0 sent the same key straight back, in a tight loop, until the deadline
    ft = FakeTime()
    calls = []
    seq = [RateLimited(retry_after_s=0.0, headers={}), reply("note")]

    def transport(**kw):
        calls.append(ft.now())
        item = seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    llm = GroqLLM({**CFG, "min_rest_s": 2.0}, api_key="k", limiter=RateLimiter(8000, 1000, now=ft.now, sleep=ft.sleep),
                  transport=transport, now=ft.now, sleep=ft.sleep)
    llm.complete([{"role": "user", "content": "x"}], [], deadline=ft.now() + 60)
    assert len(calls) == 2 and calls[1] - calls[0] >= 2.0
