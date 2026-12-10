"""The agent's LLM: Groq chat completions with tool calling, paced by a shared RateLimiter fed with Groq's headers.

Failure policy: a 429 waits for Groq's retry-after (or reset) while the deadline allows; a connection error or a 5xx
is retried a few times with backoff; a request Groq rejects (4xx, e.g. a malformed tool call) moves to the fallback
model once. Anything else raises LLMUnavailable: the caller ends the investigation as `agent_unavailable`, it never
substitutes a scripted answer.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel

from ..llm.client import LLMUnavailable
from .ratelimit import RateLimiter, parse_duration


class ToolCallReq(BaseModel):
    id: str
    name: str
    arguments: str          # raw JSON text as the model wrote it: the registry validates it


class LLMTurn(BaseModel):
    content: str | None = None
    reasoning: str | None = None
    tool_calls: list[ToolCallReq] = []
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    latency_ms: int = 0


@dataclass
class RawReply:
    headers: dict
    data: dict


@dataclass
class RateLimited(Exception):
    retry_after_s: float
    headers: dict = field(default_factory=dict)


class TransientError(Exception):
    """Connection error, timeout or 5xx: worth retrying."""


class RejectedRequest(Exception):
    """Groq refused the request (4xx other than 429): another model may do better."""


def _retry_after(headers: dict) -> float:
    h = {k.lower(): v for k, v in headers.items()}
    if h.get("retry-after"):
        try:
            return float(h["retry-after"])
        except ValueError:
            pass
    for key in ("x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        if h.get(key):
            try:
                return parse_duration(h[key])
            except ValueError:
                pass
    return 5.0


def groq_transport(api_key: str, timeout_s: float) -> Callable[..., RawReply]:
    """The real HTTP call through the groq SDK, with headers kept (with_raw_response)."""
    import groq
    client = groq.Groq(api_key=api_key, max_retries=0, timeout=timeout_s)

    def call(**kw) -> RawReply:
        try:
            raw = client.chat.completions.with_raw_response.create(**kw)
        except groq.RateLimitError as exc:
            headers = dict(exc.response.headers)
            raise RateLimited(retry_after_s=_retry_after(headers), headers=headers) from exc
        except (groq.APIConnectionError, groq.APITimeoutError, groq.InternalServerError) as exc:
            raise TransientError(type(exc).__name__) from exc
        except groq.APIStatusError as exc:
            raise RejectedRequest(f"{exc.status_code}: {str(exc)[:300]}") from exc
        return RawReply(headers=dict(raw.headers), data=raw.parse().model_dump())

    return call


class KeySlot:
    """One API key (one Groq account): its own budget, its own connection, and when it may be used again after Groq
    said it is spent (a 429). The key itself is never shown: only its last four characters."""

    def __init__(self, key: str, limiter: RateLimiter, transport: Callable[..., RawReply]):
        self._key, self.limiter, self.transport = key, limiter, transport
        self.rest_until = 0.0

    @property
    def label(self) -> str:
        return "…" + self._key[-4:]

    def __repr__(self) -> str:
        return f"KeySlot({self.label})"


class PoolBudget:
    """The budget of several keys, as the platform shows it: their sum, and each key by its last four characters."""

    def __init__(self, slots: list[KeySlot], now: Callable[[], float]):
        self.slots, self._now = slots, now

    def snapshot(self) -> dict:
        snaps = [s.limiter.snapshot() for s in self.slots]
        now = self._now()
        resets = [x["reset_in_s"] for x in snaps if x.get("reset_in_s") is not None]
        return {"tokens_remaining": sum(x["tokens_remaining"] for x in snaps),
                "tokens_limit": sum(x["tokens_limit"] for x in snaps),
                "requests_remaining": sum(x["requests_remaining"] for x in snaps),
                "requests_limit": sum(x["requests_limit"] for x in snaps),
                "reset_in_s": min(resets) if resets else None, "waiting": sum(x["waiting"] for x in snaps),
                "keys": [{"key": s.label, "tokens_remaining": x["tokens_remaining"],
                          "resting_s": round(max(s.rest_until - now, 0.0), 1)} for s, x in zip(self.slots, snaps)]}

    def __repr__(self) -> str:
        return f"PoolBudget({len(self.slots)} keys)"


class GroqLLM:
    """The agent's model client. Several API keys (accounts) rotate: each call goes to a key that can serve it now; a
    key Groq says is spent (429) rests until its retry-after while the call moves on to the next key."""

    def __init__(self, cfg: dict, *, api_key: str | None = None, limiter: RateLimiter | None = None,
                 transport: Callable[..., RawReply] | None = None, slots: list[KeySlot] | None = None,
                 now: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.cfg, self._now, self._sleep = cfg, now, sleep
        self.models = [m for m in (cfg["model"], cfg.get("fallback_model")) if m]
        if slots is None:
            slots = [KeySlot(api_key or "", limiter, transport or groq_transport(api_key, float(cfg["timeout_s"])))]
        self.slots = slots
        self.limiter = slots[0].limiter if len(slots) == 1 else PoolBudget(slots, now)

    def __repr__(self) -> str:      # never a key
        return f"GroqLLM(models={self.models}, keys={len(self.slots)}, limiter={self.limiter!r})"

    def _pick(self, est: int, deadline: float) -> KeySlot:
        """A key that may be used now, the one whose budget serves this call soonest; when every key rests, wait for
        the first to come back, or give up if that is after the deadline."""
        while True:
            now = self._now()
            ready = [s for s in self.slots if s.rest_until <= now]
            if ready:
                return min(ready, key=lambda s: (s.limiter.wait_for(est), -s.limiter.room()))
            back = min(s.rest_until for s in self.slots)
            if back > deadline:
                if len(self.slots) == 1:
                    raise LLMUnavailable(f"rate limited; Groq allows the next call in {back - now:.0f}s, after the "
                                         f"deadline")
                raise LLMUnavailable(f"rate limited on every key ({len(self.slots)}); the first comes back in "
                                     f"{back - now:.0f}s, after the deadline")
            self._sleep(back - now)

    def _estimate(self, messages: list[dict], tools: list[dict]) -> int:
        return len(json.dumps(messages, default=str)) // 4 + len(json.dumps(tools)) // 4 + \
            int(self.cfg["max_completion_tokens"])

    def complete(self, messages: list[dict], tools: list[dict], *, tool_choice: str | dict = "auto", priority: int = 1,
                 deadline: float) -> LLMTurn:
        est = self._estimate(messages, tools)
        last = "no attempt"
        for model in self.models:
            transient = 0
            while True:
                slot = self._pick(est, deadline)
                slot.limiter.acquire(est, priority, deadline)
                kw = {"model": model, "messages": messages, "temperature": self.cfg["temperature"],
                      "max_completion_tokens": int(self.cfg["max_completion_tokens"])}
                if tools:
                    kw["tools"], kw["tool_choice"] = tools, tool_choice
                if model.startswith("openai/gpt-oss") and self.cfg.get("reasoning_effort"):
                    kw["reasoning_effort"] = self.cfg["reasoning_effort"]
                t0 = self._now()
                try:
                    raw = slot.transport(**kw)
                except RateLimited as rl:
                    slot.limiter.observe(rl.headers, used_tokens=0)
                    # this key rests (at least min_rest_s, even when Groq says 0); the next one is tried
                    slot.rest_until = self._now() + max(rl.retry_after_s, float(self.cfg.get("min_rest_s", 0)))
                    continue
                except TransientError as exc:
                    transient += 1
                    last = str(exc)
                    if transient > int(self.cfg["transient_retries"]) or self._now() + 2 ** transient > deadline:
                        break
                    self._sleep(2 ** transient)
                    continue
                except RejectedRequest as exc:
                    last = str(exc)
                    break
                return self._turn(raw, model, int((self._now() - t0) * 1000), slot)
        raise LLMUnavailable(f"no usable LLM answer: {last}")

    def _turn(self, raw: RawReply, model: str, latency_ms: int, slot: KeySlot) -> LLMTurn:
        usage = raw.data.get("usage") or {}
        slot.limiter.observe(raw.headers, used_tokens=int(usage.get("total_tokens") or 0))
        msg = (raw.data.get("choices") or [{}])[0].get("message") or {}
        calls = [ToolCallReq(id=tc.get("id") or f"call-{i}", name=tc["function"]["name"],
                             arguments=tc["function"].get("arguments") or "{}")
                 for i, tc in enumerate(msg.get("tool_calls") or [])]
        return LLMTurn(content=msg.get("content"), reasoning=msg.get("reasoning"), tool_calls=calls,
                       prompt_tokens=int(usage.get("prompt_tokens") or 0),
                       completion_tokens=int(usage.get("completion_tokens") or 0),
                       model=raw.data.get("model") or model, latency_ms=latency_ms)
