"""Groq client with strict structured outputs, bounded retries, model fallback and a circuit breaker.

Failure policy (plan T15): retry only connection errors, timeouts, 408/429 and 5xx (honouring Retry-After); any other 4xx
or a truncated / invalid / schema-violating answer moves to the fallback model without retry; the total time is bounded by
the investigation deadline; five consecutive failed calls open a circuit for 60 s. Anything unrecoverable raises
LLMUnavailable and the caller falls back to the deterministic path.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from datetime import datetime

import groq
from pydantic import BaseModel, ValidationError

import energymind_contracts as c

from ..infra.clock import Clock
from ..infra.config import Settings


class LLMUnavailable(Exception):
    """No usable answer: the caller must use the deterministic planner / template."""


@dataclass
class LLMResult:
    obj: BaseModel
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    prompt_hash: str
    input_hash: str
    output_hash: str


class CircuitBreaker:
    def __init__(self, threshold: int, open_s: float, clock: Clock):
        self.threshold, self.open_s, self.clock = threshold, open_s, clock
        self._failures, self._open_until = 0, None

    def is_open(self) -> bool:
        return self._open_until is not None and self.clock.now().timestamp() < self._open_until

    def failure(self) -> None:
        self._failures += 1
        if self._failures >= self.threshold:
            self._open_until = self.clock.now().timestamp() + self.open_s

    def success(self) -> None:
        self._failures, self._open_until = 0, None


_RETRIABLE = (groq.APIConnectionError, groq.APITimeoutError, groq.RateLimitError, groq.InternalServerError)


class GroqLLM:
    def __init__(self, settings: Settings, clock: Clock, *, client=None, sleep=time.sleep):
        self.cfg, self.clock, self._sleep = settings, clock, sleep
        self.models = [settings.llm_model, settings.llm_fallback_model]
        self.breaker = CircuitBreaker(settings.breaker_failures, settings.breaker_open_s, clock)
        self._client = client or groq.Groq(api_key=settings.groq_api_key.get_secret_value(), max_retries=0,
                                           timeout=settings.llm_timeout_s)

    def __repr__(self) -> str:       # never expose the key
        return f"GroqLLM(models={self.models}, breaker_open={self.breaker.is_open()})"

    def structured(self, schema_model: type[BaseModel], system: str, user: str, *, purpose: str,
                   deadline: datetime) -> LLMResult:
        if self.breaker.is_open():
            raise LLMUnavailable("circuit open: too many recent LLM failures")
        last = "no attempt"
        schema = c.groq_strict_schema(schema_model)
        for model in self.models:
            for attempt in range(self.cfg.llm_attempts):
                remaining = (deadline - self.clock.now()).total_seconds()
                if remaining <= self.cfg.llm_min_remaining_s:
                    self.breaker.failure()
                    raise LLMUnavailable("deadline reached before an answer")
                started = self.clock.now()
                try:
                    r = self._client.chat.completions.create(
                        model=model, temperature=0, max_completion_tokens=self.cfg.llm_max_tokens,
                        include_reasoning=False, reasoning_effort=self.cfg.llm_reasoning_effort,
                        timeout=min(self.cfg.llm_timeout_s, remaining),
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                        response_format={"type": "json_schema", "json_schema": {
                            "name": schema_model.__name__, "strict": True, "schema": schema}})
                    choice = r.choices[0]
                    if choice.finish_reason == "length":
                        last = f"{model}: output truncated"
                        break
                    text = choice.message.content or ""
                    obj = schema_model.model_validate_json(text)
                    self.breaker.success()
                    return LLMResult(
                        obj=obj, model=model, prompt_tokens=getattr(r.usage, "prompt_tokens", 0) or 0,
                        completion_tokens=getattr(r.usage, "completion_tokens", 0) or 0,
                        latency_ms=max(0, int((self.clock.now() - started).total_seconds() * 1000)),
                        prompt_hash=c.sha256_of(system), input_hash=c.sha256_of(user), output_hash=c.sha256_of(text))
                except _RETRIABLE as exc:
                    last = f"{model}: {type(exc).__name__}"
                    wait = self._wait(exc, attempt)
                    if self.clock.now().timestamp() + wait >= deadline.timestamp() or attempt + 1 >= self.cfg.llm_attempts:
                        if attempt + 1 < self.cfg.llm_attempts:      # waiting would overshoot the deadline
                            self.breaker.failure()
                            raise LLMUnavailable(f"deadline would be exceeded waiting {wait:.1f}s ({last})") from exc
                        break
                    self._sleep(wait)
                except groq.APIStatusError as exc:                    # other 4xx: this model will not help
                    last = f"{model}: HTTP {exc.status_code}"
                    break
                except (ValidationError, ValueError) as exc:          # invalid JSON or schema violation
                    last = f"{model}: unusable answer ({type(exc).__name__})"
                    break
        self.breaker.failure()
        raise LLMUnavailable(last)

    @staticmethod
    def _wait(exc: Exception, attempt: int) -> float:
        header = getattr(getattr(exc, "response", None), "headers", {}).get("retry-after") if hasattr(exc, "response") else None
        try:
            if header is not None:
                return float(header)
        except ValueError:
            pass
        return 0.5 * (2 ** attempt) + random.uniform(0, 0.25)
