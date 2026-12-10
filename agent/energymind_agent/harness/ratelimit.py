"""A token and request budget shared by every LLM call of the process, driven by Groq's own response headers.

The configured limits (`assumed_tpm`, `assumed_rpd`) are only the starting assumption: each reply's
`x-ratelimit-remaining-*` / `x-ratelimit-reset-*` headers replace them. Waiters are served by priority (0 first:
an operator's question before a new incident before background work), then in arrival order.
"""
from __future__ import annotations

import heapq
import itertools
import re
import threading
import time
from typing import Callable, Mapping

from ..llm.client import LLMUnavailable

_UNIT = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_RESET_PAD_S = 0.25       # Groq's reset values are rounded: wait a little past them
_WINDOW_S = 60.0          # "tokens per minute": a short bucket is full again at most one window later


def parse_duration(text: str) -> float:
    """Groq durations: "1m26.4s", "2.482s", "7.66ms", "1h2m3s"."""
    text = text.strip()
    parts = _PART.findall(text)
    if not parts or "".join(n + u for n, u in parts) != text:
        raise ValueError(f"not a Groq duration: {text!r}")
    return sum(float(n) * _UNIT[u] for n, u in parts)


class RateLimiter:
    def __init__(self, assumed_tpm: int, assumed_rpd: int, *, now: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, poll_s: float = 0.05):
        self.limit_tokens, self.limit_requests = int(assumed_tpm), int(assumed_rpd)
        self._now, self._sleep, self._poll = now, sleep, poll_s
        self._tokens, self._tokens_reset = float(self.limit_tokens), None
        self._requests, self._requests_reset = float(self.limit_requests), None
        self._lock = threading.Lock()
        self._queue: list[tuple[int, int]] = []
        self._seq = itertools.count()

    def __repr__(self) -> str:
        return f"RateLimiter(tokens={self._tokens:.0f}/{self.limit_tokens}, requests={self._requests:.0f})"

    def snapshot(self) -> dict:
        """What the platform shows of the LLM budget right now."""
        with self._lock:
            now = self._now()
            self._refill(now)
            return {"tokens_remaining": int(max(self._tokens, 0)), "tokens_limit": self.limit_tokens,
                    "reset_in_s": round(max(self._tokens_reset - now, 0.0), 1) if self._tokens_reset else None,
                    "requests_remaining": int(max(self._requests, 0)), "requests_limit": self.limit_requests,
                    "waiting": len(self._queue)}

    # ------------------------------------------------------------------ state
    def _refill(self, now: float) -> None:
        if self._tokens_reset is not None and now >= self._tokens_reset:
            self._tokens, self._tokens_reset = float(self.limit_tokens), None
        if self._requests_reset is not None and now >= self._requests_reset:
            self._requests, self._requests_reset = float(self.limit_requests), None

    def _wait_needed(self, est: int, now: float) -> float:
        waits = []
        if self._tokens < min(est, self.limit_tokens):
            if self._tokens_reset is None:           # no reset reported (or already used): the window still turns
                self._tokens_reset = now + _WINDOW_S
            waits.append(self._tokens_reset - now)
        if self._requests < 1:
            waits.append((self._requests_reset or now + 86400.0) - now)
        return max(waits) if waits else 0.0

    def observe(self, headers: Mapping[str, str], used_tokens: int) -> None:
        """Take Groq's word for what is left. Without headers, only count what was used beyond the estimate."""
        h = {k.lower(): v for k, v in headers.items()}
        now = self._now()
        with self._lock:
            if "x-ratelimit-limit-tokens" in h:
                self.limit_tokens = int(float(h["x-ratelimit-limit-tokens"]))
            if "x-ratelimit-limit-requests" in h:
                self.limit_requests = int(float(h["x-ratelimit-limit-requests"]))
            if "x-ratelimit-remaining-tokens" in h:
                self._tokens = float(h["x-ratelimit-remaining-tokens"])
                reset = h.get("x-ratelimit-reset-tokens")
                self._tokens_reset = now + parse_duration(reset) + _RESET_PAD_S if reset else self._tokens_reset
            if "x-ratelimit-remaining-requests" in h:
                self._requests = float(h["x-ratelimit-remaining-requests"])
                reset = h.get("x-ratelimit-reset-requests")
                self._requests_reset = now + parse_duration(reset) + _RESET_PAD_S if reset else self._requests_reset

    def wait_for(self, est_tokens: int) -> float:
        """How long a call of `est_tokens` would wait now (0 = it fits), without reserving anything."""
        with self._lock:
            now = self._now()
            self._refill(now)
            return max(0.0, self._wait_needed(est_tokens, now))

    def room(self) -> float:
        """Tokens left in this window."""
        with self._lock:
            self._refill(self._now())
            return self._tokens

    # ------------------------------------------------------------------ acquire
    def acquire(self, est_tokens: int, priority: int, deadline: float) -> None:
        """Block until the call fits (and it is this caller's turn), then reserve it. Raises LLMUnavailable when the
        budget cannot come back before `deadline`."""
        me = (int(priority), next(self._seq))
        with self._lock:
            heapq.heappush(self._queue, me)
        try:
            while True:
                with self._lock:
                    now = self._now()
                    self._refill(now)
                    head = self._queue[0] == me
                    wait = self._wait_needed(est_tokens, now) if head else self._poll
                    if head and wait <= 0:
                        heapq.heappop(self._queue)
                        self._tokens -= est_tokens
                        self._requests -= 1
                        if self._tokens_reset is None:   # this reservation opens a window that will refill
                            self._tokens_reset = now + _WINDOW_S
                        me = None
                        return
                    if now + (wait if head else 0) > deadline:
                        raise LLMUnavailable(f"deadline: the LLM budget comes back in {wait:.1f}s, after the deadline")
                self._sleep(min(wait, 0.25) if head else self._poll)
        finally:
            if me is not None:
                with self._lock:
                    if me in self._queue:
                        self._queue.remove(me)
                        heapq.heapify(self._queue)
