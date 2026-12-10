"""The live stream (platform plan Task 1): audit events pushed to the browser as they are written, plus the LLM budget."""
from __future__ import annotations

import json
import threading
import time

from energymind_agent.harness.ratelimit import RateLimiter

from test_platform import OPR, app_client  # noqa: F401 - fixture


def read_events(client, *, n, params=None, headers=None, during=None):
    """Open the stream and collect `n` SSE messages (as dicts with id/event/data)."""
    out, cur = [], {}
    params = {"key": "k-operator", "max_events": n, **(params or {})}
    with client.stream("GET", "/v1/platform/stream", params=params, headers=headers or {}) as r:
        assert r.status_code == 200, r.status_code
        if during:
            threading.Timer(0.3, during).start()
        for line in r.iter_lines():
            if not line:
                if cur.get("event"):
                    out.append(cur)
                cur = {}
                if len(out) >= n:
                    break
                continue
            if line.startswith(":"):
                continue
            k, _, v = line.partition(": ")
            cur[k] = json.loads(v) if k == "data" else v
    return out


def audit_of(client):
    return client.app.state.audit


def test_stream_sends_backlog_then_pushed_events(app_client):
    a = audit_of(app_client)
    base = len(a.read())
    a.append({"type": "probe_one"})
    a.append({"type": "probe_two"})
    ev = read_events(app_client, n=3, params={"after": base, "budget": 0},
                     during=lambda: a.append({"type": "probe_three"}))
    assert [e["data"]["type"] for e in ev] == ["probe_one", "probe_two", "probe_three"]
    ids = [int(e["id"]) for e in ev]
    assert ids == sorted(ids) and ids[0] == base
    assert all("hash" not in e["data"] for e in ev)


def test_stream_resumes_from_last_event_id(app_client):
    a = audit_of(app_client)
    base = len(a.read())
    for t in ("r1", "r2", "r3"):
        a.append({"type": t})
    ev = read_events(app_client, n=1, params={"budget": 0}, headers={"Last-Event-ID": str(base + 1)})
    assert ev[0]["data"]["type"] == "r3" and int(ev[0]["id"]) == base + 2


def test_stream_refuses_a_bad_key(app_client):
    assert app_client.get("/v1/platform/stream", params={"key": "nope"}).status_code == 401
    assert app_client.get("/v1/platform/stream").status_code == 401


def test_budget_event_carries_the_limiter_state(app_client):
    eng = app_client.app.state.engine
    eng.agent.loop.llm.limiter = RateLimiter(8000, 1000)
    ev = read_events(app_client, n=1, params={"after": len(audit_of(app_client).read()), "budget": 1})
    assert ev[0]["event"] == "budget" and ev[0]["data"]["tokens_limit"] == 8000


def test_ratelimiter_snapshot():
    lim = RateLimiter(8000, 1000)
    lim.observe({"x-ratelimit-remaining-tokens": "5000", "x-ratelimit-reset-tokens": "10s"}, used_tokens=0)
    s = lim.snapshot()
    assert s["tokens_remaining"] == 5000 and s["tokens_limit"] == 8000 and 9 < s["reset_in_s"] <= 10.3
    assert s["requests_remaining"] == 1000 and s["waiting"] == 0
