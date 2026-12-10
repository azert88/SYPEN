"""The replay stack for the demo video (platform plan Task 7): a recorded live run played back at its recorded pace,
read-only, never linked from the live platform."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from energymind_agent.infra.audit import JsonlAudit
from energymind_agent.infra.clock import FakeClock
from energymind_agent.service.replay_app import create_replay_app

from test_platform import app_client  # noqa: F401 - fixture

T0 = datetime(2026, 11, 22, 14, 0, tzinfo=timezone.utc)


class FakeTime:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(round(s, 3))
        self.t += s


def recorded(tmp_path):
    clock = FakeClock(T0)
    audit = JsonlAudit(tmp_path / "audit.jsonl", clock)
    for i, typ in enumerate(("context", "agent_turn", "agent_turn")):
        audit.append({"type": typ, "incident_id": "I-1", "n": i})
        clock.advance(2)
    return tmp_path


def app_for(tmp_path, ft, speed=2.0):
    return create_replay_app(recorded(tmp_path), speed=speed, feeder={"source": "recorded", "houses": [], "branches": []},
                             now=ft.now, sleep=ft.sleep)


def read(client, n):
    out = []
    with client.stream("GET", "/v1/platform/stream", params={"max_events": n}) as r:
        for line in r.iter_lines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
                if len(out) >= n:
                    break
    return out


def test_replay_pushes_events_with_their_recorded_spacing(tmp_path):
    ft = FakeTime()
    client = TestClient(app_for(tmp_path, ft, speed=2.0))
    ev = read(client, 3)
    assert [e["type"] for e in ev] == ["context", "agent_turn", "agent_turn"]
    assert [s for s in ft.slept if s > 0] == [1.0, 1.0]          # 2 s apart, played twice as fast


def test_replay_refuses_decisions_and_questions(tmp_path):
    client = TestClient(app_for(tmp_path, FakeTime()))
    assert client.post("/v1/operator/decisions", json={}).status_code == 409
    assert client.post("/v1/investigations/INV-I-1-1/questions", json={"question": "why"}).status_code == 409


def test_replay_names_the_recorded_run(tmp_path):
    client = TestClient(app_for(tmp_path, FakeTime()))
    run = client.get("/v1/platform/run").json()
    assert run["recorded"] is True and run["from"].startswith("2026-11-22T14:00")
    assert run["events"] == 3


def test_the_live_platform_has_no_run_route(app_client):
    from test_platform import OPR
    assert app_client.get("/v1/platform/run", headers=OPR).status_code == 404


def test_the_replay_never_shows_a_saved_budget_as_live(tmp_path):
    app = create_replay_app(recorded(tmp_path), speed=1, feeder={}, agent={"model": "m", "tokens_remaining": 5000,
                                                                             "tokens_limit": 8000, "families": {}},
                            now=FakeTime().now, sleep=FakeTime().sleep)
    a = TestClient(app).get("/v1/platform/agent").json()
    assert a["model"] == "m" and "tokens_limit" not in a and "tokens_remaining" not in a


def test_idle_gaps_longer_than_max_gap_are_shortened(tmp_path):
    clock = FakeClock(T0)
    audit = JsonlAudit(tmp_path / "audit.jsonl", clock)
    audit.append({"type": "agent_turn", "incident_id": "I-1", "n": 1})
    clock.advance(3)
    audit.append({"type": "agent_turn", "incident_id": "I-1", "n": 2})
    clock.advance(3600)                                   # an hour of nothing, then housekeeping
    audit.append({"type": "checkpoints_pruned", "count": 1})
    ft = FakeTime()
    app = create_replay_app(tmp_path, speed=1, feeder={}, max_gap_s=20, now=ft.now, sleep=ft.sleep)
    read(TestClient(app), 3)
    assert [s for s in ft.slept if s > 0] == [3.0, 20.0]


def test_the_replay_answers_every_new_platform_route(tmp_path):
    """Jury plan Task 8: the video's replay shows the same pages as the live platform, read-only."""
    client = TestClient(app_for(tmp_path, FakeTime()))
    for path in ("/v1/platform/noosphere", "/v1/platform/try", "/v1/platform/try/faults", "/v1/platform/replay"):
        assert client.get(path).status_code == 200, path
    assert client.post("/v1/platform/try", json={"house": "house_02", "fault": "meter_frozen"}).status_code == 409
    assert client.get("/v1/platform/replay").json()["state"] == "recorded"


def test_the_replay_shows_sharing_read_only(tmp_path):
    """Live clock plan Task 6: nothing waits for review in a recorded run, and no cause, card or revocation is sent."""
    client = TestClient(app_for(tmp_path, FakeTime()))
    assert client.get("/v1/platform/noosphere/candidates").json() == []
    for path, body in (("/v1/platform/incidents/INV-I-1-1/outcome", {"verified_cause": "outage", "source": "inspection"}),
                       ("/v1/platform/noosphere/candidates/K-1", {"decision": "approve", "scope": "x"}),
                       ("/v1/platform/noosphere/cards/C-1/revoke", {"reason": "x"})):
        r = client.post(path, json=body)
        assert r.status_code == 409 and "recorded run" in r.json()["detail"], path
