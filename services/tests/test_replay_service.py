"""The replay service: the ML team's detector output streamed into the agent, started, watched and stopped over HTTP
(the platform's Live view drives it). One run at a time; a failure is shown, never swallowed."""
from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from energymind_services.replay.app import create_app

KEY = {"X-API-Key": "admin-k"}


class FakeDriver:
    """events_mode(start, end, nodes, limit, should_stop, on_progress) like StreamDriver."""

    def __init__(self, events=3, fail=False, gate: threading.Event | None = None):
        self.events, self.fail, self.gate = events, fail, gate

    def events_mode(self, start, end, nodes=None, limit=None, skip=0, should_stop=None, on_progress=None):
        if on_progress:
            on_progress({"phase": "scored", "events": self.events})
        reports = []
        for k in range(self.events):
            if should_stop and should_stop():
                break
            if self.gate:
                self.gate.wait(2)
            if self.fail:
                raise RuntimeError("agent unreachable")
            reports.append({"event": k, "nodes": ["house_01"], "posted": 1, "errors": []})
            if on_progress:
                on_progress({"phase": "event", "report": reports[-1]})
        return reports


def client(monkeypatch, driver) -> TestClient:
    monkeypatch.setenv("EMS_ADMIN_KEY", "admin-k")
    return TestClient(create_app(driver_factory=lambda: driver))


def wait_state(c, *states, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = c.get("/v1/replay", headers=KEY).json()
        if s["state"] in states:
            return s
        time.sleep(0.02)
    raise AssertionError(f"state never reached {states}: {s}")


def test_a_replay_runs_to_the_end_and_reports_each_event(monkeypatch):
    c = client(monkeypatch, FakeDriver(events=3))
    r = c.post("/v1/replay/start", headers=KEY, json={"from": "2018-11-01T00:00", "to": "2018-11-02T00:00"})
    assert r.status_code == 202
    s = wait_state(c, "done")
    assert s["events_total"] == 3 and s["events_done"] == 3 and len(s["recent"]) == 3 and s["error"] is None


def test_a_second_start_is_refused_while_one_runs(monkeypatch):
    gate = threading.Event()
    c = client(monkeypatch, FakeDriver(events=2, gate=gate))
    assert c.post("/v1/replay/start", headers=KEY, json={"from": "a", "to": "b"}).status_code == 202
    assert c.post("/v1/replay/start", headers=KEY, json={"from": "a", "to": "b"}).status_code == 409
    gate.set()
    wait_state(c, "done")


def test_stop_ends_the_run_before_the_next_event(monkeypatch):
    gate = threading.Event()
    c = client(monkeypatch, FakeDriver(events=50, gate=gate))
    c.post("/v1/replay/start", headers=KEY, json={"from": "a", "to": "b"})
    wait_state(c, "running")
    assert c.post("/v1/replay/stop", headers=KEY).status_code == 202
    gate.set()
    s = wait_state(c, "stopped")
    assert s["events_done"] < 50


def test_a_failure_is_shown_with_its_reason(monkeypatch):
    c = client(monkeypatch, FakeDriver(events=1, fail=True))
    c.post("/v1/replay/start", headers=KEY, json={"from": "a", "to": "b"})
    s = wait_state(c, "failed")
    assert "agent unreachable" in s["error"]


def test_the_admin_key_is_required(monkeypatch):
    c = client(monkeypatch, FakeDriver())
    assert c.get("/v1/replay").status_code == 401
    assert c.post("/v1/replay/start", json={"from": "a", "to": "b"}, headers={"X-API-Key": "nope"}).status_code == 401


class RecordingDriver(FakeDriver):
    def events_mode(self, start, end, *a, **k):
        self.range = (str(start), str(end))
        return super().events_mode(start, end, *a, **k)


LIVE = {"from": "2018-02-12T00:00", "to": "2018-02-26T00:00"}


def test_an_empty_start_streams_the_declared_live_range(monkeypatch):
    d = RecordingDriver(events=1)
    monkeypatch.setenv("EMS_ADMIN_KEY", "admin-k")
    c = TestClient(create_app(driver_factory=lambda: d, live_range=LIVE))
    assert c.post("/v1/replay/start", json={}, headers=KEY).status_code == 202
    wait_state(c, "done")
    # the declared live range, from a random step of it (each run starts somewhere different) to its end
    assert "2018-02-12 00:00:00" <= d.range[0] < "2018-02-26 00:00:00" and d.range[1] == "2018-02-26 00:00:00"


def test_replay_status_names_the_live_range(monkeypatch):
    monkeypatch.setenv("EMS_ADMIN_KEY", "admin-k")
    c = TestClient(create_app(driver_factory=lambda: FakeDriver(), live_range=LIVE))
    assert c.get("/v1/replay", headers=KEY).json()["live_range"] == LIVE


# ---------------------------------------------------------------- Try it (jury platform plan Task 2)
class QueueDriver:
    """queue_mode like StreamDriver: publishes its position, runs injection jobs, waits on a gate between events."""

    def __init__(self, position="2018-02-14T09:00:00+01:00", data_end="2018-12-31T23:45:00", events=2):
        self.position, self.data_end, self.events = position, data_end, events
        self.gate, self.jobs_run = threading.Event(), []

    def queue_mode(self, start, end, nodes=None, should_stop=None, on_progress=None, take_injection=None):
        for k in range(self.events):
            on_progress({"phase": "queue", "queue": [], "current": {"nodes": ["house_01"]}, "position": self.position})
            while not self.gate.wait(0.02):
                job = take_injection()
                if job:
                    self.jobs_run.append(job)
                if should_stop():
                    return []
            self.gate.clear()
        return []


def running(monkeypatch, d: QueueDriver) -> TestClient:
    monkeypatch.setenv("EMS_ADMIN_KEY", "admin-k")
    c = TestClient(create_app(driver_factory=lambda: d, live_range=LIVE))
    c.post("/v1/replay/start", json={}, headers=KEY)
    wait_state(c, "running")
    return c


def test_injection_is_refused_without_a_running_stream(monkeypatch):
    monkeypatch.setenv("EMS_ADMIN_KEY", "admin-k")
    c = TestClient(create_app(driver_factory=lambda: QueueDriver(), live_range=LIVE))
    r = c.post("/v1/replay/inject", json={"house": "house_02", "fault": "meter_frozen"}, headers=KEY)
    assert r.status_code == 409 and "start the live stream first" in r.json()["detail"]


def test_an_injection_is_queued_for_the_next_turn_and_one_runs_at_a_time(monkeypatch):
    d = QueueDriver()
    c = running(monkeypatch, d)
    r = c.post("/v1/replay/inject", json={"house": "house_02", "fault": "meter_frozen"}, headers=KEY)
    assert r.status_code == 202
    body = r.json()
    assert body["house"] == "house_02" and body["data_start"].startswith("2018-02-14T09:15")
    assert body["data_end"].startswith("2018-02-14T15:15")                         # 6 hours
    assert c.post("/v1/replay/inject", json={"house": "house_03", "fault": "meter_noise"}, headers=KEY).status_code == 409
    for _ in range(100):
        if d.jobs_run:
            break
        time.sleep(0.02)
    assert len(d.jobs_run) == 1
    d.gate.set()


def test_an_unknown_fault_or_house_is_refused(monkeypatch):
    c = running(monkeypatch, QueueDriver())
    assert c.post("/v1/replay/inject", json={"house": "house_02", "fault": "outage"}, headers=KEY).status_code == 422


def test_injection_near_the_end_of_the_data_is_refused(monkeypatch):
    c = running(monkeypatch, QueueDriver(position="2018-12-31T23:30:00+01:00"))
    r = c.post("/v1/replay/inject", json={"house": "house_02", "fault": "meter_noise"}, headers=KEY)
    assert r.status_code == 409 and "end of the data" in r.json()["detail"]


def test_injections_list_keeps_the_truth_for_the_platform(monkeypatch):
    c = running(monkeypatch, QueueDriver())
    c.post("/v1/replay/inject", json={"house": "house_02", "fault": "meter_frozen"}, headers=KEY)
    rows = c.get("/v1/replay/injections", headers=KEY).json()
    assert rows[0]["fault"] == "meter_frozen" and rows[0]["status"] in ("queued", "injecting")


# ---------------------------------------------------------------- the clock (live clock plan Task 2)
class ClockDriver:
    def __init__(self, steps=3):
        self.steps, self.gate = steps, threading.Event()

    def clock_mode(self, start, end, nodes=None, should_stop=None, on_progress=None, injections=None):
        for k in range(self.steps):
            on_progress({"phase": "clock", "run": "tok123", "position": f"2018-02-12T0{k}:15:00+01:00", "pace": "fast", "step_s": 5,
                         "summary": {"time": f"2018-02-12T0{k}:00:00+01:00", "power_kw": {"house_01": 1.2},
                                     "flagged": [], "injected": []}, "queue": [], "current": None})
        while not self.gate.wait(0.02):
            if should_stop():
                return []
        return []


def test_the_status_carries_the_clock_and_the_strip(monkeypatch):
    d = ClockDriver(steps=3)
    c = running(monkeypatch, d)
    for _ in range(100):
        s = c.get("/v1/replay", headers=KEY).json()
        if len(s.get("strip") or []) == 3:
            break
        time.sleep(0.02)
    assert s["run"] == "tok123"
    assert s["pace"] == "fast" and s["step_s"] == 5 and s["summary"]["power_kw"] == {"house_01": 1.2}
    assert [x["time"] for x in s["strip"]][0].startswith("2018-02-12T00:00") and s["position"].startswith("2018-02-12T02:15")
    d.gate.set()


def test_try_it_rows_left_open_by_a_stopped_stream_are_closed_on_restart(tmp_path):
    from energymind_services.replay.tryit import TryIt
    (tmp_path / "injections.json").write_text(json.dumps([
        {"injection_id": "inj-a", "house": "house_02", "fault": "meter_frozen", "status": "investigating",
         "requested_at": "2026-11-26T10:00:00+00:00", "investigation_ids": []},
        {"injection_id": "inj-b", "house": "house_03", "fault": "meter_frozen", "status": "done",
         "requested_at": "2026-11-26T09:00:00+00:00", "investigation_ids": ["INV-1"]}]), encoding="utf-8")
    t = TryIt({}, tmp_path)
    st = {r["injection_id"]: r["status"] for r in t.list()}
    assert st["inj-b"] == "done" and st["inj-a"].startswith("stopped")
    assert json.loads((tmp_path / "injections.json").read_text(encoding="utf-8"))[0]["status"].startswith("stopped")


def test_a_new_stream_clears_old_faults_from_the_readings(tmp_path, monkeypatch):
    import pandas as pd
    from energymind_services.data.overlay import OverlayStore
    from energymind_services.replay.tryit import TryIt
    monkeypatch.setenv("EMS_OVERLAY_DIR", str(tmp_path / "ov"))
    OverlayStore(tmp_path / "ov").write("house_02", pd.DataFrame({"timestamp": ["2018-02-12 10:00"], "P_TOT": [0.0]}),
                                        "inj-a")
    t = TryIt({}, tmp_path)
    t.pending = {"injection_id": "inj-c", "status": "queued"}
    t.new_stream()
    assert OverlayStore(tmp_path / "ov").version().startswith("0:") and t.pending is None


class Recording:
    """A clock driver that records where each run starts; runs `quick` times to the end, then waits to be stopped."""

    def __init__(self, quick=0):
        self.starts, self.quick, self.calls = [], quick, 0

    def clock_mode(self, start, end, nodes=None, should_stop=None, on_progress=None, injections=None):
        self.starts.append((str(start), str(end)))
        self.calls += 1
        on_progress({"phase": "clock", "position": str(start), "pace": "fast", "step_s": 5,
                     "summary": {"time": str(start), "flagged": [], "injected": []}, "queue": [], "current": None})
        if self.calls <= self.quick:
            return []                                   # reached the end of the range
        while not should_stop():
            time.sleep(0.01)
        return []


def _runner(d, seed=1):
    import random
    from energymind_services.replay.app import Runner
    return Runner(lambda: d, live_range=LIVE, rng=random.Random(seed))


def _wait(cond, timeout=5.0):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        time.sleep(0.01)
    return cond()


def test_a_stream_starts_at_a_random_point_leaving_enough_range():
    import pandas as pd
    from energymind_services.replay.app import StartIn, clock_settings
    d = Recording()
    r = _runner(d)
    r.start(StartIn())
    assert _wait(lambda: d.starts)
    start, end = (pd.Timestamp(x) for x in d.starts[0])
    left = (end - start).total_seconds() / 3600
    assert end == pd.Timestamp(LIVE["to"]) and left >= float(clock_settings()["min_remaining_hours"])
    assert pd.Timestamp(LIVE["from"]) <= start
    r.stop()


def test_two_starts_differ():
    from energymind_services.replay.app import StartIn
    a, b = Recording(), Recording()
    ra, rb = _runner(a, seed=1), _runner(b, seed=2)
    ra.start(StartIn()); rb.start(StartIn())
    assert _wait(lambda: a.starts and b.starts) and a.starts[0][0] != b.starts[0][0]
    ra.stop(); rb.stop()


def test_the_stream_restarts_at_the_end_of_the_range():
    from energymind_services.replay.app import StartIn
    d = Recording(quick=2)
    r = _runner(d)
    r.start(StartIn())
    assert _wait(lambda: d.calls >= 3)
    assert r.status()["state"] == "running" and r.status()["runs"] == 3
    r.stop()


def test_a_range_end_restart_closes_try_it_rows_and_clears_their_overlays(tmp_path, monkeypatch):
    # final review: a restart loses the run's queue and open case, so an unfinished row would block Try it for good,
    # and an overlay left in the store would be scored again as real readings by a later run
    import pandas as pd
    from energymind_services.data.overlay import OverlayStore
    from energymind_services.replay.app import StartIn
    monkeypatch.setenv("EMS_OVERLAY_DIR", str(tmp_path / "ov"))
    d = Recording(quick=1)
    r = _runner(d)
    rows = [{"injection_id": "inj-a", "house": "house_02", "fault": "meter_frozen", "status": "investigating",
             "requested_at": "2026-11-28T05:00:00+00:00", "investigation_ids": ["INV-1"]},
            {"injection_id": "inj-b", "house": "house_03", "fault": "meter_frozen", "status": "waiting for the clock",
             "requested_at": "2026-11-28T05:01:00+00:00", "investigation_ids": []}]
    started = []
    real_new_stream = r.tryit.new_stream

    def first_start():
        real_new_stream()
        r.tryit.rows[:] = [dict(x) for x in rows]        # what the first run left behind
        OverlayStore(tmp_path / "ov").write("house_02", pd.DataFrame({"timestamp": ["2018-02-20 10:00"], "P_TOT": [0.0]}),
                                            "inj-a")
        started.append(1)

    r.tryit.new_stream = first_start
    r.start(StartIn())
    assert _wait(lambda: d.calls >= 2)
    st = {x["injection_id"]: x["status"] for x in r.tryit.list()}
    assert st["inj-a"] == "done" and st["inj-b"].startswith("stopped") and started == [1]
    assert OverlayStore(tmp_path / "ov").version().startswith("0:")
    r.stop()


def test_a_stopped_stream_does_not_restart():
    from energymind_services.replay.app import StartIn
    d = Recording()
    r = _runner(d)
    r.start(StartIn())
    assert _wait(lambda: d.calls == 1)
    r.stop()
    assert _wait(lambda: r.status()["state"] == "stopped")
    time.sleep(0.05)
    assert d.calls == 1


def test_restarts_are_paced_even_when_a_run_ends_at_once():
    from energymind_services.replay.app import StartIn
    d = Recording(quick=10_000)                       # every run returns immediately
    r = _runner(d)
    r.restart_pause_s = 0.1
    r.start(StartIn())
    time.sleep(0.35)
    r.stop()
    assert 2 <= d.calls <= 5


def test_the_stream_remembers_each_posted_case_for_the_inspector(monkeypatch, tmp_path):
    monkeypatch.setenv("EMS_ADMIN_KEY", "admin-k")
    monkeypatch.setenv("EMS_STATE_DIR", str(tmp_path))
    app = create_app(driver_factory=lambda: FakeDriver(), live_range=LIVE)
    app.state.runner._progress({"phase": "posted", "report": {
        "nodes": ["house_07"], "data_start": "2018-02-13T10:00:00+01:00", "data_end": "2018-02-13T16:00:00+01:00",
        "injected": "inj-1", "investigations": {"INV-INC-1-1": "INC-1"}}})
    c = TestClient(app)
    got = c.get("/v1/replay/cases/INC-1", headers=KEY)
    assert got.status_code == 200 and got.json() == {"nodes": ["house_07"], "data_start": "2018-02-13T10:00:00+01:00",
                                                     "data_end": "2018-02-13T16:00:00+01:00", "injected": "inj-1"}
    assert c.get("/v1/replay/cases/INC-9", headers=KEY).status_code == 404
    assert c.get("/v1/replay/cases/INC-1").status_code == 401
    again = create_app(driver_factory=lambda: FakeDriver(), live_range=LIVE)     # survives a restart
    assert TestClient(again).get("/v1/replay/cases/INC-1", headers=KEY).status_code == 200
