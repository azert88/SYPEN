"""scripts/watch_scan.py (task 8): the physics watch driven window by window over a mounted time range, no LLM and no
agent service. Fake ports only: the watch, coordinator, store and scope are the real ones."""
from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from energymind_agent.infra.clock import FakeClock

from doubles import FakeGrid
from test_watch import CLEAN, T0, VIOLATED, W, FakeContexts, FakeLaws, end_of

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "watch_scan.py"


@pytest.fixture(scope="module")
def scan():
    spec = importlib.util.spec_from_file_location("watch_scan_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make(scan, tmp_path, laws, nodes=("H12",)):
    clock = FakeClock(T0)
    return scan.make_watch(laws=laws, node_context=FakeContexts(), grid=FakeGrid(feeder="F1"), nodes=list(nodes),
                           workdir=tmp_path, clock=clock, secret=b"k")


def test_scan_steps_every_window_and_counts_leads(scan, tmp_path):
    laws = FakeLaws({("H12", end_of(2)): VIOLATED})
    env = make(scan, tmp_path, laws)
    ends = scan.window_ends(T0, T0 + 4 * W, 900)
    assert ends == [end_of(k) for k in range(4)]
    run = scan.run_scan(env, ends)
    assert run["windows"] == 4 and len(laws.requests) == 4                    # every window asked the law service
    assert [x["window_end"] for x in run["leads"]] == [end_of(2)]
    assert env.clock.now() == end_of(3)                                        # the fake clock followed the windows
    out = scan.clean_summary(run, env, T0, T0 + 4 * W)
    assert out["days"] == pytest.approx(4 * 900 / 86400)
    assert out["leads_per_day"] == pytest.approx(24.0)                         # 1 lead over one hour
    assert out["by_law"] == {"L7_voltage_sensitivity": 1}
    assert out["incidents"] == 1 and out["gaps"] == 0 and out["windows"] == 4


def test_scan_counts_a_gap_not_a_lead(scan, tmp_path):
    laws = FakeLaws({("H12", end_of(1)): ConnectionError("down")})
    env = make(scan, tmp_path, laws)
    run = scan.run_scan(env, scan.window_ends(T0, T0 + 3 * W, 900))
    out = scan.clean_summary(run, env, T0, T0 + 3 * W)
    assert out["gaps"] == 1 and out["leads"] == 0 and out["incidents"] == 0


def test_scan_llm_off_by_default(scan, tmp_path):
    args = scan.parse_args(["--from", "2018-08-01T00:00:00+01:00", "--to", "2018-08-02T00:00:00+01:00"])
    assert args.with_llm is False
    with pytest.raises(SystemExit):                                            # no investigation is ever run in scan mode
        scan.main(["--from", "2018-08-01T00:00:00+01:00", "--to", "2018-08-02T00:00:00+01:00", "--with-llm"])
    laws = FakeLaws({("H12", end_of(0)): VIOLATED})
    env = make(scan, tmp_path, laws)
    scan.run_scan(env, [end_of(0)])
    assert len(env.requests) == 1                                              # the request is recorded, nothing runs it
    assert env.requests[0].incident.leads[0].origin == "physics"


def test_scan_uses_the_agent_config_default_for_min_consecutive(scan, tmp_path):
    env = make(scan, tmp_path, FakeLaws())
    assert env.cfg.watch.min_consecutive == 1 and env.cfg.watch.window_s == 900


def ev(kind, house, start, steps=3):
    return {"type": kind, "house": house, "start": start, "end": start + (steps - 1) * timedelta(minutes=15)}


def test_injected_incident_opened_by_physics_within_15_minutes_on_the_same_house(scan):
    t = datetime(2018, 9, 1, 12, 0, tzinfo=timezone.utc)
    events = [ev("meter_bias", "H1", t), ev("meter_bias", "H2", t), ev("sustained_undervoltage", "H1", t + timedelta(days=1)),
              ev("meter_bias", "H3", t + timedelta(hours=5))]
    leads = [
        {"node": "H1", "start": t - timedelta(minutes=30), "end": t - timedelta(minutes=15), "violated": ["L7"]},    # ends 15 min before: touches the margin only
        {"node": "H2", "start": t + timedelta(minutes=15), "end": t + timedelta(minutes=30), "violated": ["L4"]},    # inside
        {"node": "H3", "start": t + timedelta(hours=5, minutes=70), "end": t + timedelta(hours=5, minutes=85),
         "violated": ["L4"]},                                                                                          # 25 min after the event window's end: too far
        {"node": "H9", "start": t, "end": t + timedelta(minutes=15), "violated": ["L4"]},                              # another house
    ]
    out = scan.injected_summary(events, leads, step_minutes=15, margin_minutes=15)
    cls = out["by_class"]
    assert cls["meter_bias"]["incidents"] == 3
    assert cls["meter_bias"]["opened_physics"] == 1 and cls["meter_bias"]["missed"] == 2
    assert cls["sustained_undervoltage"] == {"incidents": 1, "opened_physics": 0, "opened_model_only": None, "missed": 1,
                                             "opened_by_law": {}}
    assert cls["meter_bias"]["opened_model_only"] is None                      # the detector's verdicts are not here: not measured
    assert cls["meter_bias"]["opened_by_law"] == {"L4": 1}
    assert out["unmatched_leads"] == 3                                        # the H1 lead, the H3 lead and the H9 lead matched no event


def test_event_window_ends_cover_each_event_with_its_margin(scan):
    start = T0
    events = [ev("meter_bias", "H1", T0 + 10 * W, steps=2)]
    ends = scan.event_window_ends(events, start, T0 + 100 * W, 900, step_minutes=15, margin_minutes=15)
    # the event spans windows 10 and 11, the margin adds one on each side
    assert ends == [end_of(k) for k in (9, 10, 11, 12)]


def test_model_only_is_counted_only_where_a_detector_run_covers_the_incident(scan):
    t = datetime(2018, 11, 3, 12, 0, tzinfo=timezone.utc)
    events = [ev("meter_bias", "H1", t), ev("meter_bias", "H2", t), ev("meter_bias", "H3", t),
              ev("meter_bias", "H4", datetime(2018, 9, 1, tzinfo=timezone.utc))]                       # before the run
    leads = [{"node": "H1", "start": t, "end": t + timedelta(minutes=15), "violated": ["L4"]}]
    alarms = [{"node": "H1", "start": t, "end": t + timedelta(minutes=15)},                            # alarm AND lead: physics
              {"node": "H2", "start": t, "end": t + timedelta(minutes=15)}]                            # alarm only: model only
    span = (datetime(2018, 11, 1, tzinfo=timezone.utc), datetime(2019, 1, 1, tzinfo=timezone.utc))
    out = scan.injected_summary(events, leads, step_minutes=15, margin_minutes=15, alarms=alarms, alarm_range=span)
    assert out["by_class"]["meter_bias"]["opened_model_only"] is None                 # the full table never guesses
    row = out["with_detector"]["by_class"]["meter_bias"]
    assert (row["incidents"], row["opened_physics"], row["opened_model_only"], row["missed"]) == (3, 1, 1, 1)
    assert scan.injected_summary(events, leads, step_minutes=15, margin_minutes=15)["with_detector"] is None


def test_a_detector_run_that_overlaps_no_scanned_incident_leaves_no_detector_block(scan):
    # a control day in August with a November-December detector run: no empty block that reads as "covered, nothing"
    t = datetime(2018, 8, 21, 12, 0, tzinfo=timezone.utc)
    span = (datetime(2018, 11, 1, tzinfo=timezone.utc), datetime(2019, 1, 1, tzinfo=timezone.utc))
    out = scan.injected_summary([ev("meter_bias", "H1", t)], [], step_minutes=15, margin_minutes=15,
                                alarms=[], alarm_range=span)
    assert out["with_detector"] is None


def test_a_recorded_detector_run_loads_as_alarms_and_a_range(scan, tmp_path):
    import json
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps({"from": "2018-11-01T00:00", "to": "2019-01-01T00:00", "events": [
        {"verdicts": [{"node": "house_04", "data_start": "2018-11-01T00:30:00+01:00", "data_end": "2018-11-01T00:45:00+01:00"}]},
        {"verdicts": []}]}), encoding="utf-8")
    alarms, span = scan.load_detector_alarms(runs)
    assert [a["node"] for a in alarms] == ["house_04"] and span[0] < span[1] and span[0].tzinfo is not None


# ---- main() and the events-only assembly, with every outside world faked (the tail of main once unpacked 3 values as 2)
class AllPorts:
    """One object that is the law, node-context and grid port, standing in for HttpFeederPort."""

    def __init__(self, laws):
        self.laws, self.ctx, self.grid = laws, FakeContexts(), FakeGrid(feeder="F1")

    def __call__(self, url, timeout_s=None):
        return self

    def get_node_context(self, *a, **k):
        return self.ctx.get_node_context(*a, **k)

    def evaluate_laws(self, req):
        return self.laws.evaluate_laws(req)

    def get_grid(self, *a, **k):
        return self.grid.get_grid(*a, **k)


@pytest.fixture()
def faked_main(scan, tmp_path, monkeypatch):
    import energymind_agent.adapters.http as http
    from types import SimpleNamespace

    rs = SimpleNamespace(SPY="spy", SERVICES=tmp_path, house_ids=lambda: ["H12", "H13"],
                         secrets_file=lambda: {"ADMIN_KEY": "a", "SCOPE_SECRET": "s"}, ports=lambda: {"feeder": 1},
                         env_for=lambda s, p, d: {"feeder": {}}, wait=lambda *a, **k: None, stop=lambda procs: None)
    mounts = []
    monkeypatch.setattr(scan, "_run_stack", lambda: rs)
    monkeypatch.setattr(scan.subprocess, "Popen", lambda *a, **k: SimpleNamespace())
    import httpx
    monkeypatch.setattr(httpx, "post", lambda url, **k: mounts.append(k["json"]) or SimpleNamespace(raise_for_status=lambda: None))
    ports = AllPorts(FakeLaws(default=VIOLATED))
    monkeypatch.setattr(http, "HttpFeederPort", ports)
    t = datetime.fromisoformat("2018-08-08T12:00:00+01:00")
    monkeypatch.setattr(scan, "injected_truth", lambda s, e: (
        [{"type": "meter_bias", "house": "H12", "start": t, "end": t + timedelta(minutes=30)}], []))
    return SimpleNamespace(ports=ports, mounts=mounts, out=tmp_path / "out.json")


def run_main(scan, env, *extra):
    import json
    scan.main(["--from", "2018-08-08T03:00:00+01:00", "--to", "2018-08-08T21:00:00+01:00", "--out", str(env.out), *extra])
    return json.loads(env.out.read_text(encoding="utf-8"))


def test_main_events_only_scans_only_the_windows_around_each_house_events(scan, faked_main):
    doc = run_main(scan, faked_main, "--injected", "--events-only")
    blk = doc["injected"]
    assert blk["scan"] == "events_only" and blk["by_class"]["meter_bias"]["opened_physics"] == 1
    assert blk["by_class"]["meter_bias"]["opened_model_only"] is None
    # the event covers 12:00-12:45, widened by 15 min: windows ending 12:00, 12:15, 12:30, 12:45, 13:00; H12 only
    assert blk["windows"] == 5 and len(faked_main.ports.laws.requests) == 5
    assert {r.asset_id for r in faked_main.ports.laws.requests} == {"H12"}          # H13 has no event: never asked
    assert "leads_per_day" not in blk and faked_main.mounts[0]["data_t0"].startswith("2018-08-08T03:00:00")


def test_main_contiguous_injected_scan_is_a_control_with_leads_per_day(scan, faked_main):
    doc = run_main(scan, faked_main, "--injected", "--key", "injected_control_day")
    blk = doc["injected_control_day"]
    assert blk["scan"] == "contiguous" and blk["windows"] == 72                     # 18 h of 15-minute windows
    assert len(faked_main.ports.laws.requests) == 72 * 2                             # both houses, every window
    assert blk["leads"] == 144 and blk["leads_per_day"] == pytest.approx(144 / 0.75)
    assert blk["unmatched_leads"] > 0 and blk["leads_by_law"] == {"L7_voltage_sensitivity": 144}


def test_main_clean_scan_writes_the_clean_block_and_keeps_the_others(scan, faked_main):
    import json
    faked_main.out.write_text(json.dumps({"injected": {"kept": True}}), encoding="utf-8")
    doc = run_main(scan, faked_main)
    assert doc["injected"] == {"kept": True} and doc["clean"]["leads"] == 144 and doc["clean"]["gaps"] == 0
