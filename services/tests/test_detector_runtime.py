"""The detector runtime: the ML owner's detector as a plugin, any feature source, a stream to the agent.
Their code runs unchanged; tests that need their folder or the injected table skip, with the reason, without them."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energymind_services.detector.runtime.plugin import DetectorPlugin, PluginError
from energymind_services.settings import ROOT, load_yaml

RUNTIME = load_yaml("detector_runtime_lgbm.yaml")
FOLDER = (ROOT / RUNTIME["plugin"]["dir"]).resolve()
HAVE_FOLDER = (FOLDER / RUNTIME["plugin"]["score"]["file"]).exists()
needs_folder = pytest.mark.skipif(not HAVE_FOLDER, reason=f"the detector hand-over folder is not at {FOLDER}")
TZ = "Africa/Tunis"


@pytest.fixture(scope="module")
def plugin() -> DetectorPlugin:
    return DetectorPlugin.load(RUNTIME["plugin"], TZ)


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return pd.read_csv(FOLDER / "examples" / "sample_inputs.csv")


# ---------------------------------------------------------------- Task 1: plugin loader
@needs_folder
def test_the_plugin_loads_their_files_unchanged(plugin, sample):
    assert len(plugin.feature_columns) == 86
    got = plugin.score(sample)
    expected = json.loads((FOLDER / "examples" / "sample_verdicts.json").read_text(encoding="utf-8"))
    assert len(got) == len(expected) == 35
    for g, e in zip(got, expected):
        assert (g["label"], g["probs"], g["content_hash"]) == (e["label"], e["probs"], e["content_hash"])
        assert g["start"].endswith(("+01:00", "+00:00"))          # tagged with the declared timezone


@needs_folder
def test_rows_missing_feature_columns_are_refused_by_count_and_name(plugin, sample):
    with pytest.raises(PluginError, match=r"3 feature columns.*P_TOT"):
        plugin.check(sample.drop(columns=["P_TOT", "U_1", "dP_TOT"]))
    with pytest.raises(PluginError, match="house_id"):
        plugin.check(sample.drop(columns=["house_id"]))


def test_a_folder_without_the_declared_file_is_refused(tmp_path):
    with pytest.raises(PluginError, match="to_verdict.py"):
        DetectorPlugin.load(RUNTIME["plugin"], TZ, folder=tmp_path)


# ---------------------------------------------------------------- Task 2: feature sources
from energymind_services.data.sources import GroundTruthRefused, SourceError  # noqa: E402
from energymind_services.detector.runtime.feature_sources import (  # noqa: E402
    BuilderFeatureSource, TableFeatureSource, open_feature_source)
from energymind_services.settings import load_dataset_config  # noqa: E402

DCFG = load_dataset_config()
TABLE = (ROOT / RUNTIME["features"]["table"]["path"]).resolve()
needs_table = pytest.mark.skipif(not TABLE.exists(), reason=f"the injected feature table is not at {TABLE}")


@pytest.fixture(scope="module")
def table(plugin) -> TableFeatureSource:
    return open_feature_source(RUNTIME, plugin, DCFG)


@needs_folder
@needs_table
def test_table_rows_are_their_sample_inputs(table, plugin, sample):
    """The 35 sample rows, looked up in the table by (house, time), score to the same content hashes: the table IS the
    detector's input, not a copy that drifted."""
    ts = pd.to_datetime(sample["timestamp"])
    got = []
    for h, t in zip(sample["house_id"], ts):
        got.append(table.rows(t, t + pd.Timedelta(minutes=15), nodes=[h]))
    rows = pd.concat(got, ignore_index=True)
    assert len(rows) == 35
    assert [v["content_hash"] for v in plugin.score(rows)] == [v["content_hash"] for v in plugin.score(sample)]


@needs_folder
@needs_table
def test_rows_are_cut_to_the_window_and_sorted(table):
    a = pd.Timestamp("2018-11-02 10:00")
    r = table.rows(a, a + pd.Timedelta(hours=1), nodes=["house_03", "house_01"])
    assert len(r) == 8 and r["timestamp"].min() == a and r["timestamp"].max() < a + pd.Timedelta(hours=1)
    assert list(r["house_id"][:2]) == ["house_01", "house_03"] and r["timestamp"].is_monotonic_increasing
    assert table.nodes() == [f"house_{i:02d}" for i in range(1, 14)] and table.span()[0] == pd.Timestamp("2018-01-01")


def test_a_label_path_is_refused(tmp_path):
    p = tmp_path / "labels_all_houses.parquet"
    pd.DataFrame({"house_id": ["n"], "timestamp": [pd.Timestamp("2018-01-01")], "x": [1.0]}).to_parquet(p)
    with pytest.raises(GroundTruthRefused):
        TableFeatureSource(p, "house_id", "timestamp", ["x"], DCFG)


def test_duplicate_feature_rows_are_refused(tmp_path):
    p = tmp_path / "f.parquet"
    pd.DataFrame({"house_id": ["n", "n"], "timestamp": [pd.Timestamp("2018-01-01")] * 2, "x": [1.0, 2.0]}).to_parquet(p)
    with pytest.raises(SourceError, match="1 duplicate"):
        TableFeatureSource(p, "house_id", "timestamp", ["x"], DCFG)


def test_a_builder_receives_history_and_only_the_window_is_kept():
    seen = {}

    def builder(raw: pd.DataFrame) -> pd.DataFrame:
        seen["span"] = (raw["timestamp"].min(), raw["timestamp"].max())
        return raw[["house_id", "timestamp"]].assign(x=1.0)

    from energymind_services.data.feeder_data import FeederData
    src = BuilderFeatureSource(builder, FeederData.load(DCFG), pd.Timedelta(hours=2), "house_id", "timestamp")
    a = pd.Timestamp("2018-07-14 10:00")
    out = src.rows(a, a + pd.Timedelta(minutes=45), nodes=["house_01"])
    assert seen["span"] == (a - pd.Timedelta(hours=2), a + pd.Timedelta(minutes=30))
    assert list(out["timestamp"]) == [a, a + pd.Timedelta(minutes=15), a + pd.Timedelta(minutes=30)]


def test_builder_kind_without_a_declared_builder_is_refused():
    cfg = {**RUNTIME, "features": {**RUNTIME["features"], "kind": "builder"}}
    with pytest.raises(SourceError, match="builder"):
        open_feature_source(cfg, None, DCFG)


# ---------------------------------------------------------------- Task 3: the stream driver (fake plugin and ports)
from datetime import datetime, timedelta, timezone  # noqa: E402

import energymind_contracts as c  # noqa: E402
from energymind_services.detector.runtime.stream import Event, RunIdentity, StreamDriver, group_events, Ports  # noqa: E402

STEP = timedelta(minutes=15)
D0 = pd.Timestamp("2018-11-02 10:00")
NOW = datetime(2026, 11, 13, 12, 0, tzinfo=timezone.utc)
SETTINGS = {**RUNTIME["stream"], "windows_posted_per_node": 4, "min_alarm_steps": 1, "explain": {"methods": ["shap", "lime"]},
            "wait": {"poll_s": 5, "wait_s": 60, "settled": ["awaiting_approval", "closed"]}}


class FakePlugin:
    feature_columns = ["x"]
    constant_run_id = "run-1"
    on_score = None                     # clock tests: spend time scoring

    def score(self, rows):
        if self.on_score:
            self.on_score()
        out = []
        for _, r in rows.iterrows():
            t = pd.Timestamp(r["timestamp"]).tz_localize(TZ)
            out.append({"incident_id": f"I-{r.house_id}-{t:%Y%m%dT%H%M}", "node_id": r.house_id,
                        "start": t.isoformat(), "end": (t + STEP).isoformat(), "label": r.label,
                        "probs": [0.1, 0.8, 0.1], "confidence": float(r.get("conf", 0.8)),
                        "content_hash": f"sha256:{r.house_id}{t:%H%M}",
                        "model_run_id": "run-1", "model_version": "fake-v1"})
        return out

    def explain(self, rows, methods):
        r = rows.iloc[0]
        t = pd.Timestamp(r["timestamp"]).tz_localize(TZ)
        return [{"artifact_id": f"A-{m}-{r.house_id}", "incident_id": f"I-{r.house_id}-{t:%Y%m%dT%H%M}",
                 "node_id": r.house_id, "model_run_id": "run-1", "method": m,     # like theirs: no model_version
                 "fidelity": {"shap": 1.0, "lime": 0.3}[m]} for m in methods]


class FakeSource:
    def __init__(self, labels: dict, conf: dict | None = None):
        """labels: {(house, step index): label}; everything else is normal. conf: {(house, step): confidence}."""
        rows = [{"house_id": h, "timestamp": D0 + k * STEP, "x": 0.0, "label": labels.get((h, k), "normal"),
                 "conf": (conf or {}).get((h, k), 0.8)}
                for k in range(24) for h in ("house_01", "house_02", "house_03")]
        self.df = pd.DataFrame(rows)

    def rows(self, start, end, nodes=None):
        d = self.df[(self.df.timestamp >= pd.Timestamp(start)) & (self.df.timestamp < pd.Timestamp(end))]
        return (d if nodes is None else d[d.house_id.isin(nodes)]).reset_index(drop=True)


class FakePorts:
    def __init__(self, states=None, fail_first=False, dead=False):
        self.clock = NOW
        self.mounts, self.verdicts, self.artifacts, self.sleeps = [], [], [], []
        self.states, self.fail_first, self.dead = states or {}, fail_first, dead

    def ports(self) -> Ports:
        return Ports(self.mount, self.post_verdict, self.post_artifact, self.investigation, lambda: self.clock,
                     self.sleep)

    def mount(self, body):
        self.mounts.append(body)
        return {"mounted": body["mount_id"]}

    def post_verdict(self, body):
        if self.dead:
            raise ConnectionError("agent down")
        if self.fail_first:
            self.fail_first = False
            raise RuntimeError("422 verdict rejected")
        self.verdicts.append(body)
        return {"incident_id": "INC-1", "investigation_id": f"INV-{body['verdict']['node_id']}"}

    def post_artifact(self, a):
        self.artifacts.append(a)

    def investigation(self, i):
        self.polls = getattr(self, "polls", {})
        self.polls[i] = self.polls.get(i, 0) + 1
        if i in getattr(self, "settle_after", {}) and self.polls[i] >= self.settle_after[i]:
            return {"state": "awaiting_approval"}
        return {"state": self.states.get(i, "closed")}

    def sleep(self, s):
        self.sleeps.append(s)
        self.clock += timedelta(seconds=s)


def driver(labels, conf=None, settings=None, **kw):
    fp = FakePorts(**kw)
    return StreamDriver(FakePlugin(), FakeSource(labels, conf), fp.ports(), {**SETTINGS, **(settings or {})}, TZ, step=STEP), fp


def run_events(labels, **kw):
    d, fp = driver(labels, **kw)
    return d.events_mode(D0, D0 + 24 * STEP), fp


def aware(k: int) -> str:
    return (D0 + k * STEP).tz_localize(TZ).isoformat()


def test_events_group_houses_that_alarm_together():
    reports, _ = run_events({("house_01", 4): "physical_event", ("house_02", 5): "physical_event",
                             ("house_03", 20): "measurement_problem"})
    assert [r["nodes"] for r in reports] == [["house_01", "house_02"], ["house_03"]]


def test_a_quiet_gap_splits_a_node_episode():
    vs = [{"node_id": "h", "label": "physical_event", "start": aware(k), "end": aware(k + 1)} for k in (0, 1, 3, 10)]
    events = group_events(vs, STEP, max_gap_steps=1, margin=timedelta(0))
    assert [len(e.verdicts) for e in events] == [3, 1]          # one normal step bridges; six do not


def test_posts_are_in_global_time_order_and_shifted_onto_now():
    _, fp = run_events({("house_02", 4): "physical_event", ("house_01", 5): "physical_event",
                        ("house_02", 6): "physical_event"})
    assert [b["verdict"]["node_id"] for b in fp.verdicts] == ["house_02", "house_01", "house_02"]
    starts = [datetime.fromisoformat(b["verdict"]["start"]) for b in fp.verdicts]
    assert starts == sorted(starts) and datetime.fromisoformat(fp.verdicts[-1]["verdict"]["end"]) == NOW
    assert fp.mounts[0]["data_t0"] == aware(7) and fp.mounts[0]["set_dir"] is None
    assert datetime.fromisoformat(fp.mounts[0]["live_t0"]) == NOW and all(b["source_tz"] == TZ for b in fp.verdicts)


def test_only_the_newest_windows_of_an_episode_are_posted():
    reports, fp = run_events({("house_01", k): "measurement_problem" for k in range(2, 12)})
    keep = SETTINGS["windows_posted_per_node"]
    assert reports[0]["windows"] == 10 and len(fp.verdicts) == keep
    assert datetime.fromisoformat(fp.verdicts[0]["verdict"]["start"]) == NOW - keep * STEP


def test_a_constant_run_id_is_replaced_and_recorded_and_a_real_one_is_kept():
    ident = RunIdentity("run-1", "abc")
    v = ident.apply({"model_run_id": "run-1", "model_version": "m1", "probs": [1, 0, 0], "window": {"k": 1}})
    assert v["model_run_id"] == "m1-abc" and v["window"]["runtime"]["producer_model_run_id"] == "run-1"
    assert v["window"]["k"] == 1
    assert ident.apply({"model_run_id": "R-2026-11-13", "probs": [1, 0, 0]})["model_run_id"] == "R-2026-11-13"
    a = ident.apply({"model_run_id": "run-1", "model_version": "m1"})
    assert a["model_run_id"] == "m1-abc" and "window" not in a


def test_the_newest_window_carries_the_most_faithful_artifact_and_all_are_posted_after():
    _, fp = run_events({("house_01", 4): "physical_event", ("house_01", 5): "physical_event"})
    first, last = fp.verdicts
    assert "attribution" not in first["verdict"] and last["verdict"]["attribution"]["method"] == "shap"
    assert last["verdict"]["attribution"]["model_run_id"] == last["verdict"]["model_run_id"] != "run-1"
    assert {a["method"] for a in fp.artifacts} == {"shap", "lime"}


def test_a_rejected_verdict_or_a_dead_agent_is_reported_and_the_run_goes_on():
    reports, _ = run_events({("house_01", 4): "physical_event", ("house_02", 20): "physical_event"}, fail_first=True)
    assert "422" in reports[0]["errors"][0] and reports[1]["posted"] == 1
    reports, _ = run_events({("house_01", 4): "physical_event", ("house_02", 20): "physical_event"}, dead=True)
    assert len(reports) == 2 and all("agent down" in r["errors"][0] for r in reports)


def test_an_investigation_that_never_settles_is_given_up_after_wait_s():
    reports, fp = run_events({("house_01", 4): "physical_event"}, states={"INV-house_01": "investigating"})
    assert any("gave up" in e for e in reports[0]["errors"]) and sum(fp.sleeps) >= SETTINGS["wait"]["wait_s"]
    assert reports[0]["states"] == {"INV-house_01": "investigating"}


def test_realtime_waits_for_each_window_to_end_before_posting_it():
    d, fp = driver({("house_01", 2): "physical_event"})
    reports = d.realtime_mode(D0, D0 + 4 * STEP)
    assert len(fp.mounts) == 1 and len(fp.verdicts) == 1 and reports[0]["posted"] == 1
    assert datetime.fromisoformat(fp.verdicts[0]["verdict"]["end"]) <= fp.clock
    assert sum(fp.sleeps) >= 3 * STEP.total_seconds()


# ---------------------------------------------------------------- Task 3: their real model on the injected table
@needs_folder
@needs_table
def test_events_mode_on_the_injected_table_posts_valid_verdicts(plugin, table):
    pytest.importorskip("shap")
    fp = FakePorts()
    d = StreamDriver(plugin, table, fp.ports(), {**RUNTIME["stream"], "explain": {"methods": ["shap"]}}, TZ, step=STEP)
    reports = d.events_mode(pd.Timestamp("2018-11-01"), pd.Timestamp("2018-11-03"), limit=1)
    assert reports and reports[0]["posted"] >= 1 and not reports[0]["errors"]
    for body in fp.verdicts:
        v = c.VerdictV1.model_validate(body["verdict"])
        assert v.label != "normal" and v.model_run_id != "run-1" and v.end <= NOW
    assert any(b["verdict"].get("attribution") for b in fp.verdicts)
    runs = {b["verdict"]["model_run_id"] for b in fp.verdicts}
    assert len(runs) == 1 and fp.artifacts and {a["model_run_id"] for a in fp.artifacts} == runs   # late ones attach


# ---------------------------------------------------------------- Task 4: the command line
from energymind_services.detector.runtime.__main__ import main as runtime_main  # noqa: E402


@needs_folder
@needs_table
def test_dry_run_writes_the_files_and_touches_no_network(tmp_path, monkeypatch):
    import httpx

    def no_network(*a, **k):
        raise AssertionError("a dry run opened a network client")

    monkeypatch.setattr(httpx, "Client", no_network)
    monkeypatch.setenv("EMS_DETECTOR_RUNTIME", "detector_runtime_lgbm.yaml")
    assert runtime_main(["--from", "2018-11-01T00:00", "--to", "2018-11-03T00:00", "--limit", "1",
                         "--dry-run", str(tmp_path)]) == 0
    for name in ("verdicts.json", "artifacts.json", "mounts.json", "report.json"):
        assert (tmp_path / name).exists(), name
    verdicts = json.loads((tmp_path / "verdicts.json").read_text(encoding="utf-8"))
    assert verdicts and all(c.VerdictV1.model_validate(b["verdict"]) for b in verdicts)


def test_missing_env_is_refused_with_the_names(monkeypatch, capsys):
    for k in ("EMS_FEEDER_URL", "EMS_ADMIN_KEY", "EMS_AGENT_URL", "EMS_DETECTOR_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit):
        runtime_main(["--from", "2018-11-01T00:00", "--to", "2018-11-02T00:00"])
    err = capsys.readouterr().err
    assert all(k in err for k in ("EMS_FEEDER_URL", "EMS_ADMIN_KEY", "EMS_AGENT_URL", "EMS_DETECTOR_KEY"))


# ---------------------------------------------------------------- review fixes
def test_a_verdict_and_its_artifacts_get_the_same_minted_run_id():
    _, fp = run_events({("house_01", 4): "physical_event"})
    vid = fp.verdicts[0]["verdict"]["model_run_id"]
    assert vid != "run-1" and fp.artifacts and all(a["model_run_id"] == vid for a in fp.artifacts)


def test_one_post_per_house_per_event_by_default():
    assert RUNTIME["stream"]["windows_posted_per_node"] == 1          # each post is an incident version: LLM quota
    d, fp = driver({("house_01", k): "measurement_problem" for k in range(2, 6)})
    d.s = {**SETTINGS, "windows_posted_per_node": RUNTIME["stream"]["windows_posted_per_node"]}
    d.events_mode(D0, D0 + 24 * STEP)
    assert len(fp.verdicts) == 1 and datetime.fromisoformat(fp.verdicts[0]["verdict"]["end"]) == NOW


def test_an_unsettled_investigation_stops_the_run_before_the_next_mount():
    reports, fp = run_events({("house_01", 4): "physical_event", ("house_02", 20): "physical_event"},
                             states={"INV-house_01": "investigating"})
    assert len(fp.mounts) == 1 and "stopped" in reports[-1]["errors"][-1]


def test_a_table_missing_feature_columns_is_refused_by_count_and_name(tmp_path):
    p = tmp_path / "f.parquet"
    pd.DataFrame({"house_id": ["n"], "timestamp": [pd.Timestamp("2018-01-01")], "a": [1.0]}).to_parquet(p)
    with pytest.raises(SourceError, match=r"3 feature columns.*e\.g\. b, c, d"):
        TableFeatureSource(p, "house_id", "timestamp", ["a", "b", "c", "d"], DCFG)


def test_the_report_records_each_posted_verdict_in_data_time_and_the_event_duration():
    reports, fp = run_events({("house_01", 4): "physical_event", ("house_02", 5): "measurement_problem"})
    got = reports[0]["verdicts"]
    assert [(v["node"], v["label"]) for v in got] == [("house_01", "physical_event"), ("house_02", "measurement_problem")]
    assert got[0]["data_start"] == aware(4) and got[0]["confidence"] == 0.8 and got[0]["investigation_id"] == "INV-house_01"
    assert reports[0]["seconds"] >= 0


# ---------------------------------------------------------------- queue mode (jury platform plan Task 2)
def test_queue_mode_posts_each_event_after_the_previous_settled_and_publishes_its_queue():
    d, fp = driver({("house_01", 2): "measurement_problem", ("house_02", 15): "physical_event"},
                   states={"INV-house_01": "closed", "INV-house_02": "closed"})
    seen = []
    reports = d.queue_mode(D0, D0 + 24 * STEP, on_progress=seen.append)
    assert [r["nodes"] for r in reports] == [["house_01"], ["house_02"]]
    assert len(fp.mounts) == 2 and not any(r["injected"] for r in reports)
    queues = [p for p in seen if p["phase"] == "queue"]
    assert queues and len(queues[0]["queue"]) == 2 and queues[0]["queue"][0]["nodes"] == ["house_01"]
    assert any(q["current"] and q["current"]["nodes"] == ["house_02"] for q in queues)
    assert queues[-1]["current"] is None and queues[-1]["queue"] == []           # the stream ended


def test_queue_mode_runs_an_injection_before_the_next_event():
    d, fp = driver({("house_01", 2): "measurement_problem", ("house_02", 15): "physical_event"})
    jobs = []

    def job(drv):
        vs = [v for v in drv.score_range(D0 + 20 * STEP, D0 + 22 * STEP, ["house_03"])]
        return Event(["house_03"], vs or [{"label": "measurement_problem", "node_id": "house_03",
                                           "start": aware(20), "end": aware(21), "probs": [0.1, 0.8, 0.1],
                                           "confidence": 0.8, "incident_id": "I-x", "model_run_id": "run-1"}],
                     datetime.fromisoformat(aware(20)), datetime.fromisoformat(aware(21)), injected="inj-1")

    calls = iter([None, job])
    reports = d.queue_mode(D0, D0 + 24 * STEP, take_injection=lambda: next(calls, None))
    assert [r["injected"] for r in reports] == [None, "inj-1", None]
    assert [r["nodes"] for r in reports] == [["house_01"], ["house_03"], ["house_02"]]


def test_queue_mode_stops_when_asked():
    d, fp = driver({("house_01", 2): "measurement_problem", ("house_02", 15): "physical_event"})
    stop = iter([False, True])
    assert len(d.queue_mode(D0, D0 + 24 * STEP, should_stop=lambda: next(stop, True))) == 1


# ---------------------------------------------------------------- clock mode (live clock plan Task 1)
def _long_wait(d):
    d.s = {**d.s, "wait": {**d.s["wait"], "wait_s": 36000}}
    return d


def test_quiet_steps_tick_at_the_quiet_pace_and_are_published():
    d, fp = driver({})
    seen = []
    d.clock_mode(D0, D0 + 4 * STEP, on_progress=seen.append)
    ticks = [p for p in seen if p["phase"] == "clock"]
    assert len(ticks) == 4 and all(p["pace"] == "fast" for p in ticks) and fp.verdicts == []
    assert sum(fp.sleeps) == pytest.approx(4 * 5, abs=1)
    assert ticks[0]["summary"]["time"] == aware(0) and ticks[0]["summary"]["flagged"] == []


def test_a_flagged_step_is_posted_at_once_and_the_pace_slows():
    d, fp = driver({("house_01", 1): "measurement_problem"}, states={"INV-house_01": "investigating"})
    _long_wait(d)
    seen = []
    d.clock_mode(D0, D0 + 3 * STEP, on_progress=seen.append)
    assert [b["verdict"]["node_id"] for b in fp.verdicts] == ["house_01"] and len(fp.mounts) == 1
    assert fp.mounts[0]["data_t0"] == aware(2)                       # the event ends "now" when it is posted
    assert [p["pace"] for p in seen if p["phase"] == "clock"][1:] == ["investigation", "investigation"]
    # every tick names the run whose incident ids it mounts, so the live screen can follow this run only
    assert {p["run"] for p in seen if p["phase"] == "clock"} == {fp.mounts[0]["mount_id"].split("-")[1]}


def test_a_separate_alarm_waits_until_the_running_case_settles():
    d, fp = driver({("house_01", 1): "measurement_problem", ("house_03", 6): "physical_event"},
                   states={"INV-house_01": "investigating"})
    _long_wait(d)
    fp.settle_after = {"INV-house_01": 600}                # still running when house_03 alarms (looked at every poll)
    seen = []
    d.clock_mode(D0, D0 + 14 * STEP, on_progress=seen.append)
    assert [b["verdict"]["node_id"] for b in fp.verdicts] == ["house_01", "house_03"]
    assert fp.mounts[1]["data_t0"] > fp.mounts[0]["data_t0"]
    waiting = [p for p in seen if p["phase"] == "clock" and p["queue"]]
    assert waiting and waiting[0]["queue"][0]["nodes"] == ["house_03"]


def test_later_steps_of_the_open_case_are_not_posted_again():
    d, fp = driver({("house_01", 1): "measurement_problem", ("house_01", 2): "measurement_problem"},
                   states={"INV-house_01": "investigating"})
    _long_wait(d)
    d.clock_mode(D0, D0 + 5 * STEP)
    assert [b["verdict"]["node_id"] for b in fp.verdicts] == ["house_01"]


def test_a_slow_step_makes_the_clock_wait_and_say_so():
    d, fp = driver({})
    d.plugin.on_score = lambda: fp.sleep(9)                       # scoring takes longer than the 5 s slot
    seen = []
    d.clock_mode(D0, D0 + 2 * STEP, on_progress=seen.append)
    assert "catching up" in [p["pace"] for p in seen if p["phase"] == "clock"]


def test_an_investigation_that_never_settles_is_released():
    d, fp = driver({("house_01", 1): "measurement_problem", ("house_03", 12): "physical_event"},
                   states={"INV-house_01": "investigating", "INV-house_03": "investigating"})
    reports = d.clock_mode(D0, D0 + 16 * STEP)
    assert any("gave up waiting" in e for r in reports for e in r["errors"])
    assert [b["verdict"]["node_id"] for b in fp.verdicts] == ["house_01", "house_03"]


def test_the_investigation_pace_follows_measured_investigation_times():
    d, fp = driver({("house_01", 1): "measurement_problem"}, states={"INV-house_01": "investigating"})
    _long_wait(d)
    fp.settle_after = {"INV-house_01": 2}                          # settles on its second poll
    seen = []
    d.clock_mode(D0, D0 + 6 * STEP, on_progress=seen.append)
    fast_again = [p for p in seen if p["phase"] == "clock"][-1]
    assert fast_again["pace"] == "fast" and d.investigation_times and d.investigation_times[0] > 0


def test_a_long_fault_is_investigated_once_not_again_after_each_case():
    labels = {("house_01", k): "measurement_problem" for k in range(1, 12)}       # one fault lasting 11 steps
    d, fp = driver(labels, states={"INV-house_01": "investigating"})
    _long_wait(d)
    fp.settle_after = {"INV-house_01": 2}
    d.clock_mode(D0, D0 + 16 * STEP)
    assert [b["verdict"]["node_id"] for b in fp.verdicts] == ["house_01"]


def test_a_new_fault_after_the_house_went_normal_is_investigated_again():
    labels = {("house_01", 1): "measurement_problem", ("house_01", 8): "measurement_problem"}
    d, fp = driver(labels, states={"INV-house_01": "investigating"})
    _long_wait(d)
    fp.settle_after = {"INV-house_01": 2}
    d.clock_mode(D0, D0 + 12 * STEP)
    assert [b["verdict"]["node_id"] for b in fp.verdicts] == ["house_01", "house_01"]


class _Visitor:
    """A Try it stand-in: the visitor's fault is on `house` from step `k0` on."""

    def __init__(self, house, k0):
        self.house, self.k0 = house, k0

    def prepare(self, source):
        pass

    def tag(self, house, t):
        return "inj-1" if house == self.house and pd.Timestamp(t) >= D0 + self.k0 * STEP else None

    def passed(self, t):
        pass


def test_a_visitors_fault_on_the_house_under_investigation_gets_its_own_case():
    labels = {("house_01", 1): "measurement_problem", ("house_01", 3): "measurement_problem"}
    d, fp = driver(labels, states={"INV-house_01": "investigating"})
    _long_wait(d)
    fp.settle_after = {"INV-house_01": 4}
    reports = d.clock_mode(D0, D0 + 12 * STEP, injections=_Visitor("house_01", 3))
    assert [r["injected"] for r in reports] == [None, "inj-1"]
    assert [b["verdict"]["node_id"] for b in fp.verdicts] == ["house_01", "house_01"]


def test_a_visitors_fault_during_an_ongoing_fault_is_not_suppressed():
    labels = {("house_01", k): "measurement_problem" for k in range(1, 12)}
    d, fp = driver(labels, states={"INV-house_01": "investigating"})
    _long_wait(d)
    fp.settle_after = {"INV-house_01": 2}
    reports = d.clock_mode(D0, D0 + 16 * STEP, injections=_Visitor("house_01", 7))
    assert [r["injected"] for r in reports] == [None, "inj-1"]


def test_a_case_that_settles_at_once_is_measured_short_and_frees_the_clock():
    # review finding: the time was measured once per tick, so it could never fall below the pace itself
    d, fp = driver({("house_01", 1): "measurement_problem", ("house_03", 2): "physical_event"},
                   states={"INV-house_01": "investigating", "INV-house_03": "investigating"})
    _long_wait(d)
    fp.settle_after = {"INV-house_01": 1, "INV-house_03": 1}       # settled at the first look
    d.clock_mode(D0, D0 + 6 * STEP)
    poll = d.s["wait"]["poll_s"]
    assert d.investigation_times and d.investigation_times[0] <= poll + 1
    # the second case started right after the first settled, not a whole default pace (400 s) later
    t0, t1 = (datetime.fromisoformat(m["live_t0"]) for m in fp.mounts[:2])
    assert (t1 - t0).total_seconds() < 400


def test_every_house_is_published_at_every_step():
    d, fp = driver({("house_02", 1): "measurement_problem"}, states={"INV-house_02": "investigating"})
    _long_wait(d)
    seen = []
    d.clock_mode(D0, D0 + 3 * STEP, on_progress=seen.append)
    ticks = [p for p in seen if p["phase"] == "clock"]
    assert all(set(t["summary"]["scores"]) == {"house_01", "house_02", "house_03"} for t in ticks)
    flagged = ticks[1]["summary"]["scores"]["house_02"]
    assert flagged["label"] == "measurement_problem" and flagged["p"] == 0.8
    assert ticks[0]["summary"]["scores"]["house_01"]["label"] == "normal" and ticks[0]["summary"]["scored_at"]


# ---------------- an alarm opens a case only once it lasted min_alarm_steps; its strongest step is posted
TWO = {"min_alarm_steps": 2, "windows_posted_per_node": 1}


def test_the_shipped_runtime_waits_for_a_second_flagged_step():
    assert load_yaml("detector_runtime.yaml")["stream"]["min_alarm_steps"] == 2      # the v4 runtime the platform runs


def test_a_one_step_alarm_opens_no_case():
    d, fp = driver({("house_01", 1): "measurement_problem"}, settings=TWO)
    d.clock_mode(D0, D0 + 6 * STEP)
    assert fp.verdicts == [] and fp.mounts == []


def test_a_two_step_alarm_opens_its_case_on_the_second_step_with_its_strongest_step():
    d, fp = driver({("house_01", 1): "measurement_problem", ("house_01", 2): "measurement_problem"},
                   conf={("house_01", 1): 0.3, ("house_01", 2): 0.9}, settings=TWO, states={"INV-house_01": "investigating"})
    _long_wait(d)
    d.clock_mode(D0, D0 + 5 * STEP)
    assert len(fp.verdicts) == 1 and fp.verdicts[0]["verdict"]["confidence"] == 0.9
    assert fp.mounts[0]["data_t0"] == aware(3)                       # opened when the second step ended


def test_one_normal_step_between_two_flagged_steps_still_makes_one_alarm():
    d, fp = driver({("house_01", 1): "measurement_problem", ("house_01", 3): "measurement_problem"}, settings=TWO)
    d.clock_mode(D0, D0 + 6 * STEP)
    assert len(fp.verdicts) == 1


def test_a_visitors_one_step_fault_still_gets_its_case():
    d, fp = driver({("house_01", 3): "measurement_problem"}, settings=TWO)
    d.clock_mode(D0, D0 + 8 * STEP, injections=_Visitor("house_01", 3))
    assert [b["verdict"]["node_id"] for b in fp.verdicts] == ["house_01"]


def test_events_mode_drops_short_alarms_and_posts_the_strongest_step():
    labels = {("house_01", 2): "measurement_problem", **{("house_02", k): "physical_event" for k in range(8, 12)}}
    d, fp = driver(labels, conf={("house_02", 9): 0.97}, settings=TWO)
    reports = d.events_mode(D0, D0 + 24 * STEP)
    assert [r["nodes"] for r in reports] == [["house_02"]]
    assert [b["verdict"]["confidence"] for b in fp.verdicts] == [0.97]


# ---------------- an alarm whose confidence never reaches min_case_confidence is not shown
LOW = {**TWO, "min_case_confidence": 0.15}


def test_the_shipped_runtime_hides_alarms_under_15_percent():
    assert load_yaml("detector_runtime.yaml")["stream"]["min_case_confidence"] == 0.15


def test_an_alarm_that_stays_under_the_floor_opens_no_case_and_is_not_queued():
    labels = {("house_01", k): "measurement_problem" for k in (1, 2, 3)}
    d, fp = driver(labels, conf={("house_01", k): 0.1 for k in (1, 2, 3)}, settings=LOW)
    seen = []
    d.clock_mode(D0, D0 + 8 * STEP, on_progress=seen.append)
    assert fp.verdicts == [] and all(not p["queue"] for p in seen if p["phase"] == "clock")


def test_an_alarm_that_rises_over_the_floor_opens_its_case_on_that_step():
    labels = {("house_01", k): "measurement_problem" for k in (1, 2, 3)}
    d, fp = driver(labels, conf={("house_01", 1): 0.1, ("house_01", 2): 0.1, ("house_01", 3): 0.4}, settings=LOW)
    d.clock_mode(D0, D0 + 8 * STEP)
    assert [b["verdict"]["confidence"] for b in fp.verdicts] == [0.4]


def test_events_mode_drops_alarms_under_the_floor():
    labels = {**{("house_01", k): "measurement_problem" for k in (2, 3)},
              **{("house_02", k): "physical_event" for k in (12, 13)}}
    d, fp = driver(labels, conf={("house_01", 2): 0.05, ("house_01", 3): 0.12}, settings=LOW)
    assert [r["nodes"] for r in d.events_mode(D0, D0 + 24 * STEP)] == [["house_02"]]


def test_the_posted_window_ends_now_when_the_strongest_step_is_not_the_last():
    # 2026-12-10 live: the strongest step ended 15 min before the event, so every case was born 900 s old and the
    # policy (max_evidence_age_s 900) denied all its actions; the case is opened at the end of the window it is sent
    d, fp = driver({("house_01", 1): "measurement_problem", ("house_01", 2): "measurement_problem"},
                   conf={("house_01", 1): 0.9, ("house_01", 2): 0.3}, settings=TWO, states={"INV-house_01": "investigating"})
    _long_wait(d)
    d.clock_mode(D0, D0 + 5 * STEP)
    [body] = fp.verdicts
    assert body["verdict"]["confidence"] == 0.9
    assert fp.mounts[0]["data_t0"] == aware(2)                       # "now" is the end of the step that was sent
    assert datetime.fromisoformat(body["verdict"]["end"]) == datetime.fromisoformat(fp.mounts[0]["live_t0"])   # not born old
