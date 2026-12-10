"""The ML owner's detector (energymind_detector/, hand-over 2026-11-12) run UNCHANGED and fed to the agent.
The bridge only adds what their README leaves to us: the dataset's timezone, the replay onto today's clock, and a
measured view that contains the very rows their model scored."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

import energymind_contracts as c
from energymind_services.data.feeder_data import FeederData
from energymind_services.data.scenario_view import load_measured
from energymind_services.detector import handover as h
from energymind_services.settings import load_dataset_config

DIR = Path(__file__).resolve().parents[2] / "detector" / "legacy_lgbm"
pytestmark = pytest.mark.skipif(not (DIR / "to_verdict.py").exists(), reason="the ML hand-over folder is not here")
NOW = datetime(2026, 11, 12, 18, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def rows() -> pd.DataFrame:
    return pd.read_csv(DIR / "examples" / "sample_inputs.csv")


@pytest.fixture(scope="module")
def bridge() -> h.Handover:
    return h.Handover(DIR, load_dataset_config())


@pytest.fixture(scope="module")
def data() -> FeederData:
    return FeederData.load(load_dataset_config())


def test_their_model_gives_their_expected_verdicts_in_our_environment(bridge, rows):
    ours, theirs = bridge.verdicts(rows), json.loads((DIR / "examples" / "sample_verdicts.json").read_text())
    assert [(v["label"], v["probs"], v["content_hash"]) for v in ours] ==            [(v["label"], v["probs"], v["content_hash"]) for v in theirs]


def test_timestamps_carry_the_dataset_timezone_not_utc(bridge, rows):
    v = bridge.verdicts(rows)[0]
    assert v["start"] == "2018-12-25T13:45:00+01:00"       # naive 13:45 in the dataset = Tunis time


def test_normal_rows_open_nothing_and_consecutive_windows_of_a_house_are_one_event(bridge):
    def v(node, hhmm, label="physical_event"):
        s = datetime.fromisoformat(f"2018-12-25T{hhmm}:00+01:00")
        return {"node_id": node, "start": s.isoformat(), "end": (s + timedelta(minutes=15)).isoformat(), "label": label}
    ev = bridge.events([v("house_11", "13:45"), v("house_11", "14:00"), v("house_11", "17:00"),
                        v("house_02", "13:45", "normal"), v("house_04", "13:45")])
    assert [(e.node, len(e.verdicts)) for e in ev] == [("house_04", 1), ("house_11", 2), ("house_11", 1)]


def test_the_measured_view_holds_the_rows_the_model_scored_and_nothing_else_changes(bridge, rows, data, tmp_path):
    r = rows[rows.house_id == "house_09"].iloc[[0]]
    t = pd.Timestamp(r.timestamp.iloc[0]).tz_localize("Africa/Tunis")
    assert data.frame("house_09").loc[t, "v_l1"] > 200 and float(r.U_1.iloc[0]) == 0.0     # the gap being closed
    view = load_measured(data, bridge.write_view(r, data, tmp_path / "set"))
    f = view.frame("house_09")
    assert f.loc[t, "v_l1"] == 0.0 and f.loc[t, "p"] == 0.0 and f.loc[t, "v"] == 0.0
    before = t - pd.Timedelta(minutes=15)
    assert f.loc[before].equals(data.frame("house_09").loc[before])
    assert not (tmp_path / "set" / "labels").exists()             # nothing but measurements is written


def test_replay_puts_each_event_now_and_sends_verdicts_before_their_explanations(bridge, rows, data, tmp_path):
    sent: list[tuple[str, dict]] = []
    out = bridge.replay(rows.iloc[[0, 2]], data, state_dir=tmp_path, now=lambda: NOW, limit=5,
                        mount=lambda body: sent.append(("mount", body)),
                        post_verdict=lambda body: sent.append(("verdict", body)) or {"incident_id": "INC-1"},
                        post_artifact=lambda body: sent.append(("artifact", body)),
                        explain=lambda df: [{"artifact_id": f"X-{i}"} for i in range(len(df))])
    kinds = [k for k, _ in sent]
    assert kinds == ["mount", "verdict", "artifact", "mount", "verdict", "artifact"]       # two events, 13:45 and 15:30
    for (_, m), (_, body) in zip(sent[0::3], sent[1::3]):
        v = c.VerdictV1.model_validate(body["verdict"])
        assert v.end == NOW and v.end - v.start == timedelta(minutes=15)                   # the event ends now
        assert datetime.fromisoformat(m["live_t0"]) == NOW and m["set_dir"]
        assert body["source_tz"] == "Africa/Tunis"
    assert [o["incident_id"] for o in out] == ["INC-1", "INC-1"]


def test_the_limit_counts_events(bridge, rows, data, tmp_path):
    mounts = []
    out = bridge.replay(rows, data, state_dir=tmp_path, now=lambda: NOW, limit=2, mount=mounts.append,
                        post_verdict=lambda b: {}, post_artifact=lambda b: None, explain=None)
    assert len(mounts) == len(out) == 2


def test_their_explanations_join_their_verdicts_and_meet_the_contract(bridge, rows):
    pytest.importorskip("shap"); pytest.importorskip("lime")
    part = rows.iloc[[0]]
    v = bridge.verdicts(part)[0]
    arts = [c.ExplanationArtifact.model_validate(a) for a in bridge.explanations(part)]
    assert sorted(a.method for a in arts) == ["lime", "shap"]
    assert all(a.input_hash == v["content_hash"] and a.node_id == v["node_id"] and
               a.model_run_id == v["model_run_id"] for a in arts)


def test_an_event_of_several_windows_is_explained_on_its_last_window_only(bridge, rows, data, tmp_path):
    """The agent keeps one verdict per house in an incident (the newest): an explanation of an older window would
    explain nothing it holds and be refused."""
    two = rows[(rows.house_id == "house_02") & rows.timestamp.str.startswith("2018-11-18")]
    assert len(two) == 2
    explained = []
    out = bridge.replay(two, data, state_dir=tmp_path, now=lambda: NOW, limit=5, mount=lambda b: None,
                        post_verdict=lambda b: {}, post_artifact=lambda b: None,
                        explain=lambda df: explained.append(list(df.timestamp)) or [])
    assert out[0]["windows"] == 2 and explained == [[sorted(two.timestamp)[-1]]]


def test_the_verdict_carries_its_most_faithful_explanation_so_the_proposal_can_show_it(bridge, rows, data, tmp_path):
    """An artifact posted later reaches the operator page only; embedded (contract 2.3.0) it is in the first proposal."""
    pytest.importorskip("shap"); pytest.importorskip("lime")
    sent = []
    bridge.replay(rows.iloc[[0]], data, state_dir=tmp_path, now=lambda: NOW, limit=1, mount=lambda b: None,
                  post_verdict=lambda b: sent.append(b) or {}, post_artifact=lambda b: None,
                  explain=lambda df: bridge.explanations(df))
    v = c.VerdictV1.model_validate(sent[0]["verdict"])
    assert v.attribution is not None and v.attribution.method == "shap"          # fidelity 1.0 against LIME's ~0.3
    assert v.attribution.input_hash == v.content_hash
