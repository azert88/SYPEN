"""Incident coordinator: Phase 1 verdicts in, versioned scoped investigation requests out (plan Task 2)."""
from __future__ import annotations

from datetime import timedelta

import energymind_contracts as c
import pytest
from energymind_agent.infra.runtime_config import default_config
from energymind_agent.infra.clock import FakeClock
from energymind_agent.coordination.coordinator import LocalIncidentCoordinator, normalise_verdict
from energymind_agent.coordination.policy import load_policy
from energymind_agent.coordination.scope import HmacScope
from energymind_agent.infra.store import Store

from helpers import NOW, POLICY_PATH


def phase1_dict(node="H12", *, label="measurement_problem", conf=0.8, start="2026-07-14 17:00:00",
                end="2026-07-14 17:15:00", channels=("v",), **over) -> dict:
    """Shape of energymind.schemas.Verdict.to_dict() as produced by scripts/demo_end_to_end.py (naive timestamps)."""
    rest = (1 - conf) / 2
    probs = {"measurement_problem": [rest, conf, rest], "physical_event": [rest, rest, conf],
             "normal": [conf, rest, rest], "unresolved": [rest, conf, rest]}[label]
    d = dict(incident_id="INC-001", node_id=node, start=start, end=end, probs=probs, label=label, confidence=conf,
             channels=list(channels), top_features=[{"feature": "res_s", "contribution": 0.4}], physics_checks=[],
             explanation="", model_version="lgbm-1", policy_version="policy-1.0", proposed_action="quarantine_channel",
             window={"t": ["a"], "observed": {"v": [1.0]}, "expected": {"v": [1.0]}}, window_id="", content_hash="",
             model_run_id="", topology_snapshot_id="", evidence_ids=[], contradiction_ids=[], missing=[], hypotheses=[])
    d.update(over)
    return d


def make(tmp_path):
    clock = FakeClock(NOW)
    store = Store(tmp_path / "a.db")
    scope = HmacScope(b"k", clock)
    coord = LocalIncidentCoordinator(store, clock, scope, load_policy(POLICY_PATH))
    return coord, store, clock, scope


def ingest(coord, raw=None, *, feeder="F1", tz="Africa/Tunis", **kw):
    return coord.ingest(normalise_verdict(raw or phase1_dict(**kw), source_tz=tz), feeder_id=feeder)


# ---------------- normalisation (G8) ----------------
def test_naive_phase1_timestamps_get_the_declared_timezone():
    v = normalise_verdict(phase1_dict(), source_tz="Africa/Tunis")
    assert v.start.utcoffset() == timedelta(hours=1) and v.end.utcoffset() == timedelta(hours=1)
    assert normalise_verdict(phase1_dict(), source_tz="UTC").start.utcoffset() == timedelta(0)


def test_an_aware_timestamp_is_left_alone():
    v = normalise_verdict(phase1_dict(start="2026-07-14T17:00:00Z", end="2026-07-14T19:15:00+02:00"), source_tz="Africa/Tunis")
    assert v.start.utcoffset() == timedelta(0) and v.end.utcoffset() == timedelta(hours=2)


def test_unknown_timezone_is_refused_not_guessed():
    with pytest.raises(ValueError):
        normalise_verdict(phase1_dict(), source_tz="Mars/Olympus")


def test_missing_evidence_is_minted_deterministically_and_never_empty():
    a = normalise_verdict(phase1_dict(), source_tz="UTC")
    b = normalise_verdict(phase1_dict(), source_tz="UTC")
    assert a.evidence_ids and a.evidence_ids == b.evidence_ids
    assert normalise_verdict(phase1_dict(node="H13"), source_tz="UTC").evidence_ids != a.evidence_ids


def test_existing_evidence_ids_are_kept():
    assert normalise_verdict(phase1_dict(evidence_ids=["E92"]), source_tz="UTC").evidence_ids == ["E92"]


def test_the_verdict_fields_of_phase1_are_all_accepted():
    v = normalise_verdict(phase1_dict(), source_tz="UTC")
    assert v.label == "measurement_problem" and v.confidence == 0.8 and v.window["observed"]["v"] == [1.0]


def test_an_inconsistent_confidence_is_salvaged_as_unresolved_never_invented():
    # rule changed 2026-11-10 (contract = best case): confidence != prob of label -> unresolved, confidence = max(probs)
    v = normalise_verdict(phase1_dict(confidence=0.3), source_tz="UTC")
    assert v.label == "unresolved" and v.confidence == max(v.probs)


def test_unusable_probabilities_still_raise():
    with pytest.raises(ValueError, match="probabilit"):
        normalise_verdict(phase1_dict(probs=[0.2, 0.2]), source_tz="UTC")


# ---------------- opening incidents ----------------
def test_a_normal_verdict_opens_no_incident(tmp_path):
    coord, *_ = make(tmp_path)
    assert ingest(coord, label="normal", conf=0.9) is None


def test_a_verdict_becomes_a_valid_scoped_request(tmp_path):
    coord, store, clock, scope = make(tmp_path)
    req = ingest(coord)
    inc = req.incident
    assert req.idempotency_key == f"{inc.incident_id}:v1" and inc.incident_version == 1
    assert inc.node_ids == ["H12"] and inc.feeder_id == "F1" and inc.verdicts[0].incident_id == inc.incident_id
    assert scope.check(req.scope_token, "H12") and not scope.check(req.scope_token, "H99")
    assert req.constraints.max_checks == 3 and req.constraints.deadline == NOW + timedelta(seconds=default_config().investigation.deadline_s)
    assert set(req.constraints.allowed_actions) == {a.value for a in c.ActionType}
    assert req.constraints.policy_version == "policy-1.6"
    assert store.latest_version(inc.incident_id) == 1


def test_allowed_actions_come_from_the_policy_file_not_from_the_code(tmp_path):
    clock = FakeClock(NOW)
    pol = load_policy(POLICY_PATH)
    pol = {**pol, "actions": {k: v for k, v in pol["actions"].items() if k != "isolate_load"}}
    coord = LocalIncidentCoordinator(Store(tmp_path / "a.db"), clock, HmacScope(b"k", clock), pol)
    req = coord.ingest(normalise_verdict(phase1_dict(), source_tz="UTC"), feeder_id="F1")
    assert "isolate_load" not in req.constraints.allowed_actions


# ---------------- grouping, versions, ordering ----------------
def test_a_second_verdict_on_the_same_feeder_joins_the_incident_as_a_new_version(tmp_path):
    coord, store, *_ = make(tmp_path)
    r1 = ingest(coord, node="H12", conf=0.9)
    r2 = ingest(coord, phase1_dict("H13", conf=0.6, start="2026-07-14 17:05:00", end="2026-07-14 17:20:00"))
    assert r2.incident.incident_id == r1.incident.incident_id and r2.incident.incident_version == 2
    assert r2.incident.node_ids == ["H12", "H13"]
    assert [v.node_id for v in r2.incident.verdicts] == ["H13", "H12"]      # most cautious (lowest confidence) first
    assert store.latest_version(r1.incident.incident_id) == 2


def test_a_verdict_on_another_feeder_is_a_separate_incident(tmp_path):
    coord, *_ = make(tmp_path)
    a = ingest(coord, feeder="F1")
    b = ingest(coord, feeder="F2")
    assert a.incident.incident_id != b.incident.incident_id


def test_a_verdict_far_in_time_is_a_separate_incident(tmp_path):
    coord, *_ = make(tmp_path)
    a = ingest(coord)
    b = ingest(coord, phase1_dict(start="2026-07-14 21:00:00", end="2026-07-14 21:15:00"))
    assert a.incident.incident_id != b.incident.incident_id


def test_a_newer_verdict_for_the_same_node_replaces_the_old_one(tmp_path):
    coord, *_ = make(tmp_path)
    ingest(coord, conf=0.9)
    r = ingest(coord, phase1_dict(conf=0.5, start="2026-07-14 17:10:00", end="2026-07-14 17:25:00"))
    assert len(r.incident.verdicts) == 1 and r.incident.verdicts[0].confidence == 0.5 and r.incident.incident_version == 2


def test_a_feeder_wide_outage_of_13_houses_is_one_incident(tmp_path):
    coord, *_ = make(tmp_path)
    last = None
    for i in range(1, 14):
        last = ingest(coord, phase1_dict(f"H{i}", label="physical_event", conf=0.5 + i / 100, channels=("v",),
                                         start="2026-07-14 17:00:00", end="2026-07-14 17:15:00"))
    assert len(last.incident.node_ids) == 13 and last.incident.incident_version == 13
    assert last.incident.verdicts[0].confidence == min(v.confidence for v in last.incident.verdicts)


def test_every_node_of_a_grouped_incident_is_inside_the_scope(tmp_path):
    coord, _, _, scope = make(tmp_path)
    ingest(coord, node="H12")
    r = ingest(coord, phase1_dict("H13", start="2026-07-14 17:05:00", end="2026-07-14 17:20:00"))
    assert scope.check(r.scope_token, "H12") and scope.check(r.scope_token, "H13")


# ---------------- under-trust memory ----------------
def test_three_low_confidence_detections_on_one_channel_are_counted(tmp_path):
    coord, *_ = make(tmp_path)
    for i in range(3):
        ingest(coord, phase1_dict(conf=0.6, start=f"2026-07-14 1{i}:00:00", end=f"2026-07-14 1{i}:15:00"))
    assert coord.repeat_count("H12", ["v"]) == 3 and coord.repeat_count("H12", ["p"]) == 0


def test_high_confidence_detections_are_not_counted(tmp_path):
    coord, *_ = make(tmp_path)
    ingest(coord, conf=0.95)
    assert coord.repeat_count("H12", ["v"]) == 0


def test_old_detections_age_out_of_the_window(tmp_path):
    coord, _, clock, _ = make(tmp_path)
    ingest(coord, conf=0.6)
    clock.advance(25 * 3600)
    assert coord.repeat_count("H12", ["v"]) == 0


# ---------------- more evidence ----------------
def test_more_evidence_makes_a_new_version_with_the_remaining_budget(tmp_path):
    coord, store, _, scope = make(tmp_path)
    r1 = ingest(coord, evidence_ids=["E92"])
    r2 = coord.add_evidence(r1.incident.incident_id, ["E100"], remaining_checks=2)
    assert r2.incident.incident_version == 2 and r2.constraints.max_checks == 2
    assert "E100" in r2.incident.feeder_evidence_ids and r2.incident.verdicts == r1.incident.verdicts
    assert r2.incident.evidence_version != r1.incident.evidence_version
    assert store.latest_version(r1.incident.incident_id) == 2 and scope.check(r2.scope_token, "H12")


def test_more_evidence_for_an_unknown_incident_is_an_error(tmp_path):
    coord, *_ = make(tmp_path)
    with pytest.raises(KeyError):
        coord.add_evidence("INC-NOPE", [], remaining_checks=1)


# ---------------- rejected input stays visible ----------------
def test_an_unparseable_verdict_is_kept_visible_not_dropped(tmp_path):
    coord, *_ = make(tmp_path)
    assert coord.ingest_raw({"node_id": "H1", "label": "banana"}, source_tz="UTC", feeder_id="F1") is None
    rej = coord.rejected()
    assert len(rej) == 1 and rej[0]["raw"]["node_id"] == "H1" and rej[0]["reason"]


def test_ingest_raw_accepts_a_good_verdict(tmp_path):
    coord, *_ = make(tmp_path)
    assert coord.ingest_raw(phase1_dict(), source_tz="Africa/Tunis", feeder_id="F1").incident.node_ids == ["H12"]
