"""Leads (physics watch, task 4): the coordinator opens incidents from a violated physical law as well as from a detector
verdict, and the two on one house join one case."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import energymind_contracts as c
import pytest
from energymind_agent.case.leads import Lead

from test_coordinator import make, normalise_verdict, phase1_dict
from test_episodes import window

T0 = datetime(2026, 7, 14, 17, 0, tzinfo=timezone(timedelta(hours=1)))


def physics(node="H12", k=0, laws=("kirchhoff_current",), evidence="E-law-1", feeder="F1") -> Lead:
    start = T0 + timedelta(minutes=15 * k)
    return Lead(node_id=node, start=start, end=start + timedelta(minutes=15), origin="physics", channels=["v"],
                feeder_id=feeder, law_evidence_id=evidence, violated_laws=list(laws))


def verdict_lead(k=0, node="H12", feeder="F1", **over) -> Lead:
    return Lead.from_verdict(normalise_verdict(window(k, node=node, **over), source_tz="Africa/Tunis"), feeder)


def test_physics_lead_opens_incident_without_verdict(tmp_path):
    coord, store, *_ = make(tmp_path)
    req, info = coord.ingest_lead(physics())
    assert req is not None and info["incident_id"] == req.incident.incident_id
    assert req.incident.verdicts == []
    assert req.incident.leads[0].origin == "physics" and req.incident.origin == "physics"
    assert req.incident.leads[0].violated_laws == ["kirchhoff_current"]
    assert req.incident.node_ids == ["H12"]
    ep = store.incident_get(req.incident.incident_id)["episodes"]["H12"]
    assert ep["label"] is None and ep["confidence"] is None and ep["origin"] == "physics"
    assert ep["violated_laws"] == ["kirchhoff_current"]


def test_verdict_and_physics_lead_same_house_join_one_incident(tmp_path):
    coord, *_ = make(tmp_path)
    r1, _ = coord.ingest_lead(verdict_lead(0))
    r2, info = coord.ingest_lead(physics(k=0))
    assert r2 is not None and r2.incident.incident_id == r1.incident.incident_id
    assert r2.incident.incident_version == 2 and r2.incident.origin == "both"
    assert "origin upgraded model -> physics" in info["reason"]
    assert len(r2.incident.verdicts) == 1


def test_a_verdict_joining_a_physics_lead_is_material_and_brings_the_confidence(tmp_path):
    coord, store, *_ = make(tmp_path)
    r1, _ = coord.ingest_lead(physics())
    r2, info = coord.ingest_lead(verdict_lead(0))
    assert r2.incident.incident_id == r1.incident.incident_id and r2.incident.incident_version == 2
    assert info["reason"] == "detector verdict joined physics lead" and r2.incident.origin == "both"
    ep = store.incident_get(r1.incident.incident_id)["episodes"]["H12"]
    assert ep["origin"] == "both" and ep["confidence"] == 0.8 and ep["violated_laws"] == ["kirchhoff_current"]
    # the next windows of the verdict are absorbed again
    assert coord.ingest_lead(verdict_lead(1))[0] is None


def test_same_physics_lead_twice_is_absorbed(tmp_path):
    coord, store, *_ = make(tmp_path)
    r1, _ = coord.ingest_lead(physics())
    r2, info = coord.ingest_lead(physics())
    assert r2 is None and info["absorbed"] is True and info["incident_id"] == r1.incident.incident_id
    assert store.incident_get(r1.incident.incident_id)["version"] == 1


def test_new_violated_law_is_material(tmp_path):
    coord, store, *_ = make(tmp_path)
    r1, _ = coord.ingest_lead(physics())
    r2, info = coord.ingest_lead(physics(k=1, laws=("kirchhoff_current", "energy_balance"), evidence="E-law-2"))
    assert r2 is not None and r2.incident.incident_version == 2
    assert "new law violated: energy_balance" in info["reason"]
    assert r2.incident.leads[0].violated_laws == ["energy_balance", "kirchhoff_current"]
    assert store.incident_get(r1.incident.incident_id)["episodes"]["H12"]["violated_laws"] == [
        "energy_balance", "kirchhoff_current"]
    assert r1.incident.evidence_version != r2.incident.evidence_version


def test_a_physics_lead_of_another_house_on_the_feeder_joins_the_incident(tmp_path):
    coord, *_ = make(tmp_path)
    r1, _ = coord.ingest_lead(physics("H12"))
    r2, info = coord.ingest_lead(physics("H13"))
    assert r2.incident.incident_id == r1.incident.incident_id and r2.incident.node_ids == ["H12", "H13"]
    assert info["reason"] == "a new house in the incident"


def test_a_physics_lead_after_a_quiet_gap_opens_a_new_incident(tmp_path):
    coord, *_ = make(tmp_path)
    r1, _ = coord.ingest_lead(physics(k=0))
    r2, _ = coord.ingest_lead(physics(k=20))
    assert r2.incident.incident_id != r1.incident.incident_id


def test_physics_evidence_enters_the_evidence_version(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a, *_ = make(tmp_path / "a")
    b, *_ = make(tmp_path / "b")
    ra, _ = a.ingest_lead(physics(evidence="E-law-1"))
    rb, _ = b.ingest_lead(physics(evidence="E-law-2"))
    assert ra.incident.evidence_version != rb.incident.evidence_version


def test_event_time_is_the_latest_end_over_verdicts_and_leads(tmp_path):
    coord, store, *_ = make(tmp_path)
    coord.ingest_lead(physics(k=0))
    coord.ingest_lead(physics(k=1, laws=("kirchhoff_current", "energy_balance")))
    events = store.events_after(0, 10)
    assert events[-1][1]["event_time"].startswith("2026-07-14T17:30")       # the newest end, a lead's


def test_physics_leads_do_not_record_detections(tmp_path):
    coord, *_ = make(tmp_path)
    coord.ingest_lead(physics())
    assert coord.repeat_count("H12", ["v"]) == 0


def test_ingest_detail_behaviour_unchanged(tmp_path):
    coord, store, *_ = make(tmp_path)
    r1 = coord.ingest_detail(normalise_verdict(window(0), source_tz="Africa/Tunis"), feeder_id="F1")
    assert r1[0] is not None and r1[1] == {"incident_id": r1[0].incident.incident_id}
    assert r1[0].incident.incident_version == 1 and r1[0].incident.origin == "model"
    assert len(r1[0].incident.verdicts) == 1
    req, info = coord.ingest_detail(normalise_verdict(window(1), source_tz="Africa/Tunis"), feeder_id="F1")
    assert req is None and info["absorbed"] and info["investigation_id"] == f"INV-{r1[0].incident.incident_id}-1"
    req, info = coord.ingest_detail(normalise_verdict(window(2, label="physical_event"), source_tz="Africa/Tunis"),
                                    feeder_id="F1")
    assert req.incident.incident_version == 2
    normal = normalise_verdict(phase1_dict(label="normal"), source_tz="Africa/Tunis")
    assert coord.ingest_detail(normal, feeder_id="F1") == (None, {"incident_id": None,
                                                                  "reason": "normal verdict: no incident"})


def test_priority_orders_physics_first(tmp_path):
    coord, store, *_ = make(tmp_path)
    p, _ = coord.ingest_lead(physics("H01"))
    m, _ = coord.ingest_lead(verdict_lead(0, node="H02"))        # same feeder, same window: one incident
    assert m.incident.incident_id == p.incident.incident_id and m.incident.origin == "both"
    only_model, _ = coord.ingest_lead(Lead.from_verdict(
        normalise_verdict(phase1_dict(node="H50", start="2026-07-14 21:00:00", end="2026-07-14 21:15:00"),
                          source_tz="Africa/Tunis"), "F1"))
    only_physics, _ = coord.ingest_lead(physics("H60", k=40))
    incs = {r.incident.incident_id: store.incident_get(r.incident.incident_id)
            for r in (p, only_model, only_physics)}
    prio = {i: coord.priority(inc) for i, inc in incs.items()}
    assert prio[only_physics.incident.incident_id] == 0
    assert prio[p.incident.incident_id] == 1                      # physics + verdict on the feeder: both
    assert prio[only_model.incident.incident_id] == 2
    ordered = sorted(incs.values(), key=coord.priority)
    assert [x["incident_id"] for x in ordered] == [only_physics.incident.incident_id, p.incident.incident_id,
                                                   only_model.incident.incident_id]


def test_lead_validation():
    with pytest.raises(ValueError):
        Lead(node_id="H1", start=T0, end=T0 + timedelta(minutes=1), origin="model", channels=[])
    with pytest.raises(ValueError):
        Lead(node_id="H1", start=T0, end=T0, origin="physics", channels=[])
    lead = physics()
    ref = lead.ref()
    assert isinstance(ref, c.LeadRef) and ref.origin == "physics" and ref.law_evidence_id == "E-law-1"
