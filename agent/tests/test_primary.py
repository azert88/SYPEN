"""One `Primary` view of the investigated subject: a verdict when there is one, else the first physics lead."""
from __future__ import annotations

from datetime import timedelta

import energymind_contracts as c
from energymind_agent.case.inquiry import primary_of, window_ref
from tests.helpers import NOW, verdict


def _incident(verdicts, leads=()):
    return c.IncidentSnapshot(
        incident_id="I17", incident_version=1, evidence_version=c.sha256_of({"i": 1}), node_ids=["H12"],
        opened_at=NOW - timedelta(minutes=15), verdicts=list(verdicts), leads=list(leads), topology_snapshot_id="G44")


def test_primary_of_verdict_matches_verdict_fields():
    v = verdict(label="measurement_problem", conf=0.8, channels=("v", "p"))
    p = primary_of(_incident([v]))
    assert (p.node_id, p.start, p.end) == (v.node_id, v.start, v.end)
    assert p.channels == v.channels and p.label == v.label
    assert p.confidence == v.confidence and p.probs == v.probs and p.scored
    assert p.missing == v.missing and p.physics_checks == v.physics_checks
    assert p.evidence_ids == v.evidence_ids and p.window_id == v.window_id
    assert p.content_hash == v.content_hash and p.topology_snapshot_id == v.topology_snapshot_id
    assert p.verdict is v and p.lead is None


def test_primary_of_physics_lead_has_no_confidence():
    lead = c.LeadRef(node_id="H12", start=NOW - timedelta(minutes=20), end=NOW - timedelta(minutes=5),
                     origin="physics", law_evidence_id="EV-L-1", violated_laws=["energy_balance"], channels=["s"])
    p = primary_of(_incident([], [lead]))
    assert p.label == "unresolved" and p.confidence is None and p.probs is None and not p.scored
    assert p.channels == ["s"] and p.evidence_ids == ["EV-L-1"]
    assert p.missing == [] and p.physics_checks == [] and p.verdict is None and p.lead is lead
    assert (p.node_id, p.start, p.end) == ("H12", lead.start, lead.end)


def test_window_ref_unchanged_for_verdicts():
    v = verdict().model_copy(update={"window_id": ""})
    expected = "W-" + c.sha256_of({"node": v.node_id, "start": v.start.isoformat(), "end": v.end.isoformat()})[7:19]
    assert window_ref(v) == expected
    assert window_ref(primary_of(_incident([v]))) == expected
    assert window_ref(verdict()) == "W44"
