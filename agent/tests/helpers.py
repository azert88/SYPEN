"""Builders shared by the tests. Real contract objects, no mocks."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import energymind_contracts as c

UTC = timezone.utc
NOW = datetime(2026, 7, 14, 17, 15, 30, tzinfo=UTC)
EX = Path(__file__).resolve().parents[2] / "contracts" / "examples"
POLICY_PATH = Path(__file__).resolve().parents[1] / "configs" / "policy.yaml"
EV_VERSION = "sha256:" + "0" * 64


def example(name: str) -> dict:
    return json.loads((EX / f"{name}.json").read_text(encoding="utf-8"))


def rec(*lineage: str, eid: str = "E1", kind: str = "feeder_check") -> c.EvidenceRecord:
    return c.EvidenceRecord(evidence_id=eid, kind=kind, produced_by="test", source_lineage=list(lineage),
                            content_hash="sha256:" + "1" * 64, created_at=NOW)


def result(check_id: str, outcome: str, lineage: list[str], *, eid: str = "E94", supported: bool = True,
           passed: bool | None = True) -> c.CheckResult:
    return c.CheckResult(
        request_check_id=check_id, evidence_id=eid,
        check=c.PhysicsCheckV1(check_id=check_id, supported=supported, passed=passed if supported else None),
        outcome=outcome, source_lineage=lineage, duration_ms=1)


def verdict(node: str = "H12", *, label: str = "unresolved", conf: float = 0.45, channels=("v",),
            hypotheses=("sensor_bias:v", "service_connection_fault", "grid_voltage_event"),
            checks=None, incident: str = "I17", evidence=("E92",), missing=("neighbour_voltage",),
            novel: bool | None = False, probs=None) -> c.VerdictV1:
    if probs is None:
        rest = (1 - conf) / 2
        probs = {"normal": [conf, rest, rest], "measurement_problem": [rest, conf, rest],
                 "physical_event": [rest, rest, conf], "unresolved": [rest, conf, rest]}[label]
    return c.VerdictV1(
        incident_id=incident, node_id=node, start=NOW - timedelta(minutes=20), end=NOW - timedelta(minutes=5),
        probs=probs, label=label, confidence=conf, channels=list(channels),
        physics_checks=checks or [], model_version="detector-v1", policy_version="policy-1.6",
        window_id="W44", evidence_ids=list(evidence), missing=list(missing), hypotheses=list(hypotheses),
        novel_regime=novel)


def request(verdicts=None, *, version: int = 1, max_checks: int = 3, deadline_s: int = 180,
            allowed=None, incident: str = "I17", scope: str = "scope.test") -> c.InvestigationRequest:
    verdicts = verdicts or [verdict(incident=incident)]
    return c.InvestigationRequest(
        idempotency_key=f"{incident}:v{version}", scope_token=scope,
        incident=c.IncidentSnapshot(
            incident_id=incident, incident_version=version,
            evidence_version=c.sha256_of({"i": incident, "v": version}), node_ids=sorted({v.node_id for v in verdicts}),
            feeder_id="F1", opened_at=NOW - timedelta(minutes=15), verdicts=verdicts,
            topology_snapshot_id="G44"),
        constraints=c.InvestigationConstraints(
            max_checks=max_checks, deadline=NOW + timedelta(seconds=deadline_s), policy_version="policy-1.6",
            allowed_actions=allowed or [a.value for a in c.ActionType]))
