"""Events committed with the changes they report, latency metrics, and the replay tool (FINISH_PLAN Task 13)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

import energymind_contracts as c
from energymind_agent.coordination.coordinator import LocalIncidentCoordinator
from energymind_agent.infra.replay import replay
from energymind_agent.service.metrics import Metrics
from energymind_agent.infra.store import Store

from doubles import FakeGrid
from env import Env
from helpers import POLICY_PATH, verdict


def test_incident_versions_are_monotonic_in_events(tmp_path):
    env = Env(tmp_path)
    coord = LocalIncidentCoordinator(env.store, env.clock, env.scope, env.policy, grid=FakeGrid())
    coord.ingest(verdict("H11", label="physical_event", conf=0.8))
    coord.ingest(verdict("H12", label="physical_event", conf=0.7))
    evs = [e for _, e in env.store.events_after(0, 100) if e["event_type"] == "incident.updated.v1"]
    assert [e["entity_version"] for e in evs] == [1, 2]
    for e in evs:
        env_ = c.EventEnvelope.model_validate(e)           # the hash of the payload is verified by the contract
        assert env_.producer == "energymind-agent"


def test_no_event_without_commit_and_no_commit_without_event(tmp_path, monkeypatch):
    store = Store(tmp_path / "a.db")

    def boom(db, event):
        raise RuntimeError("crash between the two writes")
    monkeypatch.setattr(Store, "_outbox", staticmethod(boom))
    with pytest.raises(RuntimeError):
        store.incident_commit("INC-X", "F", {"incident_id": "INC-X"}, 1, event={"event_id": "e"})
    assert store.incident_get("INC-X") is None and store.latest_version("INC-X") == 0
    assert store.events_after(0, 10) == []


def test_an_investigation_emits_its_proposal_decisions_and_executions(tmp_path):
    env = Env(tmp_path, version=3)
    env.engine().investigate(env.request)
    types = [e["event_type"] for _, e in env.store.events_after(0, 100)]
    assert "investigation.updated.v1" in types and "decision.recorded.v1" in types
    assert "execution.completed.v1" in types
    again = Env(tmp_path, version=3).engine()                 # a replayed node re-emits the same event ids
    before = len(env.store.events_after(0, 1000))
    again.run(env.thread)
    assert len(env.store.events_after(0, 1000)) == before


def test_replay_reproduces_every_decision(tmp_path):
    env = Env(tmp_path, version=3)
    env.engine().investigate(env.request)
    r = replay(tmp_path, "I17", policy_path=str(POLICY_PATH), checkpoint_target=env.checkpoint_target)
    assert r["chain_valid"] and r["policy_replay"] and r["all_policy_decisions_reproduced"]
    steps = [x["step"] for x in r["trace"]]
    for s in ("Committed input", "Local evidence", "Grid context", "Incident", "Proposal and policy"):
        assert s in steps


def test_replay_detects_an_edited_log_entry(tmp_path):
    env = Env(tmp_path, version=3)
    env.engine().investigate(env.request)
    p = Path(tmp_path / "audit.jsonl")
    lines = p.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[2])
    row["status"] = "forged"
    lines[2] = json.dumps(row, sort_keys=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = replay(tmp_path, "I17", policy_path=str(POLICY_PATH), checkpoint_target=env.checkpoint_target)
    assert r["chain_valid"] is False and r["first_broken_entry"] == 2


def test_replay_reports_a_changed_policy_instead_of_hiding_it(tmp_path):
    env = Env(tmp_path, version=3)
    env.engine().investigate(env.request)
    pol = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    pol["version"] = "policy-9.9"
    other = tmp_path / "policy.yaml"
    other.write_text(yaml.safe_dump(pol), encoding="utf-8")
    r = replay(tmp_path, "I17", policy_path=str(other), checkpoint_target=env.checkpoint_target)
    assert r["policy_replay"] and all(x["replayed"] is None and "not comparable" in x["note"] for x in r["policy_replay"])


def test_latency_histograms_are_exposed(tmp_path):
    env = Env(tmp_path)
    m = Metrics(env.store)
    m.observe({"type": "tool_call", "tool": "run_supported_check", "status": "unsupported", "duration_ms": 120,
               "check_id": "noise_level"})
    m.observe({"type": "investigation_timing", "seconds": 4.2})
    m.observe({"type": "llm_call", "purpose": "plan", "status": "ok", "accepted": False, "latency_ms": 900})
    m.observe({"type": "policy_decision", "outcome": "deny", "reason": "evidence too old"})
    text = m.render().decode()
    for name in ("em_investigation_seconds_bucket", "em_tool_seconds_bucket", "em_llm_seconds_bucket",
                 'em_unsupported_checks_total{check="noise_level"}', "em_policy_denials_total", "em_llm_fallbacks_total",
                 "em_ingestion_lag_seconds_bucket"):
        assert name in text, name
