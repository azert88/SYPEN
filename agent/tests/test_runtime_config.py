"""Runtime values come from configs/, are validated, are pinned per investigation, and the LLM is required or visibly
degraded (FINISH_PLAN Task 2)."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import yaml

import energymind_contracts as c
from energymind_agent.infra.clock import FakeClock
from energymind_agent.infra.config import Settings, build_llm
from energymind_agent.coordination.coordinator import LocalIncidentCoordinator, normalise_verdict
from energymind_agent.engine import EngineError
from energymind_agent.llm.client import LLMUnavailable
from energymind_agent.coordination.policy import load_policy
from energymind_agent.infra.runtime_config import DEFAULT_PATH, RuntimeConfig
from energymind_agent.coordination.scope import HmacScope
from energymind_agent.infra.store import Store

from doubles import FaultyPort, ScriptedLLM
from env import Env
from helpers import NOW, POLICY_PATH, verdict


def _write(tmp_path: Path, **sections) -> Path:
    data = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))
    for name, values in sections.items():
        data[name] = {**data[name], **values}
    p = tmp_path / "agent.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def test_changing_a_value_in_the_file_changes_behaviour(tmp_path):
    cfg = RuntimeConfig.load(_write(tmp_path, investigation={"deadline_s": 60}))
    clock = FakeClock(NOW)
    coord = LocalIncidentCoordinator(Store(tmp_path / "a.db"), clock, HmacScope(b"k", clock), load_policy(POLICY_PATH),
                                     config=cfg)
    req = coord.ingest(verdict(label="measurement_problem", conf=0.9), feeder_id="FDR")
    assert req.constraints.deadline == NOW + timedelta(seconds=60)
    assert req.constraints.max_checks == cfg.investigation.max_checks


def test_invalid_config_refuses_to_start(tmp_path):
    with pytest.raises(ValueError, match="ceiling"):
        RuntimeConfig.load(_write(tmp_path, investigation={"max_checks": 4}))
    with pytest.raises(ValueError):
        RuntimeConfig.load(_write(tmp_path, investigation={"reserve_s": RuntimeConfig.load().investigation.deadline_s}))
    with pytest.raises(ValueError):
        RuntimeConfig.load().with_values(investigation={"max_checks": 4})


def test_unknown_key_is_refused(tmp_path):
    with pytest.raises(ValueError):
        RuntimeConfig.load(_write(tmp_path, investigation={"max_chekcs": 2}))


def test_version_is_the_hash_of_the_content(tmp_path):
    a = RuntimeConfig.load(_write(tmp_path, claims={"rel_tol": 0.01}))
    b = RuntimeConfig.load(_write(tmp_path, claims={"rel_tol": 0.02}))
    assert a.version != b.version and a.version.startswith("sha256:")


def test_attempt_cap_comes_from_the_config(tmp_path):
    env = Env(tmp_path, label="measurement_problem", conf=0.9)
    cfg = RuntimeConfig.load().with_values(investigation={"max_attempts": 1})
    eng = env.engine(config=cfg, checks=FaultyPort(env.world, "down"))
    res = eng.investigate(env.request)
    state = eng.snapshot(res.investigation_id)
    assert state["attempts"] == 1 and res.proposal is not None


def test_config_version_is_pinned_and_checked_at_resume(tmp_path):
    env = Env(tmp_path, version=3)
    first = env.engine(config=RuntimeConfig.load())
    res = first.investigate(env.request)
    h = env.action(res, "request_inspection").action_hash
    changed = env.engine(config=RuntimeConfig.load().with_values(claims={"rel_tol": 0.05}))
    with pytest.raises(EngineError) as e:
        changed.resume(env.thread, env.resume_request(h))
    assert e.value.code == "PRECONDITION_FAILED"
    assert any(x.get("reason") == "config_changed" for x in env.audit.read() if x["type"] == "superseded")


def test_rationale_follows_the_language(tmp_path):
    env = Env(tmp_path, label="measurement_problem", conf=0.9)
    res = env.engine(language="en").investigate(env.request)
    french = ("Lectures", "marquage", "Une mesure", "valeur brute", "décision", "réversible")
    for a in res.proposal.proposed_actions:
        assert not any(w in a.rationale for w in french), a.rationale
    assert res.proposal.explanation.language == "en"


def test_service_refuses_to_start_without_key_when_llm_required():
    s = Settings(_env_file=None, groq_api_key=None, llm_enabled=True, llm_required=True)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        build_llm(s, FakeClock(NOW))
    off = Settings(_env_file=None, groq_api_key=None, llm_enabled=True, llm_required=False)
    assert build_llm(off, FakeClock(NOW)) is None


def test_llm_is_on_by_default():
    s = Settings(_env_file=None)
    assert s.llm_enabled is True and s.llm_required is True


def test_key_revoked_at_runtime_degrades_visibly(tmp_path):
    env = Env(tmp_path, label="measurement_problem", conf=0.9)

    def revoked(*_):
        raise LLMUnavailable("401 invalid api key")

    eng = env.engine(llm=ScriptedLLM(revoked))
    res = eng.investigate(env.request)
    assert c.proposal_violations(res.proposal, env.request) == []
    assert res.proposal.explanation.generator == "template"
    health = eng.llm_health()
    assert health["ok"] is False and "401" in health["last_error"]
    assert any(e["type"] == "llm_call" and e["status"] != "ok" for e in env.audit.read())


def test_tunis_timezone_comes_from_tzdata():
    raw = verdict(label="measurement_problem", conf=0.9).model_dump(mode="json")
    raw["start"], raw["end"] = "2026-07-14T18:00:00", "2026-07-14T18:15:00"
    tunis = normalise_verdict(dict(raw), source_tz="Africa/Tunis")
    assert tunis.start.utcoffset() == timedelta(hours=1)
    paris = normalise_verdict(dict(raw), source_tz="Europe/Paris")          # any IANA zone, with summer time
    assert paris.start.utcoffset() == timedelta(hours=2)
    with pytest.raises(ValueError):
        normalise_verdict(dict(raw), source_tz="Mars/Olympus")
