"""Anti-goal of design 2026-11-27: the truth (the dataset's labels, a visitor's injection) never reaches the
investigation. Only the inspection service reads it; the agent never calls that service."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path


AGENT = Path(__file__).resolve().parents[1] / "energymind_agent"
STREAM = Path(__file__).resolve().parents[2] / "services" / "energymind_services"


def test_no_agent_module_imports_the_labels_or_the_inspection_service():
    for f in AGENT.rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert "v3_labels" not in text and "energymind_services.inspection" not in text, f


def test_no_agent_tool_can_ask_for_the_truth():
    from energymind_agent.harness.toolset import build_registry
    names = build_registry().names()
    assert names and not [n for n in names if re.search(r"truth|inspection|label", n)]


def test_the_stream_and_the_detector_never_import_the_labels():
    for pkg in ("replay", "detector", "feeder", "data"):
        for f in (STREAM / pkg).rglob("*.py"):
            assert "v3_labels" not in f.read_text(encoding="utf-8"), f


def test_no_agent_module_names_the_answer_key():
    for f in AGENT.rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert not re.search(r"testbed_truth|evaluation/scenarios|EMS_TRUTH_KEY|em_inspector", text), f


def _stack(monkeypatch):
    spec = importlib.util.spec_from_file_location("run_stack_truth", Path(__file__).resolve().parents[1] / "scripts" / "run_stack.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.root_env = lambda: {"EM_VAULT_DB_PASSWORD": "vlt", "POSTGRES_PASSWORD": "owner", "EM_INSPECTOR_DB_PASSWORD": "insp",
                            "EM_APP_DB_PASSWORD": "app"}
    monkeypatch.setattr(mod, "source_paths", lambda: ("calib", "audit", "results"))
    monkeypatch.setenv("EM_INSPECTOR_DB_PASSWORD", "insp")
    monkeypatch.setenv("EM_TEST_PG_DSN", "postgresql://energymind:owner@127.0.0.1:5432/energymind")    # the owner, in the shell
    return mod


def test_the_agent_process_holds_no_key_that_reads_the_truth(monkeypatch, tmp_path):
    """The agent process is handed its own keys only: the truth key, the inspector database role and the owner's
    password are in the inspection service's environment (or nowhere), never the agent's."""
    mod = _stack(monkeypatch)
    secrets = {k: f"secret-{k}" for k in mod.KEYS}
    envs = mod.env_for(secrets, mod.ports(), tmp_path)
    agent = envs["agent"]
    assert envs["inspection"]["EMS_TRUTH_KEY"] == "secret-TRUTH_KEY"
    values = " ".join(str(v) for v in agent.values())
    assert "secret-TRUTH_KEY" not in values and not [k for k in agent if "TRUTH" in k.upper()]
    assert not [k for k in agent if k in ("EMS_PG_INSPECTOR_DSN", "EM_INSPECTOR_DB_PASSWORD", "POSTGRES_DSN", "POSTGRES_PASSWORD",
                                          "EM_TEST_PG_DSN")]
    assert "em_inspector" not in values and "energymind:" not in values
    # its inspector key (it must hold one to authenticate the inspection service's reports) is not the truth key
    assert agent["EM_INSPECTOR_API_KEY"] == "secret-INSPECTOR_KEY" != envs["inspection"]["EMS_TRUTH_KEY"]


def test_every_key_the_agent_holds_is_refused_by_the_truth_endpoint(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from energymind_services.inspection.app import Inspector, create_app
    mod = _stack(monkeypatch)
    secrets = {k: f"secret-{k}" for k in mod.KEYS}
    envs = mod.env_for(secrets, mod.ports(), tmp_path)
    monkeypatch.setenv("EMS_INSPECTOR_KEY", envs["inspection"]["EMS_INSPECTOR_KEY"])
    monkeypatch.setenv("EMS_TRUTH_KEY", envs["inspection"]["EMS_TRUTH_KEY"])
    truth = [{"id": "S1", "expected_family": "physical_event", "expected_cause": "outage", "expected_action_ids": ["dispatch_crew"],
              "window": {"start": "a", "end": "b"}}]
    ins = Inspector(case_of=lambda i: None, injections=lambda: [], labels=lambda: [], open_tickets=lambda: [],
                    report=lambda *a: None, closed_by_agent=lambda: [], scenarios=lambda: truth)
    client = TestClient(create_app(ins, settings={"poll_s": 3600}))
    assert client.get("/v1/evaluation/scenarios", headers={"X-API-Key": envs["inspection"]["EMS_TRUTH_KEY"]}).json() == truth
    held = {v for v in envs["agent"].values() if isinstance(v, str) and v}            # every value the agent process was given
    assert envs["agent"]["EM_INSPECTOR_API_KEY"] in held
    for key in held:
        assert client.get("/v1/evaluation/scenarios", headers={"X-API-Key": key}).status_code in (401, 403), key
