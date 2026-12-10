"""scripts/run_stack.py: EM_WATCH_ENABLED=1 turns the agent's physics watch on for the stack (nothing is started here)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_stack.py"


@pytest.fixture()
def stack(monkeypatch):
    spec = importlib.util.spec_from_file_location("run_stack_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.root_env = lambda: {}                       # hermetic: never the developer's own .env
    for k in ("POSTGRES_DSN", "POSTGRES_PASSWORD", "EM_NOOSPHERE_DSN", "EM_VAULT_DB_PASSWORD", "EM_APP_DB_PASSWORD",
              "EM_INSPECTOR_DB_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    return mod


def _env(mod, tmp_path):
    secrets = {k: "s" for k in mod.KEYS}
    return mod.env_for(secrets, mod.ports(), tmp_path)["agent"]


def test_the_watch_stays_off_unless_asked(stack, tmp_path, monkeypatch):
    monkeypatch.delenv("EM_WATCH_ENABLED", raising=False)
    monkeypatch.delenv("EM_WATCH_NODES", raising=False)
    env = _env(stack, tmp_path)
    assert "EM_WATCH_ENABLED" not in env and "EM_WATCH_NODES" not in env


def test_the_watch_is_given_the_houses_of_the_dataset(stack, tmp_path, monkeypatch):
    monkeypatch.setenv("EM_WATCH_ENABLED", "1")
    monkeypatch.delenv("EM_WATCH_NODES", raising=False)
    monkeypatch.setattr(stack, "house_ids", lambda: ["house_01", "house_02"])
    env = _env(stack, tmp_path)
    assert env["EM_WATCH_ENABLED"] == "1" and env["EM_WATCH_NODES"] == "house_01,house_02"


def test_a_node_list_given_by_hand_wins(stack, tmp_path, monkeypatch):
    monkeypatch.setenv("EM_WATCH_ENABLED", "1")
    monkeypatch.setenv("EM_WATCH_NODES", "house_07")
    monkeypatch.setattr(stack, "house_ids", lambda: pytest.fail("the dataset must not be read"))
    assert _env(stack, tmp_path)["EM_WATCH_NODES"] == "house_07"


def test_the_house_ids_come_from_the_services_own_dataset_config(stack, tmp_path, monkeypatch):
    if not stack.SPY.exists():
        pytest.skip("the services are not installed")
    (tmp_path / "clean").mkdir()
    (tmp_path / "clean" / "house_inventory.csv").write_text("house_id,name\nhouse_01,a\nhouse_02,b\n", encoding="utf-8")
    monkeypatch.setenv("EMS_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("EM_STACK_DATASET_CONFIG", raising=False)
    assert stack.house_ids() == ["house_01", "house_02"]


# ---------------------------------------------------------------- the demo store (jury plan Task 7)
def _demo(tmp_path):
    demo = tmp_path / "demo"
    (demo / "agent").mkdir(parents=True)
    (demo / "agent" / "audit.jsonl").write_text("{}\n")
    (demo / "RECORDED").write_text("2026-11-26")
    return demo


def test_demo_store_fills_only_an_empty_state(stack, tmp_path):
    demo = _demo(tmp_path)
    assert stack.seed_demo_store(tmp_path / "state", demo) is True
    assert (tmp_path / "state" / "agent" / "audit.jsonl").exists()
    assert stack.seed_demo_store(tmp_path / "state", demo) is False                 # never over a store with a history


def test_a_state_with_its_own_history_is_never_replaced(stack, tmp_path):
    state = tmp_path / "state"
    (state / "agent").mkdir(parents=True)
    (state / "agent" / "audit.jsonl").write_text('{"type": "mine"}\n')
    assert stack.seed_demo_store(state, _demo(tmp_path)) is False
    assert "mine" in (state / "agent" / "audit.jsonl").read_text()


def test_without_any_groq_key_the_agent_runs_without_a_model(stack, tmp_path, monkeypatch):
    # up.ps1 offers "Enter to run without the model": the stack must then start, every case ending 'agent unavailable'
    monkeypatch.setattr(stack, "root_env", lambda: {})
    for k in ("GROQ_API_KEY", "GROQ_API_KEYS", "EM_LLM_REQUIRED"):
        monkeypatch.delenv(k, raising=False)
    assert _env(stack, tmp_path)["EM_LLM_REQUIRED"] == "false"


def test_with_a_groq_key_the_model_stays_required(stack, tmp_path, monkeypatch):
    monkeypatch.setattr(stack, "root_env", lambda: {"GROQ_API_KEYS": "gsk_a,gsk_b"})
    monkeypatch.delenv("EM_LLM_REQUIRED", raising=False)
    assert "EM_LLM_REQUIRED" not in _env(stack, tmp_path)


def test_the_stack_runs_the_simulated_inspector_with_its_own_key(stack, tmp_path):
    secrets = {k: f"s-{k}" for k in stack.KEYS}
    envs = stack.env_for(secrets, stack.ports(), tmp_path)
    assert "INSPECTOR_KEY" in stack.KEYS and stack.ports()["inspection"] == stack.ports()["graph"] + 1
    ins = envs["inspection"]
    assert ins["EMS_INSPECTOR_KEY"] == "s-INSPECTOR_KEY" and ins["EMS_AGENT_URL"].endswith(":8000")
    assert ins["EMS_REPLAY_URL"].endswith(str(stack.ports()["replay"]))
    assert envs["agent"]["EM_INSPECTOR_API_KEY"] == "s-INSPECTOR_KEY"
    assert envs["agent"]["EM_INSPECTION_URL"].endswith(str(stack.ports()["inspection"]))
    assert "INSPECTOR_KEY" not in str({k: v for k, v in envs["replay"].items() if "INSPECTOR" in k})
    assert ins["EMS_TRUTH_KEY"] == "s-TRUTH_KEY" != ins["EMS_INSPECTOR_KEY"]    # the answer key is a key of its own


def test_a_v4_stack_reads_the_v4_calibration_and_detector_audit(stack, tmp_path, monkeypatch):
    monkeypatch.setenv("EM_STACK_DATASET_CONFIG", "configs/dataset_v4.yaml")
    monkeypatch.delenv("EMS_DETECTOR_DIR", raising=False)
    env = _env(stack, tmp_path)
    assert Path(env["EM_CALIBRATION_DIR"]).name == "calibration-v4"
    assert Path(env["EM_DETECTOR_AUDIT"]).parent.name == "bundle_v4"


def test_the_vault_is_on_only_when_postgres_is_configured_and_never_falls_back(stack, tmp_path, monkeypatch):
    monkeypatch.delenv("EM_NOOSPHERE_DSN", raising=False)
    monkeypatch.setattr(stack, "source_paths", lambda: ("calib", "audit", "results"))
    for k in ("POSTGRES_DSN", "POSTGRES_PASSWORD", "QDRANT_URL"):
        monkeypatch.delenv(k, raising=False)
    assert "EM_NOOSPHERE_DSN" not in _env(stack, tmp_path)               # no Postgres configured: card sharing is off
    monkeypatch.setattr(stack, "root_env", lambda: {"POSTGRES_PASSWORD": "p@ss/w", "QDRANT_URL": "http://q:6333"})
    with pytest.raises(SystemExit, match="vault_setup"):                  # never the compose superuser as a fallback
        _env(stack, tmp_path)
    monkeypatch.setattr(stack, "root_env", lambda: {"POSTGRES_PASSWORD": "p@ss/w", "QDRANT_URL": "http://q:6333",
                                                    "EM_VAULT_DB_PASSWORD": "v@l/x"})
    env = _env(stack, tmp_path)
    assert env["EM_NOOSPHERE_DSN"] == "postgresql://em_vault:v%40l%2Fx@127.0.0.1:5432/energymind"
    assert "energymind:" not in env["EM_NOOSPHERE_DSN"] and "p%40ss" not in str(env)       # the owner's password stays out
    assert env["EM_QDRANT_URL"] == "http://q:6333"
    assert env["EM_CLIENT_API_KEY"] and env["EM_TECH_MANAGER_API_KEY"]    # the new roles get stack keys


def test_the_agent_never_inherits_the_database_owner_or_the_other_roles_secrets(stack, tmp_path, monkeypatch):
    monkeypatch.setattr(stack, "source_paths", lambda: ("calib", "audit", "results"))
    for k, v in {"POSTGRES_DSN": "postgresql://energymind:owner@127.0.0.1/energymind", "POSTGRES_PASSWORD": "owner",
                 "EM_APP_DB_PASSWORD": "app", "EM_INSPECTOR_DB_PASSWORD": "insp"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(stack, "root_env", lambda: {"EM_VAULT_DB_PASSWORD": "vlt"})
    env = _env(stack, tmp_path)
    assert env["EM_NOOSPHERE_DSN"].startswith("postgresql://em_vault:vlt@")
    assert not {"POSTGRES_DSN", "POSTGRES_PASSWORD", "EM_APP_DB_PASSWORD", "EM_INSPECTOR_DB_PASSWORD"} & set(env)


def test_new_site_keys_are_never_made_for_a_vault_that_already_holds_sealed_cards(stack, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTGRES_PASSWORD", "o")
    monkeypatch.setattr(stack, "ROOT", tmp_path)
    monkeypatch.setenv("EM_KEYS_DIR", str(tmp_path / "keys"))              # a worktree with no keys of its own
    monkeypatch.setattr(stack, "root_env", lambda: {"POSTGRES_PASSWORD": "o", "EM_VAULT_DB_PASSWORD": "v"})
    calls = []

    class Done:
        returncode = 0
    monkeypatch.setattr(stack.subprocess, "run", lambda cmd, **kw: calls.append(Path(cmd[1]).name) or Done())
    monkeypatch.setattr(stack, "sealed_cards", lambda dsn: 3)
    with pytest.raises(SystemExit, match="3 sealed card.*never open them"):
        stack.ensure_vault()
    assert calls == ["vault_setup.py"]                                      # the owner step ran; keys.py did not
    monkeypatch.setattr(stack, "sealed_cards", lambda dsn: 0)               # a fresh vault: keys are generated
    calls.clear()
    stack.ensure_vault()
    assert calls == ["vault_setup.py", "keys.py"]


def test_the_demo_customers_are_bound_to_the_first_houses(stack):
    s = {k: f"key-{k}" for k in stack.KEYS}
    env = stack.customer_env(s, ["house_01", "house_02", "house_03", "house_04"])["EM_CLIENT_KEYS"]
    assert env == "key-CUSTOMER_KEY_1:house_01,key-CUSTOMER_KEY_2:house_02,key-CUSTOMER_KEY_3:house_03"
    assert stack.customer_env(s, ["house_01"])["EM_CLIENT_KEYS"] == "key-CUSTOMER_KEY_1:house_01"
