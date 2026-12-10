"""The agent reaches the feeder service over HTTP, across processes and virtual environments (FINISH_PLAN Task 6).

The feeder stand-in runs in its own interpreter (services/.venv) on the real published dataset; the agent
talks to it with the contract messages only. No double on this path except the approval store.
"""
from __future__ import annotations

import os
import socket
import subprocess
import time
from datetime import timedelta
from pathlib import Path

import httpx
import pytest

import energymind_contracts as c
from energymind_agent.adapters.http import HttpFeederPort
from energymind_agent.adapters.policy_file import PolicyFilePort
from energymind_agent.infra.audit import JsonlAudit
from energymind_agent.infra.clock import FakeClock, SystemClock
from energymind_agent.infra.config import Settings
from energymind_agent.engine import Engine
from energymind_agent.coordination.executor import SandboxExecutor
from energymind_agent.infra.gateway import Ports
from energymind_agent.coordination.policy import load_policy
from energymind_agent.coordination.scope import HmacScope
from energymind_agent.infra.store import Store
from energymind_agent.infra.wiring import MissingService, build_ports

from doubles import FakeApprovals
from helpers import NOW, POLICY_PATH, request, verdict

SERVICES = Path(__file__).resolve().parents[2] / "services"
PY = SERVICES / ".venv" / "Scripts" / "python.exe"
SECRET = "adapter-test-secret"
pytestmark = pytest.mark.skipif(not PY.exists() or not (SERVICES / "data" / "work" / "calibration" / "current.json").exists(),
                                reason="the services are not installed or not calibrated")


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture()
def feeder(tmp_path):
    port = _port()
    env = {**os.environ, "EMS_SCOPE_SECRET": SECRET, "EMS_ADMIN_KEY": "adm", "EMS_STATE_DIR": str(tmp_path / "svc")}
    proc = subprocess.Popen([str(PY), "-m", "uvicorn", "energymind_services.feeder.app:app", "--port", str(port),
                             "--log-level", "warning"], cwd=SERVICES, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(240):
        try:
            if httpx.get(url + "/readyz", timeout=1).status_code == 200:
                break
        except httpx.TransportError:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.fail("feeder service did not start")
    live0 = NOW.replace(second=0) - timedelta(minutes=NOW.minute % 15)
    httpx.post(url + "/v1/admin/mount", headers={"X-API-Key": "adm"}, timeout=30, json={
        "set_dir": None, "mount_id": "clean", "data_t0": "2018-07-14T18:15:00+01:00", "live_t0": live0.isoformat()})
    yield url, proc
    proc.kill()


def _engine(tmp_path, url):
    clock = FakeClock(NOW)
    store = Store(tmp_path / "agent.db")
    audit = JsonlAudit(tmp_path / "audit.jsonl", clock)
    scope = HmacScope(SECRET.encode(), clock)
    policy = load_policy(POLICY_PATH)
    feeder = HttpFeederPort(url, timeout_s=30)
    ports = Ports(context=feeder, evidence=feeder, checks=feeder, simulation=feeder, grid=feeder,
                  policy=PolicyFilePort(policy, clock), execution=SandboxExecutor(store, clock), approvals=FakeApprovals())
    eng = Engine(ports, store, clock, audit, policy, scope)
    # the token is checked by the service against REAL time: issue it with the real clock
    token = HmacScope(SECRET.encode(), SystemClock()).issue("I17", 1, ["house_07"], None, ttl_s=3600)
    v = verdict("house_07", label="measurement_problem", conf=0.93, hypotheses=("sensor_bias:v",), evidence=("E-det-1",))
    req = request([v], scope=token)
    return eng, req, audit


def test_adapter_end_to_end_over_a_real_socket(tmp_path, feeder):
    url, _ = feeder
    eng, req, audit = _engine(tmp_path, url)
    res = eng.investigate(req)
    p = res.proposal
    assert c.proposal_violations(p, req) == []
    assert res.checks_used >= 1
    calls = [e for e in audit.read() if e["type"] == "tool_call" and e["tool"] == "run_supported_check"]
    assert calls and all(e["status"] in ("ok", "unsupported") for e in calls)
    state = eng.snapshot(res.investigation_id)
    lineages = [tok for rec in state["evidence"].values() for tok in rec["source_lineage"]]
    # The mount is a CLEAN window: nothing deviates, so the power gate makes the remote checks "unsupported" and their
    # meters must not appear as sources (this assertion used to expect neighbour meters: it encoded the lineage leak
    # fixed on 2026-11-07). Real neighbour lineage on a faulted window is asserted end to end in tests_e2e.
    checked = {r["check_id"]: r["outcome"] for r in state["checks_run"]}
    for check_id, outcome in checked.items():
        if outcome == "unsupported":
            assert f"unsupported:{check_id}" in lineages
            assert state["sources"] == 0 or any(o != "unsupported" for o in checked.values())
    assert state["topology_snapshot_id"].startswith("G-")                                  # grid context was read
    assert all(not t.startswith("meter:H1") for t in lineages)                              # nothing from the doubles


def test_service_down_gives_typed_error_and_valid_proposal(tmp_path, feeder):
    url, proc = feeder
    proc.kill()
    proc.wait(timeout=10)
    eng, req, audit = _engine(tmp_path, url)
    res = eng.investigate(req)
    assert res.proposal is not None and c.proposal_violations(res.proposal, req) == []
    assert res.proposal.status in ("unresolved", "fallback")
    assert any(e["type"] == "tool_call" and e["status"] == "error" for e in audit.read())


def test_build_ports_refuses_a_missing_url():
    with pytest.raises(MissingService, match="EM_FEEDER_URL"):
        build_ports(Settings(_env_file=None, groq_api_key="k"), FakeClock(NOW), load_policy(POLICY_PATH))
