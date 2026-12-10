"""End to end against the running layer (start it with scripts/run_stack.py). No double anywhere on this path:
real dataset, real power flow, real checks, reference detector, real policy, real approval service, real Groq.

    .venv\\Scripts\\python -m pytest tests_e2e -q
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import httpx
import pytest

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT / "scripts"))
from testbench_cli import run_one, stack_key  # noqa: E402

URL = "http://127.0.0.1:8000"


def _up() -> bool:
    try:
        return httpx.get(URL + "/healthz", timeout=2).status_code == 200
    except httpx.TransportError:
        return False


pytestmark = pytest.mark.skipif(not _up(), reason="the layer is not running (scripts/run_stack.py)")


@pytest.fixture(scope="module")
def client():
    return httpx.Client(base_url=URL, headers={"X-API-Key": stack_key()}, timeout=60)


def test_every_service_is_ready():
    assert httpx.get(URL + "/readyz", timeout=5).json()["ready"] is True
    for port in (8101, 8102, 8103, 8105):
        assert httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=5).status_code == 200


@pytest.mark.parametrize("name", ["1_real_grid_event.json", "2_isolated_meter_bias.json", "5_ambiguous_case.json"])
def test_report_demo_case_meets_its_expectations(client, name):
    res = run_one(client, AGENT / "scenarios" / "report_demo" / name, approve=False, reveal=True, timeout_s=600)
    assert res["status"] in ("done", "awaiting_approval"), res.get("error")
    grade = res["reveal"]["grade"]
    assert grade["passed"] is True, grade


def test_feeder_down_still_ends_with_a_valid_proposal(client):
    res = run_one(client, AGENT / "scenarios" / "chaos" / "feeder_service_down.json", approve=False, reveal=True,
                  timeout_s=600)
    assert res["status"] in ("done", "awaiting_approval") and res["investigations"]
    assert res["investigations"][0]["status"] in ("unresolved", "fallback")


def test_the_truth_never_reaches_the_agent():
    audit = (AGENT / "data" / "stack" / "agent" / "audit.jsonl").read_text(encoding="utf-8")
    for token in ('"severity"', '"subtype"', "labels.jsonl", '"affected_nodes"', '"clipped_from_min"'):
        assert token not in audit, token


def test_tamper_is_detected_on_a_copy(client):
    r = client.post("/v1/testbench/tamper", json={"entry": 2}).json()
    assert r["chain_valid_after_edit"] is False and r["first_broken_entry"] == r["edited_entry"]
    assert r["real_log_valid"] is True


def test_backup_restore_keeps_the_chain_and_the_replay(tmp_path):
    """The runbook's backup: copy the data directory; restore it elsewhere; replay must still verify."""
    from energymind_agent.infra.replay import replay
    src = AGENT / "data" / "stack" / "agent"
    dst = tmp_path / "restored"
    shutil.copytree(src, dst)
    rows = [json.loads(x) for x in (dst / "audit.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    incident = next(e["incident_id"] for e in reversed(rows) if e.get("type") == "proposal")
    r = replay(dst, incident)
    assert r["chain_valid"] and r["trace"]
