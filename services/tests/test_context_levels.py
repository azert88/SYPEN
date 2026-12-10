"""Work item 1 (plan 2026-11-10): the graph stand-in can serve less than the full node context, so the benchmark can
prove the agent's "works on whatever arrives" with numbers. Levels follow NODE_CONTEXT_CONTRACT.md §2 priorities and are
defined in configs/context_levels.yaml, never in code.
"""
from __future__ import annotations

import pytest

import energymind_contracts as c
from energymind_contracts.law_catalog import law_requirements
from energymind_services.data.feeder_data import FeederData
from energymind_services.feeder.context_levels import ContextLevels
from energymind_services.lawdata.adapters import SimbenchContextSource
from energymind_services.settings import load_dataset_config, load_yaml

CFG = load_dataset_config()
NODE = "house_07"


@pytest.fixture(scope="module")
def full():
    return SimbenchContextSource(FeederData.load(CFG), CFG).context(NODE)


@pytest.fixture(scope="module")
def levels():
    return ContextLevels(load_yaml("context_levels.yaml"))


def test_full_level_serves_the_context_unchanged(full, levels):
    assert levels.apply("full", full) == full


def test_partial_level_keeps_identity_meters_and_neighbours_only(full, levels):
    ctx = levels.apply("partial", full)
    assert isinstance(ctx, c.NodeContext)
    assert ctx.asset.asset_id == NODE and ctx.meters and ctx.neighbours
    assert ctx.boundary is None and ctx.supply_path == [] and ctx.zone is None
    assert ctx.asset.contracted_kw is None and ctx.asset.breaker_a is None
    assert all(n.r_common_ohm is None and n.x_common_ohm is None for n in ctx.neighbours)
    assert ctx.topology_snapshot_id == full.topology_snapshot_id      # pinning survives every level


def test_identity_level_keeps_only_the_node(full, levels):
    ctx = levels.apply("identity", full)
    assert ctx.asset.asset_id == NODE and ctx.asset.asset_type == full.asset.asset_type
    assert ctx.meters == [] and ctx.neighbours == [] and ctx.boundary is None and ctx.zone is None


def test_absent_level_serves_nothing(full, levels):
    assert levels.apply("absent", full) is None


def test_an_unknown_level_is_refused(full, levels):
    with pytest.raises(ValueError, match="unknown context level"):
        levels.apply("half", full)


def test_stripped_levels_make_the_zone_laws_not_checkable(full, levels):
    req_full = law_requirements(full)
    for level in ("partial", "identity"):
        req = law_requirements(levels.apply(level, full))
        for law in ("L4_zone_balance_p", "L6_branch_kvl", "L12_thermal_loading"):
            if law in req_full and not req_full[law][0]:          # checkable on the full context
                assert req[law][0], f"{law} should name what is missing at level {level}"


def test_the_mount_chooses_the_level_and_absent_answers_404(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from fastapi.testclient import TestClient

    from energymind_services.feeder.app import create_app
    from energymind_services.feeder.calibrate import load_current
    from energymind_services.feeder.service import FeederService
    from tests.test_feeder_service import DATA0, LIVE0, SECRET, token
    from energymind_services.common import ScopeVerifier
    from energymind_services.data.timeline import ReplayTimeline

    monkeypatch.setenv("EMS_ADMIN_KEY", "admin-k")
    svc = FeederService(FeederData.load(CFG), load_current(), tmp_path, timeline=ReplayTimeline(DATA0, LIVE0))
    client = TestClient(create_app(svc, ScopeVerifier(SECRET)))
    url, q = f"/v1/nodes/{NODE}/context", {"scope_token": token([NODE])}
    assert client.get(url, params=q).json()["boundary"] is not None            # default: full
    mount = {"mount_id": "M1", "data_t0": DATA0.isoformat(), "live_t0": LIVE0.isoformat()}
    for level, check in (("partial", lambda r: r.json()["boundary"] is None and r.json()["meters"]),
                         ("identity", lambda r: r.json()["meters"] == []),
                         ("absent", lambda r: r.status_code == 404)):
        m = client.post("/v1/admin/mount", headers={"X-API-Key": "admin-k"}, json={**mount, "context_level": level})
        assert m.status_code == 200, m.text
        assert check(client.get(url, params=q)), level
    bad = client.post("/v1/admin/mount", headers={"X-API-Key": "admin-k"}, json={**mount, "context_level": "half"})
    assert bad.status_code in (400, 422)


def test_benchmark_files_are_named_per_level_and_full_keeps_the_old_names():
    from energymind_services.benchmark.run import result_path, runs_path
    assert runs_path(31, 7, "full").name == "runs-31-7d.json"
    assert runs_path(31, 7, "partial").name == "runs-31-7d-ctx-partial.json"
    assert result_path("full").name == "agent_eval_real.json"
    assert result_path("identity").name == "agent_eval_real_ctx-identity.json"
