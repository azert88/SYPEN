"""Conformance suite for the GRAPH service (node context from Neo4j, contract 2.2.0). Run it against YOUR service.

    set EMC_CONTEXT_URL=http://host:port      (serves GET /v1/nodes/{id}/context)
    set EMC_SCOPE_TOKEN=<a valid scope token for EMC_ASSET>    set EMC_ASSET=<an asset id you know>
    python -m pytest conformance -q

Only the node's identity is required by the contract: this suite never fails because a part is ABSENT. It fails when a
part that IS present is wrong (inconsistent with the snapshot, self-contradicting, or unstable between calls).
"""
from __future__ import annotations

import os

import httpx
import pytest

import energymind_contracts as c

URL, TOKEN, ASSET = os.environ.get("EMC_CONTEXT_URL"), os.environ.get("EMC_SCOPE_TOKEN", ""), os.environ.get("EMC_ASSET", "")
pytestmark = pytest.mark.skipif(not (URL and TOKEN and ASSET), reason="EMC_CONTEXT_URL / EMC_SCOPE_TOKEN / EMC_ASSET")


@pytest.fixture(scope="module")
def http():
    return httpx.Client(timeout=30)


@pytest.fixture(scope="module")
def ctx(http) -> c.NodeContext:
    r = http.get(f"{URL}/v1/nodes/{ASSET}/context", params={"scope_token": TOKEN})
    assert r.status_code == 200, r.text[:300]
    return c.NodeContext.model_validate(r.json())


def test_context_is_a_valid_contract_message_about_the_asset(ctx):
    assert ctx.asset.asset_id == ASSET


def test_refuses_a_bad_scope(http):
    r = http.get(f"{URL}/v1/nodes/{ASSET}/context", params={"scope_token": "scope.forged.0"})
    assert r.status_code == 403 and c.ErrorBody.model_validate(r.json()).error.code == "UNAUTHORIZED_SCOPE"


def test_unknown_asset_is_refused_never_invented(http):
    r = http.get(f"{URL}/v1/nodes/__no_such_asset__/context", params={"scope_token": TOKEN})
    assert r.status_code in (403, 404)


def test_same_snapshot_same_content(http, ctx):
    if ctx.topology_snapshot_id is None:
        pytest.skip("no snapshot id sent")
    again = c.NodeContext.model_validate(http.get(
        f"{URL}/v1/nodes/{ASSET}/context", params={"scope_token": TOKEN, "snapshot": ctx.topology_snapshot_id}).json())
    assert again.topology_snapshot_id == ctx.topology_snapshot_id and again.snapshot_hash == ctx.snapshot_hash
    assert again.model_dump() == ctx.model_dump()          # a snapshot is immutable


def test_shared_impedances_agree_with_the_zone_it_sends(ctx):
    """r_common/x_common sent for a neighbour must equal what the sent zone subgraph gives (1 % or 1 mΩ)."""
    checked = 0
    for n in ctx.neighbours:
        if n.r_common_ohm is None or n.x_common_ohm is None:
            continue
        rx = c.shared_path_impedance(ctx, n.asset_id)
        if rx is None:
            continue                                        # the zone is too partial to recompute: not a failure
        for sent, computed in ((n.r_common_ohm, rx[0]), (n.x_common_ohm, rx[1])):
            assert abs(sent - computed) <= max(0.01 * computed, 1e-3), (n.asset_id, sent, computed)
        checked += 1
    if checked == 0:
        pytest.skip("no neighbour with both r/x_common and a recomputable zone path")


def test_meters_it_refers_to_are_described(ctx):
    declared = {m.meter_id for m in ctx.meters}
    for n in ctx.neighbours:
        if n.meter_id and n.has_independent_meter and declared:
            assert n.meter_id in declared, f"neighbour meter {n.meter_id} is referenced but not described in meters"


def test_inferred_edges_are_never_presented_as_verified(ctx):
    for el in [ctx.asset, *ctx.meters, *ctx.supply_path, *(ctx.zone.branches if ctx.zone else [])]:
        if el.provenance.inferred:
            assert el.provenance.source == "inferred"


def test_zone_members_belong_to_the_zone(ctx):
    if ctx.boundary is None or ctx.asset.zone_id is None:
        pytest.skip("no boundary or zone id sent")
    assert ASSET in ctx.boundary.zone_members, "the node must be a member of its own boundary zone"
