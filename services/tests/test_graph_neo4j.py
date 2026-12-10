"""The grid graph in Neo4j (plan Tasks 3-4). Parity: every house's NodeContext served from Neo4j equals the one built
from the SimBench network today. Needs a reachable Neo4j (NEO4J_URI / NEO4J_PASSWORD in .env); skips with the reason
otherwise. The 503 test runs without one."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import energymind_contracts as c
from energymind_knowledge.graph import GraphContextSource, load_contexts
from energymind_services.common import ScopeVerifier
from energymind_services.graph.app import create_app

ROOT = Path(__file__).resolve().parents[2]


def _env() -> dict:
    out = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return {**out, **os.environ}


def _driver():
    from neo4j import GraphDatabase
    e = _env()
    if not e.get("NEO4J_URI") or not e.get("NEO4J_PASSWORD"):
        pytest.skip("NEO4J_URI / NEO4J_PASSWORD not set")
    d = GraphDatabase.driver(e["NEO4J_URI"], auth=(e.get("NEO4J_USER", "neo4j"), e["NEO4J_PASSWORD"]))
    try:
        d.verify_connectivity()
    except Exception as exc:  # noqa: BLE001
        d.close()
        pytest.skip(f"Neo4j not reachable ({type(exc).__name__}): start it with docker compose")
    return d


@pytest.fixture(scope="module")
def simbench():
    from energymind_services.data.feeder_data import FeederData
    from energymind_services.lawdata.adapters import SimbenchContextSource
    from energymind_services.settings import load_dataset_config
    cfg = load_dataset_config()
    return SimbenchContextSource(FeederData.load(cfg), cfg)


@pytest.fixture(scope="module")
def graph(simbench):
    d = _driver()
    load_contexts(d, [simbench.context(h) for h in simbench.topo.houses], wipe=True)
    yield GraphContextSource(d, simbench.snapshot_id)
    d.close()


def token(nodes, secret=b"s"):
    body = {"i": "I", "v": 1, "n": list(nodes), "f": None, "x": time.time() + 60}
    p = base64.urlsafe_b64encode(json.dumps(body, sort_keys=True).encode()).decode().rstrip("=")
    return f"scope.{p}.{hmac.new(secret, p.encode(), hashlib.sha256).hexdigest()}"


def canonical(ctx: c.NodeContext) -> dict:
    return ctx.model_dump(mode="json")


def test_neo4j_context_equals_the_simbench_context_for_every_house(graph, simbench):
    """Exact on every field but the cable distance: the graph sums the contract's branch impedances (published to
    6 decimals), SimBench sums the unrounded ones, so distances may differ in the 5th decimal (< 1e-4 ohm)."""
    for h in simbench.topo.houses:
        a, b = canonical(graph.context(h)), canonical(simbench.context(h))
        da = [n.pop("electrical_distance_ohm") for n in a["neighbours"]]
        db = [n.pop("electrical_distance_ohm") for n in b["neighbours"]]
        assert a == b, h
        assert all(abs(x - y) < 1e-4 for x, y in zip(da, db)), h


def test_loading_twice_is_idempotent(graph, simbench):
    load_contexts(graph.driver, [simbench.context(h) for h in simbench.topo.houses])
    h = simbench.topo.houses[0]
    assert canonical(graph.context(h)) == canonical(simbench.context(h))


def test_neighbours_are_ranked_by_cable_impedance(graph, simbench):
    ns = graph.context(simbench.topo.houses[0]).neighbours
    d = [n.electrical_distance_ohm for n in ns]
    assert d == sorted(d) and len(ns) == len(simbench.topo.houses) - 1


def test_explore_relations(graph, simbench):
    h = simbench.topo.houses[0]
    path = graph.explore(h, "supply_path", 1)["path"]
    assert path and path[-1]["type"] == "trafo"
    assert graph.explore(h, "meters", 1)["meters"]
    assert "equipment" in graph.explore(h, "equipment", 1)
    near = graph.explore(h, "zone", 2)["assets"]
    assert all(a["asset"] != h for a in near)


def test_explore_depth_above_3_is_a_malformed_input(graph, simbench):
    client = TestClient(create_app(graph, ScopeVerifier(b"s")))
    h = simbench.topo.houses[0]
    r = client.get(f"/v1/nodes/{h}/explore", params={"relation": "zone", "depth": 4, "scope_token": token([h])})
    assert r.status_code == 400 and r.json()["error"]["code"] == "MALFORMED_INPUT"


def test_a_node_outside_the_scope_is_refused(graph, simbench):
    client = TestClient(create_app(graph, ScopeVerifier(b"s")))
    a, b = simbench.topo.houses[:2]
    r = client.get(f"/v1/nodes/{b}/context", params={"scope_token": token([a])})
    assert r.status_code == 403


def test_neo4j_down_returns_503_contract_error():
    from neo4j import GraphDatabase
    dead = GraphDatabase.driver("bolt://127.0.0.1:1", auth=("neo4j", "x"), connection_timeout=1)
    client = TestClient(create_app(GraphContextSource(dead, "G-x"), ScopeVerifier(b"s")))
    r = client.get("/v1/nodes/house_07/context", params={"scope_token": token(["house_07"])})
    assert r.status_code == 503 and r.json()["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
