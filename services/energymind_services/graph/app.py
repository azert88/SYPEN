"""HTTP API of the grid graph (Neo4j). Same routes and scope rule as the feeder stand-in, so the agent switches by URL
(EM_NODE_CONTEXT_URL / EM_GRID_URL), plus the explorer the agent's `explore_grid` tool calls.

    NEO4J_URI=... NEO4J_USER=... NEO4J_PASSWORD=... EMS_SCOPE_SECRET=... uvicorn energymind_services.graph.app:app --port 8107
"""
from __future__ import annotations

import logging
import os

from fastapi import FastAPI, Query, Request

import energymind_contracts as c
from energymind_knowledge.graph import RELATIONS, GraphContextSource, GraphUnavailable

from ..common import ScopeVerifier, error, scope_from_env


def driver_from_env():
    from neo4j import GraphDatabase
    uri, pwd = os.environ.get("NEO4J_URI"), os.environ.get("NEO4J_PASSWORD")
    if not uri or not pwd:
        raise RuntimeError("the graph service needs NEO4J_URI and NEO4J_PASSWORD")
    return GraphDatabase.driver(uri, auth=(os.environ.get("NEO4J_USER", "neo4j"), pwd))


def create_app(source: GraphContextSource | None = None, scope: ScopeVerifier | None = None) -> FastAPI:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    source = source or GraphContextSource(driver_from_env(), os.environ.get("EMS_GRAPH_SNAPSHOT") or None)
    scope = scope or scope_from_env()
    app = FastAPI(title="EnergyMind grid graph (Neo4j)", version=c.CONTRACT_VERSION)
    app.state.source = source

    @app.exception_handler(GraphUnavailable)
    async def _down(request: Request, exc: GraphUnavailable):
        return error("DEPENDENCY_UNAVAILABLE", str(exc), request)

    @app.exception_handler(KeyError)
    async def _missing(request: Request, exc: KeyError):
        return error("NOT_FOUND", f"unknown {exc}", request)

    @app.exception_handler(ValueError)
    async def _bad(request: Request, exc: ValueError):
        return error("MALFORMED_INPUT", str(exc), request)

    def need(token: str, asset: str, request: Request):
        if not scope.covers(token, asset):
            return error("UNAUTHORIZED_SCOPE", f"scope token does not cover {asset}", request)
        return None

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request):
        try:
            return {"ready": True, "snapshot": source.snapshot()}
        except KeyError:
            return error("DEPENDENCY_UNAVAILABLE", "no topology snapshot loaded (run energymind_services.graph.load)",
                         request)

    @app.get("/v1/nodes/{asset_id}/context")
    def node_context(asset_id: str, request: Request, scope_token: str = Query(...), snapshot: str | None = None):
        return need(scope_token, asset_id, request) or source.context(asset_id).model_dump(mode="json")

    @app.get("/v1/nodes/{asset_id}/explore")
    def explore(asset_id: str, request: Request, relation: str = Query(...), depth: int = Query(1),
                scope_token: str = Query(...)):
        if relation not in RELATIONS or not 1 <= depth <= 3:
            return error("MALFORMED_INPUT", f"relation in {', '.join(RELATIONS)}, depth 1-3", request)
        return need(scope_token, asset_id, request) or source.explore(asset_id, relation, depth)

    return app


def __getattr__(name):
    if name == "app":
        return create_app()
    raise AttributeError(name)
