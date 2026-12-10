"""Conformance suite for the GRAPH / RETRIEVAL owner (teammate D): run it against YOUR service before integration.

    set EMC_GRID_URL=http://host:port        (serves GET /v1/grid/assets/{id})
    set EMC_RETRIEVAL_URL=http://host:port   (serves POST /v1/retrieval/evidence)
    set EMC_SCOPE_TOKEN=<a valid scope token for EMC_ASSET>    set EMC_ASSET=<an asset id you know>
    python -m pytest conformance -q

Black-box: only the contract messages are used. The agent's services pass this suite (services/).
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

import httpx
import pytest

import energymind_contracts as c

GRID, RETR = os.environ.get("EMC_GRID_URL"), os.environ.get("EMC_RETRIEVAL_URL")
TOKEN, ASSET = os.environ.get("EMC_SCOPE_TOKEN", ""), os.environ.get("EMC_ASSET", "")


@pytest.fixture(scope="module")
def http():
    return httpx.Client(timeout=30)


# ---------------------------------------------------------------- grid context
need_grid = pytest.mark.skipif(not (GRID and TOKEN and ASSET), reason="EMC_GRID_URL / EMC_SCOPE_TOKEN / EMC_ASSET")


@need_grid
def test_grid_context_is_a_valid_contract_message(http):
    g = c.GridContext.model_validate(http.get(f"{GRID}/v1/grid/assets/{ASSET}", params={"scope_token": TOKEN}).json())
    assert g.asset_id == ASSET and g.meter_ids and g.feeder_id and g.section_id
    assert all(n.asset_id != ASSET for n in g.neighbours)


@need_grid
def test_grid_context_refuses_a_bad_scope(http):
    r = http.get(f"{GRID}/v1/grid/assets/{ASSET}", params={"scope_token": "scope.forged.0"})
    assert r.status_code == 403 and c.ErrorBody.model_validate(r.json()).error.code == "UNAUTHORIZED_SCOPE"


@need_grid
def test_snapshot_is_stable_between_calls(http):
    a = http.get(f"{GRID}/v1/grid/assets/{ASSET}", params={"scope_token": TOKEN}).json()
    b = http.get(f"{GRID}/v1/grid/assets/{ASSET}", params={"scope_token": TOKEN}).json()
    assert a["topology_snapshot_id"] == b["topology_snapshot_id"] and a["snapshot_hash"] == b["snapshot_hash"]


@need_grid
def test_unknown_asset_is_404(http):
    r = http.get(f"{GRID}/v1/grid/assets/__no_such_asset__", params={"scope_token": TOKEN})
    assert r.status_code in (403, 404)       # outside the scope OR unknown: never a made-up context


# ---------------------------------------------------------------- retrieval
need_retr = pytest.mark.skipif(not (RETR and TOKEN), reason="EMC_RETRIEVAL_URL / EMC_SCOPE_TOKEN")


def _query(**kw):
    q = {"incident_id": "CONF-1", "incident_version": 2, "signature": {"label_measurement": 1.0,
         "res_neighbour_voltage_consistency": 0.5}, "equipment_class": "smart-3ph", "top_k": 3, "scope_token": TOKEN}
    return {**q, **kw}


@need_retr
def test_certificate_is_valid_and_tied_to_the_incident_version(http):
    cert = c.EvidenceCertificate.model_validate(http.post(f"{RETR}/v1/retrieval/evidence", json=_query()).json())
    assert cert.incident_id == "CONF-1" and cert.incident_version == 2
    assert cert.expires_at > datetime.now(timezone.utc)
    assert len(cert.hits) <= 3


@need_retr
def test_only_approved_unexpired_cards_of_the_same_equipment(http):
    cert = c.EvidenceCertificate.model_validate(http.post(f"{RETR}/v1/retrieval/evidence", json=_query()).json())
    now = datetime.now(timezone.utc)
    for h in cert.hits:
        assert h.review_status == "approved" and h.valid_until > now and h.equipment_class == "smart-3ph"


@need_retr
def test_hits_are_ranked_and_the_score_is_only_a_rank(http):
    cert = c.EvidenceCertificate.model_validate(http.post(f"{RETR}/v1/retrieval/evidence", json=_query()).json())
    sims = [h.similarity for h in cert.hits]
    assert sims == sorted(sims, reverse=True)


@need_retr
def test_retrieval_refuses_a_bad_scope(http):
    r = http.post(f"{RETR}/v1/retrieval/evidence", json=_query(scope_token="scope.forged.0"))
    assert r.status_code == 403


@need_retr
def test_a_summary_is_bounded_text(http):
    cert = c.EvidenceCertificate.model_validate(http.post(f"{RETR}/v1/retrieval/evidence", json=_query()).json())
    assert all(len(h.summary) <= 1000 for h in cert.hits)     # untrusted data, bounded by the contract
