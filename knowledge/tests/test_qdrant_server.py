"""The case index on the Qdrant SERVER (compose.yaml) with the real encoder: same behaviour as embedded mode.
Needs QDRANT_URL (in .env) reachable and the downloaded model; skips with the reason otherwise."""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import httpx
import pytest

from energymind_knowledge.cases_index import COLLECTION, CasesIndex, embedder_from_config
from test_cases_index import NOW, card

pytestmark = pytest.mark.model


def _url() -> str:
    env = {}
    p = Path(__file__).resolve().parents[2] / ".env"
    if p.exists():
        env = dict(l.split("=", 1) for l in p.read_text(encoding="utf-8").splitlines() if "=" in l and not l.startswith("#"))
    url = os.environ.get("QDRANT_URL") or env.get("QDRANT_URL", "").strip()
    if not url:
        pytest.skip("QDRANT_URL not set")
    try:
        httpx.get(url, timeout=2).raise_for_status()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Qdrant not reachable at {url} ({type(exc).__name__})")
    return url


def test_approve_search_revoke_on_the_server():
    idx = CasesIndex(url=_url(), embedder=embedder_from_config(), now=lambda: NOW, timeout_s=10)
    tag = uuid.uuid4().hex[:8]
    sig = {"channel_v": 1.0, f"res_probe_{tag}": 2.0}
    idx.upsert(card(f"C-bias-{tag}", "sensor_bias", sig=sig,
                    text="The voltage sensor of the house read several volts too high while its neighbours were normal."))
    idx.upsert(card(f"C-out-{tag}", "outage", sig=sig,
                    text="The whole street lost supply after the cable was cut during road works."))
    try:
        hits = idx.search("le compteur mesure une tension trop haute, voisins normaux", sig, equipment_class="smart-3ph", k=5)
        mine = [h.case_id for h in hits if h.case_id.endswith(tag)]
        assert mine[0] == f"C-bias-{tag}"
        idx.revoke(f"C-bias-{tag}")
        hits = idx.search("le compteur mesure une tension trop haute", sig, equipment_class="smart-3ph", k=5)
        assert f"C-bias-{tag}" not in [h.case_id for h in hits]
    finally:
        for cid in (f"C-bias-{tag}", f"C-out-{tag}"):
            idx.revoke(cid)
    assert idx.client.collection_exists(COLLECTION)
