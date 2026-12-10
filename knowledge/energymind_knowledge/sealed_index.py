"""Qdrant index of SEALED cards: what a house searches before it opens anything.

A point holds the card's (already k-anonymous, rounded) signature as a hashed vector and a payload of exactly
`card_id`, `status`, `equipment_class` and `valid_until_ts`. No cause, no summary text, no signature values: the
card's content exists only inside its sealed envelope, and a search returns ids the reader must still open. Revoking
or quarantining a card blocks retrieval here before anything else changes.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Callable

from qdrant_client import QdrantClient, models

from .cases_index import SIG_DIM, CasesUnavailable, signature_vector

COLLECTION = "noosphere_cards"
PAYLOAD_KEYS = ("card_id", "status", "equipment_class", "valid_until_ts")


def _pid(card_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"energymind-sealed-card:{card_id}"))


class SealedIndex:
    def __init__(self, *, url: str | None = None, location: str | None = None, path: str | None = None,
                 client: QdrantClient | None = None, now: Callable[[], datetime] | None = None,
                 timeout_s: float | None = None):
        if client is None:
            if sum(x is not None for x in (url, location, path)) != 1:
                raise ValueError("give exactly one of url, location, path (or a client)")
            kw = {"timeout": int(timeout_s)} if timeout_s else {}
            client = QdrantClient(url=url, **kw) if url else QdrantClient(location=location) if location else \
                QdrantClient(path=path)
        self.client = client
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._ready = False

    def _ensure(self) -> None:
        if self._ready:
            return
        try:
            if not self.client.collection_exists(COLLECTION):
                self.client.create_collection(COLLECTION, vectors_config={
                    "sig": models.VectorParams(size=SIG_DIM, distance=models.Distance.COSINE)})
        except Exception as exc:  # noqa: BLE001
            raise CasesUnavailable(f"card index unreachable: {type(exc).__name__}: {str(exc)[:200]}") from exc
        self._ready = True

    def upsert(self, card_id: str, signature: dict[str, float], *, equipment_class: str, valid_until: datetime) -> None:
        self._ensure()
        payload = {"card_id": card_id, "status": "sealed", "equipment_class": equipment_class,
                   "valid_until_ts": valid_until.timestamp()}
        try:
            self.client.upsert(COLLECTION, points=[models.PointStruct(
                id=_pid(card_id), payload=payload, vector={"sig": signature_vector(signature)})])
        except Exception as exc:  # noqa: BLE001
            raise CasesUnavailable(f"card index write failed: {type(exc).__name__}") from exc

    def block(self, card_id: str, status: str = "revoked") -> None:
        """Retrieval stops at once (status), the point is removed after. Idempotent."""
        self._ensure()
        pid = _pid(card_id)
        try:
            if not self.client.retrieve(COLLECTION, ids=[pid], with_payload=False):
                return
            self.client.set_payload(COLLECTION, payload={"status": status}, points=[pid])
            if status == "revoked":
                self.client.delete(COLLECTION, points_selector=models.PointIdsList(points=[pid]))
        except Exception as exc:  # noqa: BLE001
            raise CasesUnavailable(f"card index update failed: {type(exc).__name__}") from exc

    def search(self, signature: dict[str, float], *, equipment_class: str | None, k: int) -> list[tuple[str, float]]:
        """(card_id, cosine similarity) of the nearest sealed, unexpired cards of the same equipment class."""
        self._ensure()
        must = [models.FieldCondition(key="status", match=models.MatchValue(value="sealed")),
                models.FieldCondition(key="valid_until_ts", range=models.Range(gt=self._now().timestamp()))]
        if equipment_class:
            must.append(models.FieldCondition(key="equipment_class", match=models.MatchValue(value=equipment_class)))
        try:
            res = self.client.query_points(COLLECTION, query=signature_vector(signature), using="sig",
                                           query_filter=models.Filter(must=must), limit=k, with_payload=True)
        except Exception as exc:  # noqa: BLE001
            raise CasesUnavailable(f"card index query failed: {type(exc).__name__}: {str(exc)[:200]}") from exc
        return [(p.payload["card_id"], float(p.score)) for p in res.points]

    def payloads(self) -> list[dict]:
        """Every payload held (for the test that proves none carries a cause)."""
        self._ensure()
        pts, _ = self.client.scroll(COLLECTION, limit=1000, with_payload=True)
        return [p.payload for p in pts]


__all__ = ["COLLECTION", "PAYLOAD_KEYS", "SealedIndex"]
