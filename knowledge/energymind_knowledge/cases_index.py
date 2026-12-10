"""Approved case cards in Qdrant (sypen design 5.6): what another house may retrieve as a HINT, never as proof.

Each card is one point with two named vectors: `text` (the card's reviewed summary, multilingual-e5 in production)
and `sig` (the incident's standardised numerical signature, hashed to a fixed size). A search filters first (approved,
same equipment class, not expired), then lets Qdrant fuse the two rankings (reciprocal rank fusion). A revocation
blocks retrieval before the point is deleted. Qdrant runs embedded (`location=":memory:"` or a folder) or as a server
(`url=`, compose.yaml): same client, same behaviour.
"""
from __future__ import annotations

import hashlib
import math
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Callable, Protocol

import energymind_contracts as c
from qdrant_client import QdrantClient, models

COLLECTION = "case_cards"
SIG_DIM = 64                       # hashed signature size: features are few (tens), collisions are rare and harmless


class CasesUnavailable(RuntimeError):
    """The index cannot be reached or read: the caller says 'unavailable', never 'no similar case'."""


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str], *, kind: str) -> list[list[float]]: ...


class FastEmbedEmbedder:
    """A sentence encoder through fastembed (local ONNX). A model outside fastembed's list is registered from its
    Hugging Face source; e5 models want "query: " / "passage: " prefixes."""

    def __init__(self, model_name: str, dim: int, *, hf_source: str | None = None, model_file: str | None = None,
                 pooling: str = "mean", normalize: bool = True, cache_dir: str | None = None):
        self.model_name, self.dim, self._model = model_name, dim, None
        self._custom = (hf_source, model_file, pooling, normalize)
        self.cache_dir = cache_dir

    def _load(self):
        from fastembed import TextEmbedding
        hf, file, pooling, normalize = self._custom
        known = {m["model"] for m in TextEmbedding.list_supported_models()}
        if hf and self.model_name not in known:
            from fastembed.common.model_description import ModelSource, PoolingType
            try:
                TextEmbedding.add_custom_model(model=self.model_name, pooling=PoolingType[pooling.upper()],
                                               normalization=normalize, sources=ModelSource(hf=hf), dim=self.dim,
                                               model_file=file)
            except ValueError:
                pass                                    # already registered in this process
        return TextEmbedding(self.model_name, cache_dir=self.cache_dir)

    def embed(self, texts: list[str], *, kind: str) -> list[list[float]]:
        if self._model is None:
            self._model = self._load()
        prefix = "query: " if kind == "query" else "passage: "
        return [list(map(float, v)) for v in self._model.embed([prefix + t for t in texts])]


def embedder_from_config(path: str | Path | None = None) -> FastEmbedEmbedder:
    import os
    import yaml
    cfg = yaml.safe_load(Path(path or Path(__file__).with_name("embedder.yaml")).read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[2]
    cache = Path(os.environ.get("EM_MODELS_DIR") or cfg["cache_dir"])
    cache = cache if cache.is_absolute() else root / cache
    return FastEmbedEmbedder(cfg["model"], int(cfg["dim"]), hf_source=cfg.get("hf_source"),
                             model_file=cfg.get("model_file"), pooling=cfg.get("pooling", "mean"),
                             normalize=bool(cfg.get("normalize", True)), cache_dir=str(cache))


def signature_vector(sig: dict[str, float]) -> list[float]:
    """Signed feature hashing of the signature, L2-normalised (order of keys does not matter)."""
    v = [0.0] * SIG_DIM
    for k, x in sig.items():
        h = int(hashlib.sha256(k.encode()).hexdigest(), 16)
        v[h % SIG_DIM] += (1.0 if (h >> 8) & 1 else -1.0) * float(x)
    n = math.sqrt(sum(x * x for x in v))
    if n == 0:
        v[0], n = 1e-6, 1e-6
    return [x / n for x in v]


def _point_id(case_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"energymind-case:{case_id}"))


class CasesIndex:
    def __init__(self, *, embedder: Embedder, url: str | None = None, location: str | None = None,
                 path: str | None = None, now: Callable[[], datetime] | None = None, timeout_s: float | None = None):
        if sum(x is not None for x in (url, location, path)) != 1:
            raise ValueError("give exactly one of url, location, path")
        self.embedder = embedder
        self._now = now or (lambda: datetime.now(timezone.utc))
        kw = {"timeout": int(timeout_s)} if timeout_s else {}
        self.client = QdrantClient(url=url, **kw) if url else QdrantClient(location=location) if location else \
            QdrantClient(path=path)
        self._ready = False

    def _ensure(self) -> None:
        if self._ready:
            return
        try:
            if not self.client.collection_exists(COLLECTION):
                self.client.create_collection(COLLECTION, vectors_config={
                    "text": models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE),
                    "sig": models.VectorParams(size=SIG_DIM, distance=models.Distance.COSINE)})
        except Exception as exc:  # noqa: BLE001 - any client/transport failure means the index is unavailable
            raise CasesUnavailable(f"case index unreachable: {type(exc).__name__}: {str(exc)[:200]}") from exc
        self._ready = True

    def upsert(self, case: dict) -> None:
        """`case` is the case library's approved card (case_id, verified_cause, equipment_class, signature, ...)."""
        self._ensure()
        text = case.get("summary") or f"verified cause {case['verified_cause']}"
        valid = datetime.fromisoformat(str(case["valid_until"]))
        payload = {**{k: case[k] for k in ("case_id", "case_version", "status", "verified_cause", "equipment_class",
                                           "supported_checks", "signature", "scope", "source_hash")},
                   "summary": text[:1000], "valid_until": valid.isoformat(), "valid_until_ts": valid.timestamp()}
        try:
            self.client.upsert(COLLECTION, points=[models.PointStruct(
                id=_point_id(case["case_id"]), payload=payload,
                vector={"text": self.embedder.embed([text], kind="passage")[0],
                        "sig": signature_vector(case["signature"])})])
        except Exception as exc:  # noqa: BLE001
            raise CasesUnavailable(f"case index write failed: {type(exc).__name__}") from exc

    def revoke(self, case_id: str) -> None:
        """Block retrieval first (status), then remove the point; the library keeps the audit reference."""
        self._ensure()
        pid = _point_id(case_id)
        try:
            if not self.client.retrieve(COLLECTION, ids=[pid], with_payload=False):
                return                                   # already revoked or never indexed: revoking is idempotent
            self.client.set_payload(COLLECTION, payload={"status": "revoked"}, points=[pid])
            self.client.delete(COLLECTION, points_selector=models.PointIdsList(points=[pid]))
        except Exception as exc:  # noqa: BLE001
            raise CasesUnavailable(f"case index revoke failed: {type(exc).__name__}") from exc

    def search(self, text: str, signature: dict[str, float], *, equipment_class: str | None, k: int) -> list[c.CaseHit]:
        self._ensure()
        must = [models.FieldCondition(key="status", match=models.MatchValue(value="approved")),
                models.FieldCondition(key="valid_until_ts", range=models.Range(gt=self._now().timestamp()))]
        if equipment_class:
            must.append(models.FieldCondition(key="equipment_class", match=models.MatchValue(value=equipment_class)))
        flt = models.Filter(must=must)
        depth = max(k * 4, 10)
        try:
            res = self.client.query_points(
                COLLECTION,
                prefetch=[models.Prefetch(query=self.embedder.embed([text or "incident"], kind="query")[0],
                                          using="text", filter=flt, limit=depth),
                          models.Prefetch(query=signature_vector(signature), using="sig", filter=flt, limit=depth)],
                query=models.FusionQuery(fusion=models.Fusion.RRF), limit=k, with_payload=True)
        except Exception as exc:  # noqa: BLE001
            raise CasesUnavailable(f"case index query failed: {type(exc).__name__}: {str(exc)[:200]}") from exc
        points = res.points
        top = max((p.score for p in points), default=1.0) or 1.0
        hits = []
        for p in points:
            pl = p.payload
            shared = set(pl["signature"]) & set(signature)
            gate = len(shared) >= 0.5 * max(len(pl["signature"]), 1)   # the house's own features cover the card
            hits.append(c.CaseHit(
                case_id=pl["case_id"], case_version=pl["case_version"], similarity=round(p.score / top, 4),
                verified_cause=pl["verified_cause"], equipment_class=pl["equipment_class"],
                supported_checks=pl["supported_checks"], review_status="approved", valid_until=pl["valid_until"],
                source_hash=pl["source_hash"], staged_gate_passed=gate, summary=pl["summary"][:1000]))
        return hits
