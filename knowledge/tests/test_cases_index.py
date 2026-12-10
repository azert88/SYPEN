"""The Qdrant case index (plan Task 9), on Qdrant's embedded local mode (same client API as the server)."""
from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta, timezone

import pytest

from energymind_knowledge.cases_index import CasesIndex, CasesUnavailable, signature_vector

NOW = datetime(2026, 11, 21, tzinfo=timezone.utc)


class WordEmbedder:
    """Test double for the text encoder: bag of hashed words, normalised (the real one is multilingual-e5)."""
    dim = 32

    def embed(self, texts, *, kind):
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in t.lower().split():
                v[int(hashlib.sha1(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


def card(case_id, cause, *, equipment="smart-3ph", status="approved", days=30, sig=None, text=None):
    return {"case_id": case_id, "case_version": 1, "status": status, "verified_cause": cause,
            "equipment_class": equipment, "supported_checks": ["neighbour_voltage_consistency"],
            "signature": sig or {"channel_v": 1.0, "res_neighbour_voltage_consistency": 4.2, "label_measurement": 1.0},
            "scope": "feeder:F1", "reviewer_id": "rev-1", "valid_until": (NOW + timedelta(days=days)).isoformat(),
            "source_hash": "sha256:" + "0" * 64,
            "summary": text or f"Reviewed case: verified cause {cause}; voltage sensor reads high, neighbours normal."}


@pytest.fixture
def index():
    return CasesIndex(location=":memory:", embedder=WordEmbedder(), now=lambda: NOW)


def test_only_approved_cards_are_returned(index):
    index.upsert(card("C-1", "sensor_bias"))
    index.upsert(card("C-2", "sensor_bias", status="pending"))
    hits = index.search("voltage sensor reads high", {"channel_v": 1.0}, equipment_class="smart-3ph", k=5)
    assert [h.case_id for h in hits] == ["C-1"]


def test_revoked_card_disappears(index):
    index.upsert(card("C-1", "sensor_bias"))
    index.revoke("C-1")
    assert index.search("voltage sensor", {"channel_v": 1.0}, equipment_class="smart-3ph", k=5) == []


def test_expired_card_is_not_returned(index):
    index.upsert(card("C-1", "sensor_bias", days=-1))
    assert index.search("voltage sensor", {"channel_v": 1.0}, equipment_class="smart-3ph", k=5) == []


def test_incompatible_equipment_is_filtered(index):
    index.upsert(card("C-1", "sensor_bias", equipment="meter-1ph"))
    assert index.search("voltage sensor", {"channel_v": 1.0}, equipment_class="smart-3ph", k=5) == []


def test_text_and_signature_ranks_are_fused(index):
    index.upsert(card("C-1", "sensor_bias", text="voltage sensor reads high while neighbours stay normal"))
    index.upsert(card("C-2", "outage", sig={"label_physical": 1.0, "channel_power": 1.0},
                      text="supply lost on the whole street after a cable fault"))
    hits = index.search("voltage sensor reads high", {"channel_v": 1.0, "label_measurement": 1.0},
                        equipment_class="smart-3ph", k=2)
    assert hits[0].case_id == "C-1"
    assert all(0 < h.similarity <= 1 for h in hits)
    assert hits[0].review_status == "approved" and hits[0].summary


def test_the_staged_gate_closes_when_the_card_features_are_not_covered(index):
    index.upsert(card("C-1", "sensor_bias", sig={"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0}))
    hit = index.search("voltage sensor", {"a": 1.0}, equipment_class="smart-3ph", k=1)[0]
    assert hit.staged_gate_passed is False


def test_signature_vector_is_stable_and_normalised():
    a, b = signature_vector({"x": 1.0, "y": 2.0}), signature_vector({"y": 2.0, "x": 1.0})
    assert a == b and abs(sum(v * v for v in a) - 1.0) < 1e-9


def test_qdrant_down_search_is_unavailable_not_empty():
    idx = CasesIndex(url="http://127.0.0.1:1", embedder=WordEmbedder(), now=lambda: NOW, timeout_s=1)
    with pytest.raises(CasesUnavailable):
        idx.search("voltage sensor", {"channel_v": 1.0}, equipment_class="smart-3ph", k=3)


def test_revoking_twice_or_an_unknown_case_is_harmless(index):
    index.upsert(card("C-1", "sensor_bias"))
    index.revoke("C-1")
    index.revoke("C-1")
    index.revoke("C-never")
