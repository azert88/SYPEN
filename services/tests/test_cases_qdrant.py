"""The case library behind its routes with the Qdrant index (plan Task 9): approve, retrieve, revoke, index down."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import energymind_contracts as c
from energymind_knowledge.cases_index import CasesIndex, CasesUnavailable
from energymind_services.cases.app import CaseLibrary, create_app as cases_app
from energymind_services.common import ScopeVerifier

from test_approvals_cases import approve, cand, query


class WordEmbedder:
    """Test double for the text encoder (the real one is multilingual-e5 through fastembed)."""
    dim = 16

    def embed(self, texts, *, kind):
        return [[float((hash(w) % 7) + 1) for w in (t.split() + ["x"] * 16)[:16]] for t in texts]


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("EMS_CURATION_KEY", "cur-k")
    lib = CaseLibrary(tmp_path, index=CasesIndex(location=":memory:", embedder=WordEmbedder()))
    return TestClient(cases_app(lib, ScopeVerifier(b"s"), reviewers={"rev-k": "rev-1"})), lib


def test_an_approved_card_is_retrieved_from_qdrant_and_a_revoked_one_is_not(library):
    client, lib = library
    client.post("/v1/cases/candidates", json=cand(), headers={"X-API-Key": "cur-k"})
    assert query(client).hits == []                       # pending: not in the index
    ref = c.CaseReference.model_validate(approve(client))
    hits = query(client).hits
    assert [h.case_id for h in hits] == [ref.case_id] and "sensor_bias" in hits[0].summary
    client.post(f"/v1/cases/{ref.case_id}/revoke", json={"reason": "wrong label"}, headers={"X-API-Key": "rev-k"})
    assert query(client).hits == []


def test_other_equipment_is_never_close_enough(library):
    client, _ = library
    client.post("/v1/cases/candidates", json=cand(eq="meter-1ph"), headers={"X-API-Key": "cur-k"})
    approve(client)
    assert query(client, eq="smart-3ph").hits == []


def test_index_down_is_a_503_not_an_empty_answer(tmp_path, monkeypatch):
    monkeypatch.setenv("EMS_CURATION_KEY", "cur-k")

    class Down:
        def search(self, *a, **kw):
            raise CasesUnavailable("case index unreachable")

    lib = CaseLibrary(tmp_path, index=Down())
    client = TestClient(cases_app(lib, ScopeVerifier(b"s"), reviewers={"rev-k": "rev-1"}))
    import base64, hashlib, hmac, json, time
    body = {"i": "I", "v": 1, "n": ["house_07"], "f": None, "x": time.time() + 60}
    p = base64.urlsafe_b64encode(json.dumps(body, sort_keys=True).encode()).decode().rstrip("=")
    tok = f"scope.{p}.{hmac.new(b's', p.encode(), hashlib.sha256).hexdigest()}"
    r = client.post("/v1/retrieval/evidence", json={"incident_id": "I", "incident_version": 1, "signature": {"a": 1.0},
                                                    "top_k": 3, "scope_token": tok})
    assert r.status_code == 503 and r.json()["error"]["code"] == "DEPENDENCY_UNAVAILABLE"


def test_a_candidate_is_published_once_even_when_two_reviews_overlap(tmp_path):
    # a double click: the second review arrives while the first is still indexing the card. One card, one refusal.
    from energymind_services.cases.app import ReviewIn

    class Slow:
        lib = None
        cards = []

        def upsert(self, case):
            self.cards.append(case["case_id"])
            if len(self.cards) == 1:              # the second click lands now, mid-indexing
                with pytest.raises(ValueError, match="already"):
                    self.lib.review("K1", "rev-1", ReviewIn(decision="approve", scope="feeder:FDR-1"))

    idx = Slow()
    lib = CaseLibrary(tmp_path, index=idx)
    idx.lib = lib
    lib.submit(c.CaseCandidate.model_validate(cand()))
    lib.review("K1", "rev-1", ReviewIn(decision="approve", scope="feeder:FDR-1"))
    assert len(idx.cards) == 1 and len(lib.kv.all("cases")) == 1


def test_a_review_that_failed_to_index_can_be_retried(tmp_path):
    from energymind_services.cases.app import ReviewIn

    class Flaky:
        down = True

        def upsert(self, case):
            if self.down:
                raise CasesUnavailable("case index unreachable")

    idx = Flaky()
    lib = CaseLibrary(tmp_path, index=idx)
    lib.submit(c.CaseCandidate.model_validate(cand()))
    with pytest.raises(CasesUnavailable):
        lib.review("K1", "rev-1", ReviewIn(decision="approve", scope="feeder:FDR-1"))
    idx.down = False
    assert lib.review("K1", "rev-1", ReviewIn(decision="approve", scope="feeder:FDR-1")) is not None
