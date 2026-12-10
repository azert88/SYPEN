"""The real text encoder (multilingual-e5-small, quantized ONNX through fastembed): meaning, across languages.
Marked `model`: it needs the downloaded model (data/models); the rest of the suite never does."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from energymind_knowledge.cases_index import CasesIndex, embedder_from_config
from test_cases_index import NOW, card

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def embedder():
    return embedder_from_config()


def test_vectors_have_the_configured_size_and_are_normalised(embedder):
    v = embedder.embed(["voltage sensor bias"], kind="query")[0]
    assert len(v) == embedder.dim == 384
    assert abs(sum(x * x for x in v) - 1.0) < 1e-3


def test_a_french_question_finds_the_english_case_with_the_same_meaning(embedder):
    idx = CasesIndex(location=":memory:", embedder=embedder, now=lambda: NOW)
    same_sig = {"channel_v": 1.0}
    idx.upsert(card("C-bias", "sensor_bias", sig=same_sig,
                    text="The voltage sensor of the house read several volts too high while its neighbours were normal."))
    idx.upsert(card("C-out", "outage", sig=same_sig,
                    text="The whole street lost supply after the cable was cut during road works."))
    hits = idx.search("le capteur de tension du compteur mesure trop haut, les voisins sont normaux", same_sig,
                      equipment_class="smart-3ph", k=2)
    assert hits[0].case_id == "C-bias"


def test_an_arabic_question_finds_the_outage(embedder):
    idx = CasesIndex(location=":memory:", embedder=embedder, now=lambda: NOW)
    same_sig = {"channel_v": 1.0}
    idx.upsert(card("C-bias", "sensor_bias", sig=same_sig,
                    text="The voltage sensor of the house read several volts too high while its neighbours were normal."))
    idx.upsert(card("C-out", "outage", sig=same_sig,
                    text="The whole street lost supply after the cable was cut during road works."))
    hits = idx.search("انقطاع الكهرباء عن الشارع كله بعد قطع الكابل", same_sig, equipment_class="smart-3ph", k=2)
    assert hits[0].case_id == "C-out"
