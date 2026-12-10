"""Conformance suite for the ML owner's VERDICTS (contract 2.3.0). Run it on verdicts YOUR model produced, exactly as
you would POST them to the agent (`{"verdict": ...}` bodies or bare verdicts, one JSON file each):

    set EMC_VERDICT_DIR=C:\\path\\to\\verdicts
    python -m pytest conformance/test_verdict_producer.py -q

It fails on what the contract forbids, and on the two fields the agent relies on in practice: `model_run_id` (a late
SHAP/LIME artifact is matched on it) and `channels` on a non-normal verdict (what the agent investigates).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

import energymind_contracts as c

DIR = os.environ.get("EMC_VERDICT_DIR")
pytestmark = pytest.mark.skipif(not DIR, reason="EMC_VERDICT_DIR (a folder of verdict JSON files)")
FILES = sorted(Path(DIR).glob("*.json")) if DIR else []


def _verdict(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw["verdict"] if isinstance(raw, dict) and "verdict" in raw else raw


def test_there_are_verdicts_to_check():
    assert FILES, f"no *.json in {DIR}"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_every_verdict_meets_the_contract(path):
    try:
        c.VerdictV1.model_validate(_verdict(path))
    except ValidationError as exc:
        pytest.fail(f"{path.name} breaks the contract:\n{exc}")


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_every_verdict_names_its_model_run(path):
    v = _verdict(path)
    assert str(v.get("model_run_id") or "").strip(), \
        f"{path.name}: model_run_id is empty: a SHAP/LIME artifact posted later could not be matched to this verdict"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_a_non_normal_verdict_says_which_channels_are_suspect(path):
    v = _verdict(path)
    if v.get("label") != "normal":
        assert v.get("channels"), f"{path.name}: label {v.get('label')!r} without channels: nothing to investigate"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_an_attribution_explains_its_own_verdict_and_states_its_limits(path):
    v = _verdict(path)
    a = v.get("attribution")
    if a is None:
        pytest.skip("no attribution in this verdict (optional)")
    assert a.get("node_id") == v.get("node_id") and a.get("incident_id") == v.get("incident_id"), \
        f"{path.name}: the attribution belongs to another node or incident"
    assert a.get("limits"), f"{path.name}: an attribution must state what it does not show"
    assert a.get("model_run_id") == v.get("model_run_id"), \
        f"{path.name}: the attribution's model_run_id differs from the verdict's"
