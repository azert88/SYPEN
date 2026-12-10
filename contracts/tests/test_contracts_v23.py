"""Contract 2.3.0 (additive): the ML owner's SHAP/LIME attribution travels with the verdict (Phase 1 report Table 12).

Optional: a 2.2.0 verdict without it stays valid. When present it must explain THIS verdict (same node and incident), and
it keeps the ExplanationArtifact rules: a method, a background, and at least one stated limit.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import energymind_contracts as c

EX = Path(__file__).resolve().parents[1] / "examples"


def _verdict() -> dict:
    return json.loads((EX / "02_verdict.json").read_text(encoding="utf-8"))


def _artifact(**kw) -> dict:
    a = json.loads((EX / "60_explanation_artifact.json").read_text(encoding="utf-8"))
    v = _verdict()
    a.update(incident_id=v["incident_id"], node_id=v["node_id"])
    a.update(kw)
    return a


def test_version_is_at_least_2_3():
    assert tuple(map(int, c.CONTRACT_VERSION.split("."))) >= (2, 3, 0)      # 2.4.0 is additive


def test_a_verdict_without_attribution_is_still_valid():
    assert c.VerdictV1.model_validate(_verdict()).attribution is None


def test_a_verdict_carries_its_attribution():
    v = c.VerdictV1.model_validate({**_verdict(), "attribution": _artifact()})
    assert v.attribution.method == "shap" and v.attribution.limits


def test_an_attribution_of_another_node_or_incident_is_refused():
    with pytest.raises(ValidationError, match="attribution"):
        c.VerdictV1.model_validate({**_verdict(), "attribution": _artifact(node_id="H99")})
    with pytest.raises(ValidationError, match="attribution"):
        c.VerdictV1.model_validate({**_verdict(), "attribution": _artifact(incident_id="I99")})


def test_an_attribution_without_a_stated_limit_is_refused():
    with pytest.raises(ValidationError):
        c.VerdictV1.model_validate({**_verdict(), "attribution": _artifact(limits=[])})


def test_the_example_verdict_with_attribution_is_valid():
    c.VerdictV1.model_validate_json((EX / "03_verdict_with_attribution.json").read_text(encoding="utf-8"))
