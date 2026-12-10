"""ExplanationArtifact: what the explanation worker (SHAP, LIME, physics rules) stores per verdict (report 7.3)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import energymind_contracts as c

EX = Path(__file__).resolve().parents[1] / "examples"
H = "sha256:" + "c" * 64


def artifact(**over):
    base = dict(artifact_id="X17", incident_id="I17", node_id="H12", model_run_id="M3", method="shap",
                method_version="shap-0.46", target="measurement_problem",
                attributions=[{"feature": "v_mean_dev_7d", "contribution": 0.31}], background="train_median",
                fidelity=0.97, stability=0.88, limits=["not a physical cause"], input_hash=H,
                created_at="2026-07-14T17:15:00Z")
    base.update(over)
    return base


def test_a_complete_artifact_validates():
    a = c.ExplanationArtifact.model_validate(artifact())
    assert a.method == "shap" and a.attributions[0].contribution == 0.31


@pytest.mark.parametrize("method", ["shap", "lime", "physics_rules", "integrated_gradients", "graph_explainer"])
def test_every_method_of_report_table_13_is_accepted(method):
    c.ExplanationArtifact.model_validate(artifact(method=method))


def test_an_unknown_method_is_refused():
    with pytest.raises(ValidationError):
        c.ExplanationArtifact.model_validate(artifact(method="magic"))


def test_fidelity_and_stability_are_probabilities_or_absent():
    c.ExplanationArtifact.model_validate(artifact(fidelity=None, stability=None))
    with pytest.raises(ValidationError):
        c.ExplanationArtifact.model_validate(artifact(fidelity=1.4))


def test_the_input_hash_and_timezone_are_enforced():
    with pytest.raises(ValidationError):
        c.ExplanationArtifact.model_validate(artifact(input_hash="abc"))
    with pytest.raises(ValidationError, match="timezone"):
        c.ExplanationArtifact.model_validate(artifact(created_at="2026-07-14T17:15:00"))


def test_physics_rules_artifacts_may_carry_no_attribution_but_must_state_limits():
    c.ExplanationArtifact.model_validate(artifact(method="physics_rules", attributions=[], background="clean_reference"))
    with pytest.raises(ValidationError, match="limits"):
        c.ExplanationArtifact.model_validate(artifact(limits=[]))


def test_unknown_fields_are_refused():
    with pytest.raises(ValidationError):
        c.ExplanationArtifact.model_validate(artifact(confidence=0.9))     # an explanation never carries a confidence


def test_the_published_example_validates():
    c.ExplanationArtifact.model_validate(json.loads((EX / "60_explanation_artifact.json").read_text(encoding="utf-8")))
