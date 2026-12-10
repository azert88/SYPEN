"""The ML owner's real verdicts (energymind_detector, received 2026-11-12) leave `channels`, `hypotheses`,
`physics_checks`, `evidence_ids` and `topology_snapshot_id` empty and `novel_regime` null, on purpose (their README).
The agent must investigate them as they are: the contract is the best case, never a precondition."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import energymind_contracts as c
from env import Env

SAMPLES = Path(__file__).resolve().parents[2] / "detector" / "legacy_lgbm" / "examples" / "sample_verdicts.json"


def _as_delivered(label="measurement_problem", probs=(0.0, 1.0, 0.0), top=True) -> dict:
    """Exactly the shape `to_verdict.py` writes."""
    return {"incident_id": "I17", "node_id": "house_07", "start": "2018-12-03T08:45:00+00:00",
            "end": "2018-12-03T09:00:00+00:00", "probs": list(probs), "label": label, "confidence": max(probs),
            "channels": [], "top_features": [{"feature": "P_residual_rel", "contribution": 2.1}] if top else [],
            "physics_checks": [], "hypotheses": [], "missing": [], "window_id": "W-house_07-20181203T0845",
            "content_hash": "sha256:" + "ab" * 32, "model_run_id": "run-1", "model_version": "lgbm-3class-v1",
            "topology_snapshot_id": "", "evidence_ids": [], "contradiction_ids": [], "novel_regime": None}


def _investigate(tmp_path, raw: dict):
    tmp_path.mkdir(parents=True, exist_ok=True)
    env = Env(tmp_path, verdicts=[c.VerdictV1.model_validate({**raw, "incident_id": "I17"})])
    return env, env.engine().investigate(env.request)


@pytest.mark.parametrize("label,probs", [("measurement_problem", (0.0, 1.0, 0.0)), ("physical_event", (0.0, 0.0, 1.0)),
                                         ("unresolved", (0.3, 0.4, 0.3))])
def test_a_verdict_without_channels_is_investigated_on_every_channel_family(tmp_path, label, probs):
    env, res = _investigate(tmp_path, _as_delivered(label, probs))
    p = res.proposal
    assert p is not None and p.hypotheses
    kinds = {h.kind for h in p.hypotheses}
    assert {"grid_voltage_event", "sensor_bias", "demand_change"} <= kinds      # voltage AND power causes, both families
    assert any("no channel" in g for g in p.missing), p.missing                 # the assumption is stated, not hidden


def test_the_model_attribution_never_narrows_the_causes(tmp_path):
    """An attribution is model behaviour, not evidence (report 7.3): same causes with and without `top_features`."""
    _, a = _investigate(tmp_path / "a", _as_delivered(top=True))
    _, b = _investigate(tmp_path / "b", _as_delivered(top=False))
    assert sorted(h.kind for h in a.proposal.hypotheses) == sorted(h.kind for h in b.proposal.hypotheses)


def test_unknown_novelty_never_gets_an_automatic_action(tmp_path):
    env, res = _investigate(tmp_path, _as_delivered())
    assert not [e for e in env.audit.read() if e.get("type") == "execution_result"]


@pytest.mark.skipif(not SAMPLES.exists(), reason="the ML owner's hand-over folder is not beside this repository")
def test_every_delivered_sample_verdict_ends_in_a_valid_proposal(tmp_path):
    for i, raw in enumerate(json.loads(SAMPLES.read_text(encoding="utf-8"))):
        _, res = _investigate(tmp_path / str(i), raw)
        assert res.proposal is not None and res.proposal.hypotheses, raw["incident_id"]
