"""Work item 2 (plan 2026-11-10): the ML owner's SHAP/LIME attribution is shown, never trusted as a cause.

Phase 1 report Table 12 asks for the model's attributions next to the physics. They describe the MODEL's behaviour: the
agent shows the strongest few (labelled so), lets the claim checker verify their numbers, and never lets them move a
hypothesis or an action. Sources, best first: `VerdictV1.attribution` (contract 2.3.0), an artifact posted later to
`POST /v1/attributions`, the verdict's `top_features` (method not stated).
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

import energymind_contracts as c
from energymind_agent.case.attribution import pick_attribution
from energymind_agent.llm.packet import build_packet
from env import Env
from helpers import NOW, verdict

EX = Path(c.__file__).resolve().parents[1] / "examples"


def _artifact(**kw) -> c.ExplanationArtifact:
    a = json.loads((EX / "60_explanation_artifact.json").read_text(encoding="utf-8"))
    a.update(incident_id="I17", node_id="H12", attributions=[
        {"feature": "v_mean_dev_7d", "contribution": 0.31}, {"feature": "hour_of_day", "contribution": -0.02},
        {"feature": "v_neighbour_gap", "contribution": 0.22}, {"feature": "p_mean_dev_7d", "contribution": -0.12},
        {"feature": "temperature", "contribution": 0.01}])
    a.update(kw)
    return c.ExplanationArtifact.model_validate(a)


def _verdict(attribution=None, top=()):
    v = verdict(label="measurement_problem", conf=0.93, hypotheses=("sensor_bias:v",))
    return v.model_copy(update={"attribution": attribution, "top_features": [c.TopFeature(feature=f, contribution=x)
                                                                             for f, x in top]})


def test_the_strongest_attributions_are_kept_by_magnitude_and_count_from_config():
    a = pick_attribution(_verdict(_artifact()), late=None, top=3)
    assert [f for f, _ in a["items"]] == ["v_mean_dev_7d", "v_neighbour_gap", "p_mean_dev_7d"]
    assert a["method"] == "shap" and a["source"] == "verdict" and a["limits"]


def test_a_late_artifact_is_used_when_the_verdict_has_none_and_top_features_are_the_last_resort():
    late = _artifact(method="lime", method_version="lime-0.2")
    assert pick_attribution(_verdict(), late=late, top=3)["source"] == "posted"
    a = pick_attribution(_verdict(top=[("f1", 0.4), ("f2", -0.5)]), late=None, top=3)
    assert a["source"] == "top_features" and a["method"] is None and [f for f, _ in a["items"]] == ["f2", "f1"]
    assert pick_attribution(_verdict(), late=None, top=3) is None


def test_a_late_artifact_for_another_incident_is_ignored():
    assert pick_attribution(_verdict(), late=_artifact(incident_id="I99"), top=3) is None


def _run(tmp_path, v, language="fr"):
    env = Env(tmp_path, label="measurement_problem", conf=0.93, hypotheses=("sensor_bias:v",), verdicts=[v])
    res = env.engine(language=language).investigate(env.request)
    return env, res


@pytest.mark.parametrize("language", ["fr", "en", "ar"])
def test_the_explanation_shows_them_as_model_behaviour_and_passes_the_claim_check(tmp_path, language):
    _, res = _run(tmp_path, _verdict(_artifact()), language)
    text = res.proposal.explanation.text
    assert "v_mean_dev_7d" in text and "0.31" in text and "shap" in text.lower()
    assert res.proposal.explanation.claim_check == "passed"


def test_attributions_never_move_a_hypothesis_or_an_action(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    _, with_a = _run(tmp_path / "a", _verdict(_artifact()))
    _, without = _run(tmp_path / "b", _verdict())
    key = lambda r: ([(h.kind, h.channel, h.status) for h in r.proposal.hypotheses],          # noqa: E731
                     [a.action for a in r.proposal.proposed_actions], r.proposal.status, r.proposal.escalation_reason)
    assert key(with_a) == key(without)


def test_the_llm_packet_carries_them_labelled_and_their_numbers_are_allowed(tmp_path):
    env, _ = _run(tmp_path, _verdict(_artifact()))
    eng = env.engine()
    inq = eng._inquiry(eng.snapshot(env.thread))
    pkt = json.loads(build_packet(inq).text)
    mb = pkt["model_behaviour"]
    assert mb["not_a_physical_cause"] is True and mb["method"] == "shap"
    assert 0.31 in pkt["allowed_numbers"]


def test_a_posted_artifact_reaches_the_incident_by_node_and_model_run(tmp_path):
    """The coordinator renames incidents (INC-...), so a late artifact is matched on what both sides share: the node
    and the model run of the verdict it explains."""
    from energymind_agent.coordination.coordinator import LocalIncidentCoordinator
    env = Env(tmp_path)
    coord = LocalIncidentCoordinator(env.store, env.clock, env.scope, env.policy)
    req = coord.ingest(_verdict().model_copy(update={"model_run_id": "M3"}), feeder_id="F1")
    assert coord.attach_attribution(_artifact()) == req.incident.incident_id
    assert coord.attach_attribution(_artifact(model_run_id="M404")) is None     # explains no verdict we hold: refused
    stored = env.store.incident_get(req.incident.incident_id)["attributions"]["H12"]
    assert stored["artifact_id"] == "X17" and stored["incident_id"] == req.incident.incident_id


def test_an_embedded_attribution_survives_the_incident_renaming(tmp_path):
    from energymind_agent.coordination.coordinator import LocalIncidentCoordinator
    env = Env(tmp_path)
    coord = LocalIncidentCoordinator(env.store, env.clock, env.scope, env.policy)
    req = coord.ingest(_verdict(_artifact()), feeder_id="F1")
    v = c.InvestigationRequest.model_validate(req.model_dump(mode="json")).incident.verdicts[0]   # reload = validate
    assert v.attribution.incident_id == v.incident_id == req.incident.incident_id


def _two_incidents_same_run(tmp_path):
    """The ML owner's detector writes the same `model_run_id` ("run-1") on every verdict (hand-over 2026-11-12)."""
    from datetime import timedelta
    from energymind_agent.coordination.coordinator import LocalIncidentCoordinator
    env = Env(tmp_path)
    coord = LocalIncidentCoordinator(env.store, env.clock, env.scope, env.policy)
    h1, h2 = "sha256:" + "11" * 32, "sha256:" + "22" * 32
    v1 = _verdict().model_copy(update={"model_run_id": "run-1", "content_hash": h1})
    v2 = v1.model_copy(update={"start": v1.start - timedelta(hours=6), "end": v1.end - timedelta(hours=6),
                               "content_hash": h2, "window_id": "W45"})
    first = coord.ingest(v1, feeder_id="F1").incident.incident_id
    second = coord.ingest(v2, feeder_id="F1").incident.incident_id
    assert first != second
    return env, coord, (first, h1), (second, h2)


def test_a_posted_artifact_follows_the_input_hash_when_the_model_run_is_shared(tmp_path):
    _, coord, (first, h1), (second, h2) = _two_incidents_same_run(tmp_path)
    assert coord.attach_attribution(_artifact(model_run_id="run-1", input_hash=h2)) == second
    assert coord.attach_attribution(_artifact(model_run_id="run-1", input_hash=h1)) == first
    assert coord.attach_attribution(_artifact(model_run_id="run-1", input_hash="sha256:" + "33" * 32)) is None


def test_the_more_faithful_artifact_is_the_one_kept(tmp_path):
    """SHAP and LIME both arrive for one verdict: the producer states each one's fidelity; the higher one is shown."""
    env, coord, (first, h1), _ = _two_incidents_same_run(tmp_path)
    coord.attach_attribution(_artifact(model_run_id="run-1", input_hash=h1, method="shap", fidelity=1.0,
                                       artifact_id="X-shap"))
    coord.attach_attribution(_artifact(model_run_id="run-1", input_hash=h1, method="lime", fidelity=0.3,
                                       artifact_id="X-lime", method_version="lime-0.2"))
    assert env.store.incident_get(first)["attributions"]["H12"]["artifact_id"] == "X-shap"
