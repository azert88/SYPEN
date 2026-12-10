"""The model's suspect is a lead the agent tests first; a confirming check is a new evidence basis (design 5.3, 5.4).

The lead is information, never evidence: the detector's label still eliminates nothing (rule 0)."""
from __future__ import annotations

from energymind_agent.case.catalog import REASONING
from energymind_agent.case.lead import apply_lead_result, lead_for
from energymind_agent.coordination.policy import evaluate_action
from energymind_agent.harness.case_file import CaseFile

from env import Env
from test_law_screen import Laws, _law
from test_physics_lead_engine import _run
from test_policy import POL, preq


def test_the_model_leads_name_a_testing_check_for_each_suspect():
    assert lead_for("frozen_or_dropout").check == "frozen_run"
    assert lead_for("delay_or_replay").check == "replay_match"
    assert lead_for("sensor_noise").check == "noise_level"
    assert lead_for("sensor_drift") is None                     # no check tests it directly
    for kind, lead in REASONING.model_leads.items():
        effects = REASONING.checks[lead.check].effects
        assert lead.confirms in effects and lead.contradicts in effects, kind


def test_the_case_file_names_the_models_suspect_and_its_check():
    case = CaseFile(incident_id="I-1", brief={"node_id": "house_07"})
    text = case.render({"model_suspect": "frozen_or_dropout", "model_confidence": 0.9957}, 2000)
    assert "## The model's suspect" in text and "frozen or dropout" in text and "frozen_run" in text
    assert "99.6" in text


def test_no_lead_section_without_a_suspect():
    case = CaseFile(incident_id="I-1", brief={"node_id": "house_07"})
    assert "The model's suspect" not in case.render({}, 2000)


def test_a_confirming_check_lifts_model_only_to_model_confirmed():
    state = {"model_suspect": "frozen_or_dropout", "lead_basis": "model_only"}
    entry = apply_lead_result(state, "frozen_run", "frozen_confirmed")
    assert state["lead_basis"] == "model_confirmed" and state["model_confirmed"] is True
    assert entry["type"] == "model_lead_tested" and entry["result"] == "confirmed"


def test_a_contradicting_check_records_a_disagreement():
    state = {"model_suspect": "frozen_or_dropout", "lead_basis": "model_only"}
    entry = apply_lead_result(state, "frozen_run", "not_frozen")
    assert state["model_disagrees"] is True and state["lead_basis"] == "model_only"
    assert entry["result"] == "contradicted"


def test_another_check_or_no_suspect_changes_nothing():
    state = {"model_suspect": "frozen_or_dropout", "lead_basis": "model_only"}
    assert apply_lead_result(state, "noise_level", "noise_high") is None and state["lead_basis"] == "model_only"
    assert apply_lead_result({"lead_basis": "model_only"}, "frozen_run", "frozen_confirmed") is None


def test_a_scored_case_keeps_its_basis_when_confirmed():
    state = {"model_suspect": "frozen_or_dropout", "lead_basis": "scored"}
    apply_lead_result(state, "frozen_run", "frozen_confirmed")
    assert state["lead_basis"] == "scored" and state["model_confirmed"] is True


def test_a_frozen_meter_case_runs_with_its_lead_and_the_label_still_eliminates_nothing(tmp_path):
    held = [_law("L4_zone_balance_p", "verified", observed=0.002, lo=-0.02, hi=0.02, unit="1")]
    env = Env(tmp_path, truth="frozen_or_dropout", label="measurement_problem", conf=0.99,
              hypotheses=("frozen_or_dropout:p",), channels=("p",))
    eng, res, st = _run(env, Laws(held))
    assert st["model_suspect"] == "frozen_or_dropout" and st["model_confidence"] == 0.99
    initial = next(e for e in env.audit.read() if e["type"] == "hypotheses_initial")
    assert len(initial["causes"]) > 1                           # rival families are still added: nothing is assumed
    if "frozen_run" in st["used_checks"]:
        assert st["lead_basis"] == "model_confirmed"


def test_model_confirmed_is_not_under_the_model_only_cap_and_the_other_guards_stay():
    from helpers import NOW
    # with two sources, a known regime and a measurement problem, the reversible advisory runs on a confirmed case...
    ok = evaluate_action(preq("advisory_estimate", "measurement_problem", .80, 2, False, basis="model_confirmed"), POL, NOW)
    assert ok.outcome == "allow"
    # ...while the same request on a model_only case hits the cap
    capped = evaluate_action(preq("advisory_estimate", "measurement_problem", .80, 2, False, basis="model_only"), POL, NOW)
    assert capped.outcome == "review" and "model_only" in capped.reason
    # the over-trust guard is untouched: high confidence on one source still goes to a person
    guard = evaluate_action(preq("advisory_estimate", "measurement_problem", .95, 1, False, basis="model_confirmed"),
                            POL, NOW)
    assert guard.outcome == "review" and "over-trust" in guard.reason
