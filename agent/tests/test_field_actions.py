"""The field actions: picked from evidence, priced from evidence, ranked deterministically, claim-checked, and never
able to run without a person (docs/report/actions-and-value.md)."""
from __future__ import annotations

import copy
import random
from datetime import timedelta
from pathlib import Path

import pytest
import yaml

import energymind_contracts as c
from energymind_agent.case import field_actions as FA
from energymind_agent.case.claim_checker import check_value
from energymind_agent.case.inquiry import Inquiry
from energymind_agent.case.locales import available, load_locale
from energymind_agent.case.proposal_builder import build_proposal
from energymind_agent.coordination.policy import load_policy

from helpers import NOW, POLICY_PATH, request, verdict
from test_value import BALANCE, FP_EID, LAW_EID, check, law

POLICY = load_policy(POLICY_PATH)
CFG_DIR = Path(__file__).resolve().parents[1] / "configs"


def hyp(kind, status="open", supports=(), against=()):
    return c.Hypothesis(kind=kind, status=status, supporting_evidence_ids=list(supports),
                        contradicting_evidence_ids=list(against))


def inquiry(hyps, *, results=(), laws=(), notes=None, label="physical_event", conf=0.9, belief=None, ids=()):
    req = request([verdict(label=label, conf=conf, channels=("v",), hypotheses=(), evidence=("E92",))])
    refs = [e for h in hyps for e in (*h.supporting_evidence_ids, *h.contradicting_evidence_ids)]
    seen = [r.evidence_id for r in results] + ([LAW_EID] if laws else [])
    return Inquiry(request=req, hyps=list(hyps), evidence_ids=list(dict.fromkeys(["E92", *ids, *seen, *refs])),
                   results=list(results), law_results=list(laws), law_evidence_id=LAW_EID if laws else None,
                   evidence_notes=notes or {}, belief=belief)


FOOTPRINT = {FP_EID: {"kind": "feeder_check", "produced_by": "footprint",
                      "summary": {"outcome": "footprint_several", "alarming": 6, "members": 12}}}
OUTAGE = [hyp("outage", "supported", supports=["E-SYM", FP_EID]), hyp("grid_voltage_event", "eliminated", against=["E-UP"])]


def build(inq, lang="en"):
    p = build_proposal(inq, POLICY, NOW, trace_id="T1", proposal_id="P1", language=lang)
    assert c.proposal_violations(p, inq.request) == [] and p.status != "fallback"
    return p


def by_action(p):
    return {r.action: r for r in p.ranked_actions}


# ---------------------------------------------------------------- selection from evidence
def test_an_outage_with_its_footprint_proposes_a_crew_and_a_customer_notice_with_computed_values():
    p = build(inquiry(OUTAGE, notes=FOOTPRINT))
    names = {a.action for a in p.proposed_actions}
    assert {"dispatch_crew", "notify_customers", "flag_sample", "request_inspection"} <= names
    r = by_action(p)
    for name in ("dispatch_crew", "notify_customers"):
        v = r[name].value
        assert v.computable and v.unit == "customer_minutes" and v.claim_check == "passed"
        assert v.amount == 6 * 1 * 15       # the alarm's window is one 15-minute step: 6 houses x 15 minutes
        assert "6 customers" in v.text and FP_EID in v.text
        assert r[name].authority == "human" and r[name].work_order.where == "H12"
        assert FP_EID in r[name].evidence_ids and FP_EID in p.evidence_ids


def test_without_the_footprint_the_crew_is_still_proposed_but_its_value_says_it_cannot_be_computed():
    inq = inquiry(OUTAGE, laws=(law("L6_branch_kvl", "violated", 6.8, lo=0.3, hi=0.54, unit="V"),))
    p = build(inq)
    names = {a.action for a in p.proposed_actions}
    assert "dispatch_crew" in names and "notify_customers" not in names      # a notice needs the affected count
    v = by_action(p)["dispatch_crew"].value
    assert v.computable is False and v.amount is None and v.tnd_equivalent is None and v.reason


def test_an_action_is_never_proposed_on_a_cause_alone():
    p = build(inquiry([hyp("outage", "supported", supports=["E-SYM"])]))      # no footprint, no violated law
    assert {a.action for a in p.proposed_actions}.isdisjoint(c.FIELD_ACTIONS)


def test_transformer_overload_proposes_a_crew_and_a_relief_plan_priced_by_its_peak_only():
    hyps = [hyp("transformer_overload", "supported", supports=[LAW_EID])]
    p = build(inquiry(hyps, laws=(law("L12_thermal_loading", "violated", 1.23),)))
    r = by_action(p)
    assert {"dispatch_crew", "relief_plan"} <= set(r)
    v = r["relief_plan"].value
    assert v.unit == "peak_loading_pct" and v.amount == 123.0 and "123 %" in v.text
    assert not any("hours" in k and "above" in k for k in v.figures)           # the hours above the rating are omitted
    assert "transformer" in r["relief_plan"].work_order.what.lower()


def test_a_billing_review_and_a_security_check_follow_the_balance_residual():
    hyps = [hyp("falsified_reporting"), hyp("sensor_bias"), hyp("demand_change")]
    inq = inquiry(hyps, laws=(law("L4_zone_balance_p", "violated", 0.1, note=BALANCE),), label="measurement_problem", conf=0.6)
    r = by_action(build(inq))
    assert {"billing_review", "security_check"} <= set(r)
    v = r["billing_review"].value
    assert v.computable and v.unit == "TND" and v.assumptions == ["tariff_tnd_per_kwh"] and "tariff" in v.text
    assert "fraud" not in r["security_check"].why.lower() and "theft" not in r["security_check"].why.lower()


def test_a_remote_restart_is_proposed_only_when_it_is_the_one_cause_left():
    both = (check("check_meter_agreement", "meters_disagree", 0.5, "E-CM"), check("load_context", "within_known_pattern", 800.0, "E-LC"),
            check("frozen_run", "frozen_confirmed", 3.0, "E-FR"))
    only = [hyp("frozen_or_dropout", "supported", supports=["E-FR"]),
            hyp("outage", "eliminated", against=["E-CM"]), hyp("demand_change", "eliminated", against=["E-FR"])]
    p = build(inquiry(only, results=both, label="measurement_problem", conf=0.6))
    v = by_action(p)["remote_meter_restart"].value
    assert v.unit == "kWh" and v.computable
    rival = [*only, hyp("sensor_bias")]                                    # a second cause still open: never a mutation
    names = {a.action for a in build(inquiry(rival, results=both, label="measurement_problem", conf=0.6)).proposed_actions}
    assert "remote_meter_restart" not in names


def test_a_benign_event_told_from_a_fault_carries_the_avoided_dispatch_as_the_case_value():
    p = build(inquiry([hyp("benign_pv_ramp", "supported", supports=["E-PV"])], label="measurement_problem", conf=0.6))
    assert p.proposed_actions == [] and p.ranked_actions == []
    v = p.case_value
    assert v.unit == "truck_rolls_avoided" and v.label == "avoided cost (assumption)" and v.claim_check == "passed"
    assert "truck_roll_cost_tnd" in v.assumptions and "E-PV" in v.evidence_ids


# ---------------------------------------------------------------- the ranking
def test_ranking_is_value_first_then_reversibility_then_name_and_numbered_from_one():
    p = build(inquiry(OUTAGE, notes=FOOTPRINT))
    assert [r.rank for r in p.ranked_actions] == [1, 2, 3, 4]
    assert [r.action for r in p.ranked_actions] == ["dispatch_crew", "notify_customers", "flag_sample", "request_inspection"]
    # equal value: the name decides; no value: the reversible, automatic flag comes before the human inspection
    assert all(r.value.computable for r in p.ranked_actions[:2]) and not p.ranked_actions[2].value.computable


def test_ranking_is_deterministic_whatever_order_the_evidence_arrives_in():
    base = inquiry(OUTAGE, notes=FOOTPRINT, laws=(law("L6_branch_kvl", "violated", 6.8, lo=0.3, hi=0.54, unit="V"),))
    want = [(r.action, r.value.model_dump_json()) for r in build(base).ranked_actions]
    for seed in range(5):
        rng = random.Random(seed)
        hyps = rng.sample(OUTAGE, len(OUTAGE))
        shuffled = inquiry(hyps, notes=dict(rng.sample(sorted(FOOTPRINT.items()), 1)), laws=base.law_results)
        assert [(r.action, r.value.model_dump_json()) for r in build(shuffled).ranked_actions] == want


def test_at_most_four_are_ranked_and_each_one_is_a_proposed_action():
    p = build(inquiry([*OUTAGE, hyp("transformer_overload", "supported", supports=[LAW_EID])], notes=FOOTPRINT,
                      laws=(law("L12_thermal_loading", "violated", 1.2),)))
    assert len(p.ranked_actions) <= 4
    hashes = {a.action_hash for a in p.proposed_actions}
    assert all(r.action_hash in hashes for r in p.ranked_actions)


def test_the_confidence_of_an_action_is_the_cases_own_weighed_one_never_the_detectors():
    belief = {"outage": 0.7, "grid_voltage_event": 0.0, "no_fault": 0.3}
    r = by_action(build(inquiry(OUTAGE, notes=FOOTPRINT, belief=belief, conf=0.9)))
    assert r["dispatch_crew"].confidence == pytest.approx(0.7) and r["dispatch_crew"].confidence_basis == "weighed_belief"
    assert r["flag_sample"].confidence is None                              # no cause answered: nothing to relabel
    none = by_action(build(inquiry(OUTAGE, notes=FOOTPRINT, belief=None, conf=0.9)))
    assert none["dispatch_crew"].confidence is None                         # not weighed: not the detector's 0.9


def test_the_detectors_label_and_confidence_are_copied_untouched():
    inq = inquiry(OUTAGE, notes=FOOTPRINT, conf=0.9)
    p = build(inq)
    assert p.verdict_label == "physical_event" and p.confidence == 0.9


def test_narrowing_the_actions_keeps_the_ranking_consistent():
    p = build(inquiry(OUTAGE, notes=FOOTPRINT))
    kept = [a for a in p.proposed_actions if a.action != "dispatch_crew"]
    n = FA.narrow(p, kept)
    assert "dispatch_crew" not in {r.action for r in n.ranked_actions} and [r.rank for r in n.ranked_actions] == [1, 2, 3]
    c.Proposal.model_validate(n.model_dump(mode="json"))


# ---------------------------------------------------------------- the claim check on values
def test_a_value_whose_wording_holds_an_invented_number_is_dropped_and_the_failure_recorded(monkeypatch):
    real = load_locale("en")
    bad = copy.deepcopy(real)
    bad["value_text"]["outage_customer_minutes"] += " That is about 999 families."
    monkeypatch.setattr(FA, "load_locale", lambda lang: bad)
    inq = inquiry(OUTAGE, notes=FOOTPRINT)
    f = FA.facts_of(inq, 15)
    value, failures = FA.value_of(FA.ACTIONS, "dispatch_crew", ["outage"], f, inq, "en", 0.01)
    assert value.computable is False and value.claim_check == "failed" and value.amount is None
    assert failures and "999" in failures[0] and "did not match" in value.reason


def test_the_check_rejects_a_driver_the_evidence_does_not_hold_and_a_foreign_evidence_id():
    inq = inquiry(OUTAGE, notes=FOOTPRINT)
    f = FA.facts_of(inq, 15)
    good, _ = FA.value_of(FA.ACTIONS, "dispatch_crew", ["outage"], f, inq, "en", 0.01)
    assert good.computable
    kw = dict(known_ids={*inq.evidence_ids}, evidence_numbers=FA.evidence_numbers(inq),
              window={"steps_observed": 1.0, "step_minutes": 15.0},
              params={k: (p.value, p.assumption) for k, p in FA.ACTIONS.value.params.items()})
    assert check_value(good, good.text, **kw) == []
    drivers = [d.model_copy(update={"value": 99.0}) if d.name == "alarming_houses" else d for d in good.drivers]
    forged = good.model_copy(update={"drivers": drivers})
    assert any("alarming_houses" in x for x in check_value(forged, good.text, **kw))
    stranger = good.model_copy(update={"evidence_ids": ["E-STRANGER"]})
    assert any("E-STRANGER" in x for x in check_value(stranger, good.text, **kw))
    assert any("not evidence of this case" in x for x in check_value(good, good.text + " See E-NOWHERE-9.", **kw))


def test_numbers_inside_evidence_ids_are_not_read_as_quantities():
    inq = inquiry(OUTAGE, notes=FOOTPRINT)
    v, failures = FA.value_of(FA.ACTIONS, "notify_customers", ["outage"], FA.facts_of(inq, 15), inq, "en", 0.01)
    assert failures == [] and FP_EID in v.text and v.claim_check == "passed"


# ---------------------------------------------------------------- the configuration
def test_every_action_has_its_texts_in_every_language():
    for lang in available():
        loc = load_locale(lang)
        for name, entry in FA.ACTIONS.entries.items():
            assert loc["actions"][name]["title"] and loc["rationale"][name]
            if entry.work_order:
                assert loc["work_order"]["roles"][entry.work_order.who] and "{node}" in loc["work_order"]["what"][name]
                assert all(loc["work_order"]["steps"][k] for k in entry.work_order.checklist)
        for model in FA.V.MODELS:
            assert loc["value_text"][model]
        for code in ("outage_not_supported", "no_footprint", "no_energy_gap", "no_overload", "not_benign", "no_alarm",
                     "unknown_model", "no_model", "claim_failed"):
            assert loc["value_reasons"][code]
        assert loc["why"] and loc["value_notes"]


def test_the_texts_hold_no_number_and_no_accusation():
    import re
    for lang in available():
        loc = load_locale(lang)
        for section in ("work_order", "actions", "value_reasons", "value_notes"):
            blob = yaml.safe_dump(loc[section], allow_unicode=True)
            assert not re.search(r"\d", blob), (lang, section)
        for name in FA.ACTIONS.entries:
            assert not re.search(r"fraud|theft|vol\b|سرقة|احتيال", loc["rationale"][name], re.I)


def test_the_pin_covers_both_files_and_moves_with_either(tmp_path):
    a, v = tmp_path / "actions.yaml", tmp_path / "value.yaml"
    a.write_text((CFG_DIR / "actions.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    v.write_text((CFG_DIR / "value.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    base = FA.load_book(a, v).version
    assert base == FA.ACTIONS.version
    v.write_text(v.read_text(encoding="utf-8") + "\n# one byte more\n", encoding="utf-8")
    assert FA.load_book(a, v).version != base
    v.write_text((CFG_DIR / "value.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    a.write_text(a.read_text(encoding="utf-8") + "\n# one byte more\n", encoding="utf-8")
    assert FA.load_book(a, v).version != base


@pytest.mark.parametrize("edit,why", [
    (lambda d: d["actions"].update(teleport={"work_order": {"who": "x", "due_minutes": 1, "checklist": []}}), "vocabulary"),
    (lambda d: d["actions"]["dispatch_crew"]["select"]["causes"]["outage"]["requires_any"].append({"law": "L99", "status": "violated"}), "law"),
    (lambda d: d["actions"]["dispatch_crew"]["select"]["causes"]["outage"]["requires_any"].append({"check": "frozen_run", "outcome": "nope"}), "outcome"),
    (lambda d: d["actions"]["dispatch_crew"]["select"]["causes"].update(not_a_cause={"requires_any": [{"footprint": ["x"]}]}), "cause"),
    (lambda d: d["actions"]["dispatch_crew"]["select"]["causes"].update(outage={}), "evidence"),
    (lambda d: d["actions"]["dispatch_crew"]["value"].update(outage="no_such_model"), "model"),
    (lambda d: d["ranking"].update(max_actions=9), "max_actions"),
])
def test_a_typo_in_actions_yaml_is_refused_at_load(tmp_path, edit, why):
    d = yaml.safe_load((CFG_DIR / "actions.yaml").read_text(encoding="utf-8"))
    edit(d)
    bad = tmp_path / "actions.yaml"
    bad.write_text(yaml.safe_dump(d), encoding="utf-8")
    with pytest.raises(ValueError):
        FA.load_book(bad)


def test_work_orders_are_drafted_with_who_what_where_due_and_a_checklist():
    d = FA.work_order_draft(FA.ACTIONS, "dispatch_crew", "H12", NOW, "fr")
    assert d.where == "H12" and "H12" in d.what and d.due == NOW + timedelta(minutes=240) and len(d.checklist) == 5
    assert FA.work_order_draft(FA.ACTIONS, "flag_sample", "H12", NOW, "fr") is None      # an automatic action: no work order
