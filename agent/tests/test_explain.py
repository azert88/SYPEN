from __future__ import annotations

import pytest

import energymind_contracts as c
from energymind_agent.case.claim_checker import check_claims, check_text, extract_numbers
from energymind_agent.case.explain import render
from energymind_agent.case.inquiry import Inquiry

from helpers import example, result, verdict, request


def test_supported_number_formats_are_extracted():
    assert extract_numbers("229,4 V") == [229.4]
    assert extract_numbers("229.4 V") == [229.4]
    assert extract_numbers("٢٢٩٫٤ V") == [229.4]


def test_percent_matches_the_fraction():
    assert check_text("confiance 45 %", allowed=[0.45]) == []
    assert check_text("confiance 45%", allowed=[0.45]) == []


def test_identifier_digits_are_not_numbers():
    assert check_text("maison H12, preuve E94, noeud N1, incident I17", allowed=[]) == []


def test_invented_number_is_rejected():
    assert check_text("tension 240 V", allowed=[229.4]) != []


def test_tolerance_is_one_percent_relative():
    assert check_text("tension 229,0 V", allowed=[229.4]) == []
    assert check_text("tension 225 V", allowed=[229.4]) != []


def test_unknown_evidence_id_in_a_claim_is_rejected():
    bad = [c.Claim(claim="x", evidence_id="E999")]
    assert check_claims(bad, evidence_ids={"E92"}, values={}) != []


def test_cited_value_must_come_from_that_evidence():
    claim = [c.Claim(claim="x", evidence_id="E94", values=[c.CitedValue(name="observed", value=240.0, unit="V")])]
    assert check_claims(claim, evidence_ids={"E94"}, values={"E94": [229.4]}) != []
    ok = [c.Claim(claim="x", evidence_id="E94", values=[c.CitedValue(name="observed", value=229.4, unit="V")])]
    assert check_claims(ok, evidence_ids={"E94"}, values={"E94": [229.4]}) == []


def make_inq(unsupported=True):
    req = c.InvestigationRequest.model_validate(example("01_investigation_request"))
    res = result("neighbour_voltage_consistency", "neighbours_normal", ["meter:H11", "meter:H13"])
    res = res.model_copy(update={"check": res.check.model_copy(update={"observed": 229.4})})
    hyps = [c.Hypothesis(kind="grid_voltage_event", status="eliminated", contradicting_evidence_ids=["E94"]),
            c.Hypothesis(kind="sensor_bias", channel="v", status="open"),
            c.Hypothesis(kind="service_connection_fault", status="open")]
    return Inquiry(request=req, hyps=hyps, results=[res], evidence_ids=["E92", "E93", "E94"], contradiction_ids=[],
                   checks_run=[c.CheckSummary(check_id=res.request_check_id, evidence_id="E94", outcome=res.outcome)],
                   missing=["terminal_voltage"], sources=3, repeat_count=0, retrieved_case_ids=[])


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_template_is_deterministic_grounded_and_names_unsupported_checks(lang):
    inq = make_inq()
    e = render(inq, lang)
    assert e.generator == "template" and e.language == lang
    assert "energy_counter" in e.text                      # unsupported check is named
    assert e.text == render(inq, lang).text                # deterministic
    for cl in e.claims:
        assert cl.evidence_id in inq.evidence_ids


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_template_never_says_passed_for_an_unsupported_check(lang):
    e = render(make_inq(), lang)
    line = next(l for l in e.text.splitlines() if "energy_counter" in l)
    assert not any(w in line.lower() for w in ("passed", "réussi", "ok"))


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_template_passes_its_own_number_checker(lang):
    inq = make_inq()
    e = render(inq, lang)
    allowed = [0.45, 229.4]
    assert check_text(e.text, allowed=allowed) == []


def test_template_includes_confidence_copied_from_the_verdict():
    assert "45" in render(make_inq(), "fr").text


def test_an_unknown_language_is_not_silently_faked():
    with pytest.raises(ValueError):
        render(make_inq(), "de")


def test_template_states_what_was_ruled_out_and_what_remains():
    fr = render(make_inq(), "fr").text
    assert "grid_voltage_event" in fr and "sensor_bias" in fr and "service_connection_fault" in fr
    assert "terminal_voltage" in fr


def test_template_for_a_benign_conclusion_is_calm():
    inq = make_inq()
    inq.hyps = [c.Hypothesis(kind="benign_new_load", status="supported", supporting_evidence_ids=["E94"])]
    en = render(inq, "en").text.lower()
    assert "no action" in en


@pytest.mark.parametrize("lang", ["fr", "en", "ar"])
def test_an_undecided_check_says_why_without_its_internal_figure(lang):
    inq = make_inq()
    r = inq.results[0]
    note = "the suspect's own deviation is below what this check can see (gate 2.0x threshold)"
    inq.results = [r.model_copy(update={"check": r.check.model_copy(update={"supported": False, "note": note})})]
    e = render(inq, lang)
    assert "the suspect's own deviation is below what this check can see" in e.text
    assert "gate" not in e.text and check_text(e.text, allowed=[0.45]) == []


@pytest.mark.parametrize("lang", ["fr", "en", "ar"])
@pytest.mark.parametrize("why", ["tool_failure", "deadline", "budget_exhausted"])
def test_why_an_investigation_stopped_is_said_in_words_not_a_code(lang, why):
    inq = make_inq()
    inq.stop_reason = why
    assert why not in render(inq, lang).text


@pytest.mark.parametrize("lang", ["fr", "en", "ar"])
def test_a_law_the_physics_could_not_size_is_said_so_not_printed_as_dashes(lang):
    from test_law_screen import _law
    inq = make_inq()
    inq.law_results, inq.law_evidence_id = [_law("L6_branch_kvl", "violated", observed=None, lo=None, hi=None)], "E93"
    line = next(l for l in render(inq, lang).text.splitlines() if "L6_branch_kvl" in l)
    assert " - " not in line and "E93" in line
