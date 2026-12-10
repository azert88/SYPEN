"""Arabic explanations (report 7.4: French, Arabic and English; FINISH_PLAN Task 15)."""
from __future__ import annotations

import energymind_contracts as c
from energymind_agent.case.claim_checker import check_draft, check_text
from energymind_agent.case.explain import render
from energymind_agent.case.locales import load_locale

from test_explain import make_inq


def test_arabic_template_renders_every_section():
    e = render(make_inq(), "ar")
    assert e.language == "ar" and e.claim_check == "passed"
    t = load_locale("ar")["template"]
    for key in ("ruled_out", "remaining"):
        assert t[key].split(":")[0] in e.text
    assert "45" in e.text


def test_every_locale_has_the_same_sections():
    keys = {lang: (set(load_locale(lang)["template"]), set(load_locale(lang)["rationale"])) for lang in ("fr", "en", "ar")}
    assert keys["ar"] == keys["fr"] == keys["en"]


def test_claim_checker_reads_eastern_arabic_digits():
    assert check_text("الجهد ٢٣٠ فولت", [229.4]) == []                 # within 1 %
    assert check_text("الجهد ٢٤٠ فولت", [229.4]) != []                 # an invented number is caught


def test_accusation_words_are_blocked_in_arabic():
    for word in ("احتيال", "بالسرقة", "لص", "غش", "تلاعب"):
        out = check_draft(f"العقدة N1: {word}", [], allowed_numbers=[], evidence_ids=set(), evidence_values={},
                          aliases={"N1"})
        assert any("accusatory" in r for r in out), word


def test_arabic_proposal_rationale(tmp_path):
    from env import Env
    env = Env(tmp_path, label="measurement_problem", conf=0.9)
    res = env.engine(language="ar").investigate(env.request)
    assert res.proposal.explanation.language == "ar"
    assert all(any("\u0600" <= ch <= "\u06ff" for ch in a.rationale) for a in res.proposal.proposed_actions)
    assert c.proposal_violations(res.proposal, env.request) == []
