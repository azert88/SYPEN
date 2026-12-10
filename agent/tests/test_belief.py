"""Weighing the evidence (design 2026-11-28): a probability per cause, from the detector's per-cause probabilities and
the measured outcome counts of every check and law (check_power.yaml, law_power.yaml)."""
from __future__ import annotations

import math

import energymind_contracts as c
from energymind_agent.case.belief import NO_FAULT, best_checks, load_tables, prior, restrict, tabled, update
from energymind_agent.case.catalog import REASONING
from energymind_agent.case.hypotheses import from_strings

ALPHA = 1.0


def hy(*specs):
    out = []
    for s in specs:
        body, _, st = s.partition("=")
        out.append(from_strings([body])[0].model_copy(update={"status": st or "open"}))
    return out


def test_without_the_models_probabilities_the_start_is_uniform():
    b = prior(hy("frozen_or_dropout:p", "sensor_noise:p"), None, floor=0.01)
    assert set(b) == {"frozen_or_dropout", "sensor_noise", NO_FAULT}
    assert all(math.isclose(p, 1 / 3) for p in b.values())


def test_the_normal_house_causes_are_one_no_fault_state():
    clean = sorted(REASONING.clean_data_is)
    b = prior(hy("frozen_or_dropout:p", *clean), {"frozen_or_dropout": 0.6, "normal": 0.3, clean[0]: 0.1}, floor=0.01)
    assert set(b) == {"frozen_or_dropout", NO_FAULT}
    assert math.isclose(b[NO_FAULT], 0.4, rel_tol=1e-6) and math.isclose(sum(b.values()), 1)


def test_a_cause_the_model_does_not_name_gets_the_floor():
    b = prior(hy("frozen_or_dropout:p", "outage"), {"frozen_or_dropout": 0.9, "normal": 0.1}, floor=0.01)
    assert b["outage"] < b[NO_FAULT] < b["frozen_or_dropout"] and b["outage"] > 0


def test_a_confirmed_frozen_register_raises_the_frozen_meter():
    b = {"frozen_or_dropout": 0.5, NO_FAULT: 0.5}
    after = update(b, "frozen_run", "frozen_confirmed", "p", alpha=ALPHA)
    assert after["frozen_or_dropout"] > 0.9


def test_an_outcome_never_seen_under_a_cause_keeps_it_possible():
    b = {"frozen_or_dropout": 0.5, NO_FAULT: 0.5}
    after = update(b, "frozen_run", "not_frozen", "p", alpha=ALPHA)
    assert all(p > 0 for p in after.values())


def test_an_unknown_check_changes_nothing():
    b = {"frozen_or_dropout": 0.5, NO_FAULT: 0.5}
    assert update(b, "no_such_check", "x", "p", alpha=ALPHA) == b


def test_an_untabled_cause_gets_the_mean_likelihood():
    assert not tabled("model_mismatch") and tabled("frozen_or_dropout")
    b = {"frozen_or_dropout": 1 / 3, NO_FAULT: 1 / 3, "model_mismatch": 1 / 3}
    after = update(b, "frozen_run", "frozen_confirmed", "p", alpha=ALPHA)
    lo, hi = sorted([after["frozen_or_dropout"], after[NO_FAULT]])
    assert lo < after["model_mismatch"] < hi


def test_all_weights_zero_returns_the_input():
    b = {"frozen_or_dropout": 0.0, NO_FAULT: 0.0}
    assert update(b, "frozen_run", "frozen_confirmed", "p", alpha=ALPHA) == b


def test_restrict_keeps_only_causes_still_alive():
    b = {"frozen_or_dropout": 0.5, "outage": 0.3, NO_FAULT: 0.2}
    after = restrict(b, hy("frozen_or_dropout:p", "outage=eliminated"))
    assert after["outage"] == 0 and math.isclose(sum(after.values()), 1)
    assert after[NO_FAULT] > 0                       # a case with no clean cause listed keeps the no-fault state


def test_no_fault_goes_when_every_clean_cause_is_eliminated():
    clean = sorted(REASONING.clean_data_is)
    b = {"frozen_or_dropout": 0.5, NO_FAULT: 0.5}
    after = restrict(b, hy("frozen_or_dropout:p", *[f"{k}=eliminated" for k in clean]))
    assert after[NO_FAULT] == 0 and math.isclose(after["frozen_or_dropout"], 1)


def test_the_check_that_tells_the_most_comes_first():
    b = {"frozen_or_dropout": 0.5, NO_FAULT: 0.5}
    ranked = best_checks(b, ["phase_balance", "frozen_run"], "p", alpha=ALPHA)
    assert ranked[0][0] == "frozen_run" and ranked[0][1] > ranked[-1][1]


def test_the_tables_hold_checks_and_laws():
    t = load_tables()
    assert "frozen_run" in t and any(k.startswith("L") for k in t)
    assert isinstance(c.HYPOTHESIS_FAMILY, dict)


def test_a_clean_law_answer_weighs_no_fault():
    # final review: law tables store clean windows as "none", which no_fault never looked up
    b = {"frozen_or_dropout": 0.5, NO_FAULT: 0.5}
    # v4: L1 cannot be learned on v4's meters (current is derived from power and voltage); L18 is tabled
    after = update(b, "L18_data_completeness", "verified", "p", alpha=ALPHA)
    assert after[NO_FAULT] != 0.5


def test_a_check_that_covers_none_of_the_causes_is_not_ranked_first():
    # final review: L16 (cells only for battery_discharge_failure, outage) ranked first on a frozen/overload/no-fault case
    b = {"frozen_or_dropout": 0.4, "transformer_overload": 0.3, NO_FAULT: 0.3}
    ranked = dict(best_checks(b, ["L16_backup_supply", "frozen_run"], "p", alpha=ALPHA))
    assert ranked.get("L16_backup_supply", 0) < ranked["frozen_run"]


def test_planned_maintenance_weighs_no_fault_over_a_frozen_meter():
    """Review 2026-12-09: a case comes from a flagged window, so the calendar's no-fault cell is measured on the hard
    negatives (no-fault windows that look like faults), not on random clean windows: planned work favours no fault."""
    b = {NO_FAULT: 0.5, "frozen_or_dropout": 0.5}
    for ch in ("p", "v"):
        after = update(b, "maintenance_window", "planned_maintenance", ch, alpha=ALPHA)
        assert after[NO_FAULT] > after["frozen_or_dropout"], after


def test_the_calendar_is_not_ranked_once_frozen_or_dropout_is_out():
    b = {NO_FAULT: 0.5, "sensor_noise": 0.5, "frozen_or_dropout": 0.0}
    assert "maintenance_window" not in dict(best_checks(b, ["maintenance_window", "noise_level"], "p", alpha=ALPHA))
