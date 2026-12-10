from __future__ import annotations

from energymind_agent.case.hypotheses import default_hypotheses, from_strings, update_hypotheses
from energymind_agent.case.planner import candidate_checks, plan_next

from helpers import result

V = from_strings(["sensor_bias:v", "service_connection_fault", "grid_voltage_event"])
P = from_strings(default_hypotheses(["p"], per_phase=False))
ALL = ["neighbour_voltage_consistency", "upstream_voltage_consistency", "feeder_power_balance",
       "neighbour_pv_consistency", "load_context", "frozen_run", "replay_match", "noise_level", "phase_balance"]


def plan(hyps, supported, used=(), remaining=3, channels=("v",), **kw):
    return plan_next(hyps, supported, set(used), remaining, channels=list(channels), **kw)


def test_i17_chooses_neighbours_then_stops_when_only_terminal_voltage_remains():
    sup = ["neighbour_voltage_consistency", "upstream_voltage_consistency", "apparent_power"]
    d = plan(V, sup)
    # both separate the same causes; the measured stronger one goes first (it used to win on the alphabet). On v4's
    # labelled events the neighbour check decided 93 % of the time, the upstream check 87 % (configs/check_power.yaml)
    assert d.next_step == "run_check" and d.check_id == "neighbour_voltage_consistency"
    after = update_hypotheses(V, result("neighbour_voltage_consistency", "neighbours_normal",
                                        ["meter:H11", "meter:H13"]), "meter:H12", ["v"])
    d2 = plan(after, sup, used=["neighbour_voltage_consistency"])
    assert d2.next_step == "stop", d2


def test_no_neighbour_house_stops_without_spending_budget():
    d = plan(V, ["apparent_power"])  # ECO / AMPds2: no network check is supported
    assert d.next_step == "stop" and d.check_id is None


def test_never_picks_a_check_outside_supported_checks():
    d = plan(V, ["upstream_voltage_consistency"])
    assert d.check_id == "upstream_voltage_consistency"


def test_never_repeats_a_check():
    d = plan(V, ["neighbour_voltage_consistency"], used=["neighbour_voltage_consistency"])
    assert d.next_step == "stop"


def test_stops_at_zero_budget():
    assert plan(V, ALL, remaining=0).next_step == "stop"


def test_tie_break_is_deterministic():
    runs = {plan(P, ALL, channels=("p",)).check_id for _ in range(20)}
    assert len(runs) == 1


def test_power_channel_starts_with_the_check_of_the_largest_expected_separation():
    # ADR-8: expected separation = causes a check could separate x its MEASURED definite rate (configs/check_power.yaml);
    # a check that separates many causes but rarely decides comes after one that separates fewer and always decides
    from energymind_agent.case.catalog import CHECK_POWER
    d = plan(P, ALL, channels=("p",))
    cands = candidate_checks(P, ALL, set(), channels=("p",))
    expected = lambda c: len(c[1]) * CHECK_POWER.get(c[0], 1.0)          # noqa: E731
    assert d.next_step == "run_check" and d.check_id == cands[0][0]
    assert expected(cands[0]) == max(expected(c) for c in cands)


def test_load_context_waits_for_a_consistent_balance():
    assert plan(P, ["load_context"], channels=("p",)).next_step == "stop"
    d = plan(P, ["load_context"], channels=("p",), prior_outcomes={"balance_ok"})
    assert d.check_id == "load_context"


def test_high_confidence_quarantine_path_requests_an_independent_source():
    measurement_only = from_strings(["sensor_bias:v", "sensor_drift:v"])
    d = plan(measurement_only, ["neighbour_voltage_consistency", "frozen_run"], need_independent_source=True)
    assert d.check_id == "neighbour_voltage_consistency"


def test_need_for_a_source_without_an_independent_check_stops():
    measurement_only = from_strings(["sensor_bias:v", "sensor_drift:v"])
    assert plan(measurement_only, ["frozen_run"], need_independent_source=True).next_step == "stop"


def test_a_calendar_check_is_never_picked_to_add_an_independent_source():
    # maintenance_window reads the planned-work calendar, not a meter: it can never add the meter source asked for
    measurement_only = from_strings(["sensor_bias:v", "sensor_drift:v"])
    assert plan(measurement_only, ["maintenance_window", "frozen_run"], need_independent_source=True).next_step == "stop"
    d = plan(measurement_only, ["maintenance_window", "neighbour_voltage_consistency"], need_independent_source=True)
    assert d.check_id == "neighbour_voltage_consistency"


def test_the_calendar_is_only_eligible_while_frozen_or_dropout_is_open():
    # its informative answer (planned work) is rare: it is worth a diagnostic only against a frozen or dropped meter
    no_frozen = from_strings(default_hypotheses(["p"], per_phase=False))
    no_frozen = [h for h in no_frozen if h.kind != "frozen_or_dropout"]
    assert "maintenance_window" not in dict(candidate_checks(no_frozen, ["maintenance_window"], set(), channels=["p"]))
    out = [h.model_copy(update={"status": "eliminated"}) if h.kind == "frozen_or_dropout" else h for h in P]
    assert "maintenance_window" not in dict(candidate_checks(out, ["maintenance_window"], set(), channels=["p"]))
    assert "maintenance_window" in dict(candidate_checks(P, ["maintenance_window"], set(), channels=["p"]))


def test_single_family_that_no_check_can_split_stops():
    only_grid = from_strings(["grid_voltage_event"])
    assert plan(only_grid, ALL, used=["neighbour_voltage_consistency", "upstream_voltage_consistency"]).next_step == "stop"


def test_decision_targets_are_valid_hypothesis_kinds_and_reason_is_short():
    d = plan(V, ["neighbour_voltage_consistency"])
    assert d.target_hypotheses and len(d.reason) <= 400


def test_a_check_that_could_only_confirm_a_cause_nobody_suspects_is_not_run():
    # frozen_run would confirm "frozen_or_dropout"; if that cause is not among the open ones it cannot separate anything
    suspects = from_strings(["sensor_bias:v", "service_connection_fault"])
    assert plan(suspects, ["frozen_run", "replay_match", "noise_level"]).next_step == "stop"


def test_a_check_is_still_run_when_it_can_confirm_an_open_cause():
    suspects = from_strings(["sensor_bias:v", "frozen_or_dropout:v"])
    assert plan(suspects, ["frozen_run"]).check_id == "frozen_run"


# ---- measured power (plan 2026-11-10 step 4): a check that rarely answers is not worth a diagnostic ----
def test_a_check_that_never_decides_on_real_data_is_never_planned(monkeypatch):
    import energymind_agent.case.planner as planner
    monkeypatch.setattr(planner, "CHECK_POWER", {"phase_balance": 0.0})
    cands = planner.candidate_checks(P, ["phase_balance"], set(), channels=("p_l1",))
    assert all(cid != "phase_balance" for cid, _ in cands)


def test_measured_power_breaks_ties_between_equally_separating_checks(monkeypatch):
    import energymind_agent.case.planner as planner
    cands = planner.candidate_checks(P, ["frozen_run", "noise_level"], set(), channels=("p",))
    sep = dict(cands)
    if len(sep.get("frozen_run", ())) == len(sep.get("noise_level", ())):
        monkeypatch.setattr(planner, "CHECK_POWER", {"frozen_run": 0.1, "noise_level": 0.9})
        assert planner.candidate_checks(P, ["frozen_run", "noise_level"], set(), channels=("p",))[0][0] == "noise_level"
        monkeypatch.setattr(planner, "CHECK_POWER", {"frozen_run": 0.9, "noise_level": 0.1})
        assert planner.candidate_checks(P, ["frozen_run", "noise_level"], set(), channels=("p",))[0][0] == "frozen_run"


def test_a_voltage_effect_does_not_count_a_power_sensor_cause_as_separable():
    # review 2026-11-11: mirror of the channel-aware elimination; ranking by kind alone wasted a diagnostic
    from energymind_agent.case.catalog import CHECKS
    from energymind_agent.case.hypotheses import default_hypotheses, from_strings
    from energymind_agent.case.planner import _separable
    hyps = [h.model_copy(update={"status": "eliminated"}) if (h.kind, h.channel) == ("sensor_bias", "v") else h
            for h in from_strings(default_hypotheses(["v", "p"], per_phase=False))]
    live = [h for h in hyps if h.status != "eliminated"]
    sep = _separable(CHECKS["neighbour_voltage_consistency"], {h.kind for h in live}, set(), ["v", "p"], set(),
                     live=live)
    assert "sensor_bias" not in sep and "grid_voltage_event" in sep


def test_only_a_check_that_could_rule_something_out_makes_the_stop_a_budget_stop():
    # review 2026-11-11: all 83 real alerts said "budget exhausted" although what remained could only support a cause;
    # an operator reads "budget" as "more checks would have decided"
    from energymind_agent.case.hypotheses import default_hypotheses, from_strings
    from energymind_agent.case.planner import could_rule_out
    hyps = from_strings(default_hypotheses(["p"], per_phase=False))
    assert could_rule_out(hyps, ["replay_match"], set(), channels=["p"])     # a replay match rules a sensor bias out
    assert not could_rule_out(hyps, ["frozen_run"], set(), channels=["p"])   # v4: not_frozen rules nothing out
    assert not could_rule_out(hyps, ["load_context"], set(), channels=["p"], prior_outcomes=["balance_ok"])
    assert not could_rule_out(hyps, ["frozen_run"], {"frozen_run"}, channels=["p"])   # already used
