from __future__ import annotations

import energymind_contracts as c
from energymind_agent.case.hypotheses import (apply_physics_evidence, count_independent_sources,
                                         default_hypotheses, ensure_rival_families, from_strings,
                                         open_families, update_hypotheses)

from helpers import rec, result

H_V = from_strings(default_hypotheses(["v"], per_phase=False))
H_P = from_strings(default_hypotheses(["p"], per_phase=False))


def by_kind(hyps, kind):
    return next(h for h in hyps if h.kind == kind)


def status(hyps, kind):
    return by_kind(hyps, kind).status


# ---- initial hypotheses: the label never closes a family (G23) ----
def test_default_hypotheses_follow_affected_channels():
    assert "grid_voltage_event" not in default_hypotheses(["p"], per_phase=False)
    assert "grid_voltage_event" in default_hypotheses(["v"], per_phase=False)


def test_detector_cannot_close_the_rival_family():
    out = ensure_rival_families(["sensor_bias:v"], ["v"], per_phase=False)
    assert "grid_voltage_event" in out and "sensor_bias:v" in out


def test_i17_hypotheses_already_cover_both_families_and_stay_unchanged():
    h = ["sensor_bias:v", "service_connection_fault", "grid_voltage_event"]
    assert ensure_rival_families(h, ["v"], per_phase=False) == h


def test_power_channel_makes_benign_causes_reachable():
    out = ensure_rival_families(["demand_change"], ["p"], per_phase=False)
    assert {"benign_new_load", "benign_pv_ramp"} <= set(out)


# ---- elimination rules ----
def test_unsupported_check_changes_nothing():
    r = result("neighbour_voltage_consistency", "neighbours_normal", ["meter:H11"], supported=False)
    assert update_hypotheses(H_V, r, "meter:H12", ["v"]) == H_V


def test_neighbours_normal_eliminates_grid_with_evidence_id():
    r = result("neighbour_voltage_consistency", "neighbours_normal", ["meter:H11", "meter:H13"])
    out = update_hypotheses(H_V, r, "meter:H12", ["v"])
    grid = by_kind(out, "grid_voltage_event")
    assert grid.status == "eliminated" and grid.contradicting_evidence_ids == ["E94"]
    assert status(out, "service_connection_fault") == "open"  # a terminal fault is not visible at neighbours


def test_same_meter_evidence_cannot_eliminate_other_family():
    r = result("neighbour_voltage_consistency", "neighbours_normal", ["meter:H12"])
    out = update_hypotheses(H_V, r, "meter:H12", ["v"])
    assert status(out, "grid_voltage_event") != "eliminated"


def test_neighbours_moved_supports_grid_and_clears_voltage_measurement_causes():
    r = result("neighbour_voltage_consistency", "neighbours_moved", ["meter:H11", "meter:H13"])
    out = update_hypotheses(H_V, r, "meter:H12", ["v"])
    assert status(out, "grid_voltage_event") == "supported"
    assert status(out, "sensor_bias") != "eliminated"        # v3 study (law_power_v3 / check_power_v3, 2026-11-25): 8 bias windows (< 18): supports only


def test_local_check_separates_inside_measurement_family():
    # v4 (2026-11-30): not_frozen no longer rules a frozen meter out (seen 21x under one); a replay match still rules
    # out a sensor bias, inside the measurement family
    r = result("replay_match", "replay_confirmed", ["meter:H12"])
    out = update_hypotheses(H_P, r, "meter:H12", ["p"])
    assert status(out, "sensor_bias") == "eliminated"
    assert status(out, "demand_change") == "open"


def test_not_frozen_no_longer_rules_out_a_frozen_meter_on_v4():
    out = update_hypotheses(H_P, result("frozen_run", "not_frozen", ["meter:H12"]), "meter:H12", ["p"])
    assert status(out, "frozen_or_dropout") != "eliminated"


def test_local_check_never_crosses_family_without_the_documented_exception(monkeypatch):
    # the same frozen check with its documented exception removed: the code must refuse the family crossing
    import dataclasses

    from energymind_agent.case import catalog
    spec = catalog.CHECKS["frozen_run"]
    eff = dataclasses.replace(spec.effects["frozen_confirmed"], exception=False)
    monkeypatch.setitem(catalog.CHECKS, "frozen_run",
                        dataclasses.replace(spec, effects={**spec.effects, "frozen_confirmed": eff}))
    r = result("frozen_run", "frozen_confirmed", ["meter:H12"])
    out = update_hypotheses(H_P, r, "meter:H12", ["p"])
    assert status(out, "demand_change") != "eliminated" and status(out, "benign_new_load") != "eliminated"


def test_a_frozen_register_never_rules_out_normal_load_because_clean_data_freezes_too():
    # MEASURED 2026-11-10: frozen_confirmed on 1 of 18 clean windows (a flat house) -> three false alarms were
    # "repaired" when it ruled load changes out. It may rule out only causes it was never seen under (ADR-6)
    r = result("frozen_run", "frozen_confirmed", ["meter:H12"])
    out = update_hypotheses(H_P, r, "meter:H12", ["p"])
    assert status(out, "demand_change") != "eliminated" and status(out, "benign_new_load") != "eliminated"
    assert status(out, "falsified_reporting") != "eliminated"   # v3 study (law_power_v3 / check_power_v3, 2026-11-25): 12 falsification windows (< 18)
    assert status(out, "delay_or_replay") != "eliminated"      # a delayed series looks frozen (9/18): stays open


def test_falsified_never_eliminated_by_local_physics_passing():
    out = apply_physics_evidence(
        H_P, [c.PhysicsCheckV1(check_id="apparent_power", supported=True, passed=True)], "E92", ["p"])
    assert status(out, "falsified_reporting") != "eliminated"


def test_balance_ok_supports_load_causes_but_rules_nothing_out():
    # measured on the real dataset (results/services/check_power.json): the balance residual noise hides
    # small power-sensor faults, so a consistent balance is not proof that the suspect's register is right
    r = result("feeder_power_balance", "balance_ok", ["meter:H1", "meter:TR1-M"])
    out = update_hypotheses(H_P, r, "meter:H12", ["p"])
    assert status(out, "demand_change") == "supported"
    assert not [h for h in out if h.status == "eliminated"]


def test_balance_ok_does_not_clear_a_voltage_sensor():
    r = result("feeder_power_balance", "balance_ok", ["meter:H1", "meter:TR1-M"])
    out = update_hypotheses(H_V, r, "meter:H12", ["v"])
    assert status(out, "sensor_bias") != "eliminated"


def test_balance_broken_supports_falsification_but_rules_no_real_load_change_out():
    # MEASURED 2026-11-10: a broken feeder balance was also seen under real demand steps and new loads (ADR-6)
    r = result("feeder_power_balance", "balance_broken", ["meter:H1", "meter:TR1-M"])
    out = update_hypotheses(H_P, r, "meter:H12", ["p"])
    assert status(out, "falsified_reporting") == "supported"
    assert status(out, "demand_change") != "eliminated" and status(out, "benign_new_load") != "eliminated"


def test_load_context_needs_prior_balance_ok():
    r = result("load_context", "within_known_pattern", ["meter:H12"])
    assert status(update_hypotheses(H_P, r, "meter:H12", ["p"], prior_outcomes=()), "demand_change") != "eliminated"
    out = update_hypotheses(H_P, r, "meter:H12", ["p"], prior_outcomes=("balance_ok",))
    assert status(out, "benign_new_load") == "supported"


def test_load_context_supports_but_never_rules_out():
    """Measured on real data (results/services/check_power.json, 2026-11-08): when definite, load_context is right 58 % of the
    time and "within_known_pattern" came out on 8 of 12 real demand steps. A check that weak may support a cause, never
    eliminate one."""
    for outcome in ("within_known_pattern", "outside_known_pattern"):
        r = result("load_context", outcome, ["meter:H12"])
        out = update_hypotheses(H_P, r, "meter:H12", ["p"], prior_outcomes=("balance_ok",))
        assert not [h.kind for h in out if h.status == "eliminated"], outcome


def test_benign_cannot_be_confirmed_alone_while_power_sensor_causes_stay_open():
    # the load causes are separated from each other, but no remote check rules out a small power-sensor fault:
    # the incident stays open to a human instead of closing as "benign" (safe direction, measured)
    out = [h for h in H_P if h.kind != "sensor_noise"]
    for r in [result("feeder_power_balance", "balance_ok", ["meter:H1", "meter:TR1-M"], eid="E1"),
              result("neighbour_pv_consistency", "pv_not_shared", ["meter:H1", "meter:H2"], eid="E2"),
              result("load_context", "within_known_pattern", ["meter:H12"], eid="E3")]:
        out = update_hypotheses(out, r, "meter:H12", ["p"], prior_outcomes=("balance_ok",))
    live = {h.kind for h in out if h.status != "eliminated"}
    assert "benign_new_load" in live
    assert "benign_pv_ramp" in live           # "not shared" was once seen under a real PV ramp: it rules nothing out
    assert "demand_change" in live            # load_context cannot separate it (measured), so it stays open
    assert "sensor_bias" in live


def test_a_violated_relation_of_the_suspect_meter_supports_sensor_causes_but_rules_nothing_out():
    # review 2026-11-11: a relation computed from the suspect's own meter is one source, unstudied (L1/L2 were never
    # evaluated on real data), and 15-min means of V*I can break it during a real load change: support only (ADR-6)
    bad = c.PhysicsCheckV1(check_id="s_equals_vi", supported=True, passed=False)
    out = apply_physics_evidence(H_V, [bad], "E92", ["v"])
    assert all(h.status != "eliminated" for h in out)
    assert status(out, "sensor_bias") == "supported" and status(out, "grid_voltage_event") != "eliminated"
    assert count_independent_sources([rec("meter:H12")], suspect_meter="meter:H12") == 0   # never vouches for itself


def test_a_voltage_law_never_rules_out_a_power_meter_fault_on_a_two_channel_verdict():
    # review 2026-11-11: eliminations matched the cause kind only; L6 verified (a voltage law) cleared sensor_bias:p
    hyps = from_strings(default_hypotheses(["v", "p"], per_phase=False))
    r = result("L6_branch_kvl", "verified", ["meter:H12", "meter:J1"])
    out = update_hypotheses(hyps, r, "meter:H12", ["v", "p"])
    by = {(h.kind, h.channel): h.status for h in out}
    assert by[("sensor_bias", "v")] != "eliminated"           # v3 study (law_power_v3 / check_power_v3, 2026-11-25): 8 voltage-bias windows (< 18)
    assert by[("sensor_bias", "p")] != "eliminated" and by[("sensor_drift", "p")] != "eliminated"


def test_unsupported_relation_never_eliminates():
    derived = c.PhysicsCheckV1(check_id="energy_counter", supported=False, note="derived channel")
    assert apply_physics_evidence(H_V, [derived], "E92", ["v"]) == H_V


def test_every_elimination_cites_a_contradicting_evidence():
    out = H_P
    for r in [result("feeder_power_balance", "balance_broken", ["meter:H1", "meter:TR1-M"]),
              result("frozen_run", "not_frozen", ["meter:H12"], eid="E95")]:
        out = update_hypotheses(out, r, "meter:H12", ["p"])
    assert all(h.contradicting_evidence_ids for h in out if h.status == "eliminated")


# ---- independent sources ----
def test_five_residuals_from_one_meter_are_one_source():
    assert count_independent_sources([rec("meter:H11", "window:W44", eid=f"E{i}") for i in range(5)],
                                     suspect_meter="meter:H12") == 1


def test_windows_simulations_and_cases_are_not_sources():
    assert count_independent_sources([rec("window:W44"), rec("sim:fit"), rec("case:C09")], suspect_meter="meter:H12") == 0


def test_meters_behind_same_gateway_are_one_source():
    assert count_independent_sources([rec("meter:H1", "gateway:G1"), rec("meter:H2", "gateway:G1")],
                                     suspect_meter="meter:H12") == 1
    # a neighbour behind the suspect's own gateway is not independent of it
    assert count_independent_sources([rec("meter:H12", "gateway:G1"), rec("meter:H2", "gateway:G1")],
                                     suspect_meter="meter:H12") == 0


def test_distinct_meters_count_separately():
    assert count_independent_sources([rec("meter:H12"), rec("meter:H11", "meter:H13")], suspect_meter="meter:H12") == 2


def test_open_families_ignores_eliminated():
    r = result("neighbour_voltage_consistency", "neighbours_normal", ["meter:H11", "meter:H13"])
    out = update_hypotheses(H_V, r, "meter:H12", ["v"])
    assert open_families(out) == {"measurement", "grid"}  # service_connection_fault is still open


def test_falsification_stays_a_candidate_on_power_channels_whatever_the_detector_names():
    out = ensure_rival_families(["sensor_bias:p"], ["p"], per_phase=False)
    assert "falsified_reporting:p" in out
    assert "falsified_reporting:v" not in ensure_rival_families(["sensor_bias:v"], ["v"], per_phase=False)


def test_balance_ok_cannot_rule_out_zero_mean_noise():
    # noise averages out in a feeder sum, so a consistent balance says nothing about it; only noise_level can decide
    r = result("feeder_power_balance", "balance_ok", ["meter:H1", "meter:TR1-M"])
    out = update_hypotheses(H_P, r, "meter:H12", ["p"])
    assert status(out, "sensor_noise") != "eliminated"
    assert status(out, "sensor_bias") != "eliminated"     # nor a small bias (measured)
