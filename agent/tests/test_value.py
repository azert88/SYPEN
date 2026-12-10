"""The value models (coordination/value.py): computed only from evidence the case holds, never a made-up number."""
from __future__ import annotations

import inspect
from datetime import timedelta

import pytest

import energymind_contracts as c
from energymind_agent.coordination import value as V

from helpers import NOW

CFG = V.load_value_config()
LAW_EID = "E-LAW"
FP_EID = "E-FP-INC-1-v1"


def law(law_id, status, observed, note="", lo=0.0, hi=1.0, unit="1"):
    return c.LawResult(law_id=law_id, status=status, meters=["meter:H12"], check=c.PhysicsCheckV1(
        check_id=law_id, supported=True, passed=(status == "verified"), observed=observed, expected_lo=lo,
        expected_hi=hi, unit=unit, note=note))


def check(check_id, outcome, observed, eid):
    return c.CheckResult(request_check_id=check_id, evidence_id=eid, outcome=outcome, source_lineage=["meter:H12"],
                         duration_ms=1, check=c.PhysicsCheckV1(check_id=check_id, supported=True, passed=True,
                                                               observed=observed, expected_lo=-1, expected_hi=1))


def facts(**over):
    base = dict(node_id="H12", window_start=NOW - timedelta(minutes=60), window_end=NOW, step_minutes=15,
                law_evidence_id=LAW_EID, live_causes=frozenset({"outage"}), supported_causes=frozenset({"outage"}),
                cause_evidence={"outage": ["E-SYM"]}, label="physical_event",
                notes={FP_EID: {"kind": "feeder_check", "produced_by": "footprint",
                                "summary": {"outcome": "footprint_several", "alarming": 6, "members": 12}}})
    base.update(over)
    return V.Facts(**base)


def driver(res, name):
    return next(d for d in res["drivers"] if d["name"] == name)


# ---------------------------------------------------------------- outage
def test_outage_is_customers_times_the_minutes_observed():
    res = V.outage_customer_minutes(facts(), CFG)
    assert res["computable"] and res["unit"] == "customer_minutes"
    assert res["figures"]["affected_customers"] == 6 and res["figures"]["steps_observed"] == 4
    assert res["amount"] == 6 * 4 * 15 == 360
    assert driver(res, "alarming_houses") == {"name": "alarming_houses", "value": 6.0, "evidence_id": FP_EID,
                                              "source": "evidence"}
    assert res["assumptions"] == ["customer_minute_weight_tnd"]            # the dinar equivalent says what it rests on
    assert res["tnd_equivalent"] == pytest.approx(360 * CFG.p("customer_minute_weight_tnd"))
    assert "restoration_not_estimated" in res["notes"]          # an ETA is never invented


def test_outage_without_the_footprint_is_not_computable_and_carries_no_number():
    res = V.outage_customer_minutes(facts(notes={}), CFG)
    assert res == {"value_model": "outage_customer_minutes", "computable": False, "reason": "no_footprint",
                   "reason_args": res["reason_args"]}
    assert "amount" not in res


def test_outage_that_the_evidence_does_not_support_is_not_computable():
    res = V.outage_customer_minutes(facts(supported_causes=frozenset(), live_causes=frozenset({"outage"})), CFG)
    assert not res["computable"] and res["reason"] == "outage_not_supported"


def test_a_longer_observation_is_worth_proportionally_more():
    short, long = (V.outage_customer_minutes(facts(window_start=NOW - timedelta(minutes=m)), CFG)["amount"]
                   for m in (30, 120))
    assert long == short * 4


# ---------------------------------------------------------------- billing and meter faults
BALANCE = "(boundary - sum of zone meters) / boundary |p|, p: 12000 vs 11000"


def test_billing_gap_from_the_zone_balance_residual_priced_at_the_tariff():
    f = facts(laws=(law("L4_zone_balance_p", "violated", 0.08, note=BALANCE),))
    res = V.billing_gap_tnd(f, CFG)
    assert res["computable"] and res["unit"] == "TND"
    kwh = (12000 - 11000) * 1.0 / 1000                           # 1000 W over the 60 minutes observed
    assert res["figures"]["kwh_gap"] == pytest.approx(kwh)
    assert res["amount"] == pytest.approx(kwh * CFG.p("tariff_tnd_per_kwh"))
    assert res["assumptions"] == ["tariff_tnd_per_kwh"]
    assert driver(res, "boundary_w")["evidence_id"] == LAW_EID and driver(res, "zone_meters_w")["value"] == 11000


def test_billing_gap_from_the_second_meter_needs_both_the_gap_and_the_load_level():
    both = (check("check_meter_agreement", "meters_disagree", 0.2, "E-CM"), check("load_context", "outside_known_pattern", 500.0, "E-LC"))
    res = V.billing_gap_tnd(facts(results=both), CFG)
    assert res["computable"] and res["figures"]["gap_w"] == pytest.approx(100.0)
    assert {d["evidence_id"] for d in res["drivers"] if d["source"] == "evidence"} == {"E-CM", "E-LC"}
    for half in both:
        assert not V.billing_gap_tnd(facts(results=(half,)), CFG)["computable"]


def test_billing_gap_with_neither_source_is_not_computable():
    res = V.billing_gap_tnd(facts(laws=(law("L4_zone_balance_p", "verified", 0.01, note=BALANCE),)), CFG)
    assert not res["computable"] and res["reason"] == "no_energy_gap"        # a verified balance holds no gap


def test_a_balance_note_without_the_two_medians_is_not_read_as_a_gap():
    res = V.billing_gap_tnd(facts(laws=(law("L4_zone_balance_p", "violated", 0.08, note="residual too wide"),)), CFG)
    assert not res["computable"]


def test_meter_misbilling_is_kwh_with_a_dinar_equivalent_for_ranking_only():
    both = (check("check_meter_agreement", "meters_disagree", 0.5, "E-CM"), check("load_context", "within_known_pattern", 800.0, "E-LC"))
    res = V.meter_misbilling_kwh(facts(results=both), CFG)
    assert res["unit"] == "kWh" and res["amount"] == pytest.approx(400 * 1.0 / 1000)
    assert res["tnd_equivalent"] == pytest.approx(res["amount"] * CFG.p("tariff_tnd_per_kwh"))
    assert "not_extrapolated" in res["notes"]


# ---------------------------------------------------------------- overload
def test_overload_gives_the_peak_and_omits_what_it_cannot_know():
    res = V.overload_exposure(facts(laws=(law("L12_thermal_loading", "violated", 1.23),)), CFG)
    assert res["computable"] and res["unit"] == "peak_loading_pct" and res["amount"] == pytest.approx(123.0)
    assert "tnd_equivalent" not in res and "hours_not_computed" in res["notes"] and "no_ageing_estimate" in res["notes"]
    assert not any("hours_above" in k for k in res["figures"])


def test_overload_that_was_not_violated_is_not_computable():
    assert not V.overload_exposure(facts(laws=(law("L12_thermal_loading", "verified", 0.8),)), CFG)["computable"]
    assert not V.overload_exposure(facts(), CFG)["computable"]


# ---------------------------------------------------------------- avoided truck roll
def benign(**over):
    base = dict(live_causes=frozenset({"benign_pv_ramp"}), supported_causes=frozenset({"benign_pv_ramp"}),
                cause_evidence={"benign_pv_ramp": ["E-PV"]}, label="measurement_problem")
    return facts(**{**base, **over})


def test_a_benign_event_told_from_a_fault_avoids_a_dispatch_and_says_it_is_an_assumption():
    res = V.avoided_truck_roll(benign(), CFG)
    cost = CFG.p("truck_roll_cost_tnd") + CFG.p("crew_hours_per_truck_roll") * CFG.p("crew_hour_cost_tnd")
    assert res["computable"] and res["unit"] == "truck_rolls_avoided" and res["amount"] == 1.0
    assert res["tnd_equivalent"] == pytest.approx(cost) and res["label"] == "avoided cost (assumption)"
    assert set(res["assumptions"]) == {"truck_roll_cost_tnd", "crew_hours_per_truck_roll", "crew_hour_cost_tnd"}
    assert res["evidence_ids"] == ["E-PV"]


def test_nothing_is_avoided_while_a_fault_is_still_open_or_when_no_alarm_was_raised():
    assert not V.avoided_truck_roll(benign(live_causes=frozenset({"benign_pv_ramp", "sensor_bias"})), CFG)["computable"]
    assert V.avoided_truck_roll(benign(label="normal"), CFG)["reason"] == "no_alarm"
    assert V.avoided_truck_roll(benign(cause_evidence={}), CFG)["reason"] == "not_benign"


# ---------------------------------------------------------------- the rules of the layer
def test_every_value_is_deterministic_and_lists_its_drivers_and_assumptions():
    f = facts(laws=(law("L4_zone_balance_p", "violated", 0.08, note=BALANCE), law("L12_thermal_loading", "violated", 1.2)))
    for model in V.MODELS:
        a, b = V.compute(model, f, CFG), V.compute(model, f, CFG)
        assert a == b
        if a["computable"]:
            assert a["drivers"] and set(a["assumptions"]) <= set(CFG.params)
            assert all(CFG.params[k].assumption for k in a["assumptions"])


def test_an_unknown_model_is_not_computable_never_guessed():
    assert V.compute("made_up", facts(), CFG)["computable"] is False


def test_the_value_module_never_touches_the_truth_or_the_clock_or_the_network():
    src = inspect.getsource(V)
    for word in ("injected", "ground_truth", "labels.jsonl", "datetime.now", "import requests", "httpx", "random"):
        assert word not in src, word


def test_money_parameters_are_assumptions_and_the_tariff_is_flagged_for_confirmation():
    for key in ("tariff_tnd_per_kwh", "truck_roll_cost_tnd", "crew_hour_cost_tnd", "customer_minute_weight_tnd"):
        assert CFG.params[key].assumption is True and CFG.params[key].source
    tariff = CFG.params["tariff_tnd_per_kwh"].source
    assert "PLACEHOLDER" in tariff and "STEG" in tariff and "confirm" in tariff
