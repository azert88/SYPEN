"""The weighing threshold, measured on held-out labelled events (design 2026-11-28, 5.6): the smallest threshold
whose wrong automatic closures stay within the limit, with enough closures to say so; else 1.0, with the reason."""
from __future__ import annotations

from energymind_services.benchmark.belief_calibration import calibrate, calibrate_by_cause

THRESHOLDS = [0.80, 0.85, 0.90, 0.95, 0.99]


def ev(lead, p, truth, eligible=True):
    return {"lead": lead, "p": p, "truth": truth, "eligible": eligible}


def test_the_threshold_closing_the_most_within_the_limit_is_chosen():
    events = [ev("frozen_or_dropout", 0.96, "frozen_or_dropout")] * 9 + [ev("frozen_or_dropout", 0.86, "sensor_noise")] * 2 \
        + [ev("sensor_noise", 0.91, "sensor_noise")] * 3
    out = calibrate(events, limit=0.10, thresholds=THRESHOLDS, min_closures=5)
    assert out["close_min"] == 0.90 and out["by_threshold"]["0.85"]["wrong"] == 2
    assert out["by_threshold"]["0.9"]["closed"] == 12 and out["by_threshold"]["0.9"]["wrong_share"] == 0.0


def test_no_threshold_within_the_limit_gives_one_with_the_reason():
    events = [ev("frozen_or_dropout", 0.99, "sensor_noise")] * 6 + [ev("frozen_or_dropout", 0.99, "frozen_or_dropout")] * 4
    out = calibrate(events, limit=0.10, thresholds=THRESHOLDS, min_closures=5)
    assert out["close_min"] == 1.0 and "limit" in out["reason"]


def test_too_few_closures_gives_one_with_the_reason():
    out = calibrate([ev("frozen_or_dropout", 0.99, "frozen_or_dropout")] * 3, limit=0.10, thresholds=THRESHOLDS,
                    min_closures=5)
    assert out["close_min"] == 1.0 and "too few" in out["reason"]


def test_ineligible_events_never_count_as_closures():
    events = [ev("frozen_or_dropout", 0.99, "frozen_or_dropout")] * 6 + [ev("sensor_drift", 0.99, "outage", False)] * 6
    out = calibrate(events, limit=0.10, thresholds=THRESHOLDS, min_closures=5)
    assert out["close_min"] == 0.99 and out["by_threshold"]["0.8"]["closed"] == 6       # ties: the safest


def test_thresholds_that_tie_pick_the_safest():
    # measured 2026-11-28: every eligible held-out event reached ~1.0, so all thresholds tie; take the highest
    out = calibrate([ev("frozen_or_dropout", 1.0, "frozen_or_dropout")] * 21, limit=0.10, thresholds=THRESHOLDS,
                    min_closures=5)
    assert out["close_min"] == 0.99


def test_the_causes_that_closed_are_recorded():
    events = [ev("frozen_or_dropout", 1.0, "frozen_or_dropout")] * 6 + [ev("delay_or_replay", 1.0, "delay_or_replay")] * 2
    out = calibrate(events, limit=0.10, thresholds=THRESHOLDS, min_closures=5)
    assert out["validated_causes"] == ["delay_or_replay", "frozen_or_dropout"]


def test_a_held_out_hard_negative_leaves_the_clean_cells_and_events_of_its_block_never_count():
    from energymind_services.benchmark.belief_calibration import _tables_without
    base = {"frozen_run": {"frozen": {"none:p": 5, "frozen_or_dropout": 3},
                           "not_frozen": {"none:p": 10, "none:v": 4}}}
    recs = [{"block": 3, "by_channel": {"p": {"frozen_run": "frozen"}, "v": {"frozen_run": "not_frozen"}}},
            {"block": 5, "cell": "frozen_or_dropout", "outcomes": {"frozen_run": "frozen"}},
            {"block": 3, "cell": "frozen_or_dropout", "outcomes": {"frozen_run": "frozen"}}]
    t = _tables_without(recs, 3, base)
    assert t["frozen_run"]["frozen"] == {"none:p": 4, "frozen_or_dropout": 1}
    assert t["frozen_run"]["not_frozen"] == {"none:p": 10, "none:v": 3}
    assert base["frozen_run"]["frozen"]["none:p"] == 5                 # the published tables are not touched


def test_closing_a_hard_negative_is_a_wrong_closure():
    events = [ev("frozen_or_dropout", 0.995, "frozen_or_dropout")] * 6 + [ev("frozen_or_dropout", 0.995, "no_fault")] * 2
    out = calibrate(events, limit=0.10, thresholds=THRESHOLDS, min_closures=5)
    assert out["by_threshold"]["0.99"]["wrong"] == 2 and out["close_min"] == 1.0


def test_each_cause_gets_its_own_threshold():
    ev = [{"lead": "delay_or_replay", "p": 0.99, "truth": "delay_or_replay", "eligible": True}] * 6        + [{"lead": "frozen_or_dropout", "p": 0.99, "truth": "no_fault", "eligible": True}] * 4        + [{"lead": "frozen_or_dropout", "p": 0.99, "truth": "frozen_or_dropout", "eligible": True}] * 2
    out = calibrate_by_cause(ev, limit=0.10, thresholds=[0.95, 0.99], min_closures=5)
    assert out["delay_or_replay"]["close_min"] == 0.99 and out["delay_or_replay"]["validated_causes"] == ["delay_or_replay"]
    assert out["frozen_or_dropout"]["close_min"] == 1.0


def test_a_cause_with_too_few_closures_never_closes():
    ev = [{"lead": "sensor_bias", "p": 0.99, "truth": "sensor_bias", "eligible": True}] * 4
    assert calibrate_by_cause(ev, limit=0.10, thresholds=[0.99], min_closures=5)["sensor_bias"]["close_min"] == 1.0
