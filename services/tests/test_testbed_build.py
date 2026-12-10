"""The jury testbed generator (data/testbed.py, run by detector/training/scripts/16_build_testbed.py): deterministic,
only held-out data with its history, eight scenarios with a truth key, and a public catalogue that leaks none of it."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energymind_services.data import testbed as tb

SERVICES = Path(__file__).resolve().parents[1]
V4 = SERVICES / "data" / "v4"
ML = Path(__import__("os").environ.get("EM_V4_DATASET", "")) / "02_injected" / "events.csv"
TZ = "Africa/Tunis"
STEP = pd.Timedelta(minutes=15)
needs_v4 = pytest.mark.skipif(not (V4 / "house_inventory.csv").exists(),
                              reason="the v4 dataset is not laid out in services/data/v4 (energymind_services.data.v4_setup)")


@pytest.fixture(scope="module")
def bed():
    return tb.build(V4, ml_events=ML if ML.exists() else None)


# ------------------------------------------------------------------------------------------ determinism
@needs_v4
def test_the_same_inputs_and_seed_give_the_same_manifest_hash(bed):
    again = tb.build(V4, ml_events=ML if ML.exists() else None)
    assert again.manifest["content_hash"] == bed.manifest["content_hash"]
    pd.testing.assert_frame_equal(again.readings, bed.readings)


@needs_v4
def test_another_seed_changes_the_hash_because_the_injection_depends_on_it(bed):
    other = tb.build(V4, ml_events=ML if ML.exists() else None, seed=bed.manifest["seed"] + 1)
    assert other.manifest["content_hash"] != bed.manifest["content_hash"]
    assert other.manifest["catalogue"] == bed.manifest["catalogue"]          # the choice of scenarios does not


@needs_v4
def test_the_scenarios_are_the_same_without_the_ml_owners_difficulty_file(bed):
    """The fallback (amplitude read from the event parameters) must pick what the measured difficulty picks."""
    without = tb.build(V4, ml_events=None)
    pick = lambda b: {s["id"]: (s["event_ids"], s["houses"]) for s in b.scenarios}          # noqa: E731
    assert pick(without) == pick(bed)


# ------------------------------------------------------------------------ held-out blocks plus their history
@needs_v4
def test_only_the_test_blocks_and_their_28_days_of_history_are_held(bed):
    cal = pd.read_csv(V4 / "2_labels" / "split_calendar.csv", parse_dates=["start", "end"])
    blocks = cal[cal["split"] == "test"]
    assert sorted(blocks["block"]) == [3, 9, 16, 22]
    ts = pd.DatetimeIndex(bed.readings["ts"].dt.tz_localize(None))
    allowed = np.zeros(len(ts), bool)
    for r in blocks.itertuples():
        allowed |= (ts >= r.start - pd.Timedelta(days=28)) & (ts <= r.end)
    assert allowed.all()
    per_house = bed.readings.groupby("house_id").size()
    assert (per_house == 4 * (28 + 14) * 96).all() and len(per_house) == 13
    assert bed.manifest["rows"] == len(bed.readings) and bed.manifest["history_days"] == 28


@needs_v4
def test_every_scenario_window_is_inside_a_test_block_with_28_days_of_history_before_it(bed):
    cal = pd.read_csv(V4 / "2_labels" / "split_calendar.csv", parse_dates=["start", "end"])
    blocks = cal[cal["split"] == "test"]
    assert [s["id"] for s in bed.scenarios] == [f"S{i}" for i in range(1, 9)]
    for s in bed.scenarios:
        a, b = (pd.Timestamp(s["window"][k]).tz_localize(None) for k in ("start", "end"))
        inside = [r for r in blocks.itertuples() if r.start <= a and b <= r.end + STEP]
        assert inside, f"{s['id']} window {a}..{b} is not inside a test block"
        blk = inside[0]
        assert pd.Timestamp(s["stream_start"]).tz_localize(None) >= blk.start
        for h in s["houses"] or bed.manifest["houses"]:
            rows = bed.readings[(bed.readings["house_id"] == h)]
            before = rows[(rows["ts"].dt.tz_localize(None) < a) & (rows["ts"].dt.tz_localize(None) >= blk.start - pd.Timedelta(days=28))]
            assert len(before) >= 28 * 96, f"{s['id']}/{h}: only {len(before)} steps of history"
        assert (a - blk.start) >= pd.Timedelta(0)


@needs_v4
def test_the_manifest_segments_are_the_four_blocks(bed):
    segs = bed.manifest["segments"]
    assert [s["block"] for s in segs] == [3, 9, 16, 22]
    for s in segs:
        assert pd.Timestamp(s["test_from"]) - pd.Timestamp(s["from"]) == pd.Timedelta(days=28)


def _removed_mask(index: pd.DatetimeIndex, house: str, bed) -> np.ndarray:
    """Rows of `house` (naive local time) that fall in a window of a removed background fault."""
    ev = pd.read_csv(V4 / "2_labels" / "anomaly_events.csv", parse_dates=["start", "end"])
    gone = ev[ev["event_id"].isin(bed.manifest["cleaned_events"]["removed_event_ids"])]
    m = np.zeros(len(index), bool)
    for r in gone.itertuples():
        if house in r.houses.split(";"):
            m |= (index >= r.start) & (index < r.end)
    return m


@needs_v4
def test_the_rows_are_the_v4_rows_except_inside_a_removed_fault_or_the_injected_window(bed):
    for h in ("house_06", "house_01"):
        sel = bed.readings["house_id"] == h
        mine = bed.readings[sel].set_index(bed.readings["ts"].dt.tz_localize(None)[sel])
        csv = pd.read_csv(V4 / "1_data_with_anomalies" / "houses" / f"{h}.csv", parse_dates=["timestamp"]).set_index("timestamp")
        cols = [c for c in csv.columns if c in mine.columns]
        keep = ~_removed_mask(mine.index, h, bed)
        pd.testing.assert_frame_equal(mine.loc[keep, cols], csv.loc[mine.index[keep], cols], check_freq=False, check_dtype=False)


# ------------------------------------------------------------------------------------- the scenarios
@needs_v4
def test_tiers_and_what_each_scenario_carries(bed):
    assert {s["id"]: s["tier"] for s in bed.scenarios} == {"S1": "easy", "S2": "easy", "S3": "medium", "S4": "medium",
                                                           "S5": "medium", "S6": "hard", "S7": "hard", "S8": "hard"}
    for s in bed.scenarios:
        assert s["title"] and s["description"] and s["window"]["start"] < s["window"]["end"]
        assert s["expected_family"] in {tb.PHYSICAL, tb.MEASUREMENT, tb.NORMAL} and s["expected_cause"]
        assert s["expected_action_ids"] and set(s["expected_action_ids"]) <= tb.ACTION_IDS
        assert s["value_drivers"]["evidence"] and s["event_ids"]
    by = {s["id"]: s for s in bed.scenarios}
    assert by["S4"]["house"] is None and by["S4"]["houses"] == []                       # feeder-wide
    assert by["S2"]["houses"][0] in {"house_02", "house_04", "house_09", "house_11"}        # a PV house
    assert not set(by["S1"]["houses"]) & {"house_02", "house_04", "house_09", "house_11"}   # grid-only houses
    assert len(by["S1"]["houses"]) >= 2
    assert by["S3"]["value_drivers"]["duration_h"] >= 24


@needs_v4
def test_value_drivers_name_the_evidence_and_carry_no_money(bed):
    money = re.compile(r"eur|usd|tnd|dinar|dollar|price|cost|currency|revenue|saving|\$|€", re.I)
    for s in bed.scenarios:
        blob = json.dumps(s["value_drivers"])
        assert not money.search(blob), f"{s['id']}: {blob}"
    by = {s["id"]: s["value_drivers"] for s in bed.scenarios}
    assert {"affected_houses", "duration_h"} <= set(by["S1"]["evidence"]) and by["S1"]["affected_houses"]
    assert "kwh_gap" in by["S3"]["evidence"] and by["S3"]["kwh_gap"] > 0
    assert "overload_hours" in by["S4"]["evidence"] and by["S4"]["overload_hours"] > 0
    assert "truck_roll_avoided" in by["S6"]["evidence"] and by["S6"]["truck_roll_avoided"] >= 1


@needs_v4
def test_houses_are_labelled_by_the_hardest_scenario_they_host_and_the_rest_are_controls(bed):
    h = bed.houses.set_index("house_id")
    rank = {t: i for i, t in enumerate(tb.TIERS)}
    for house, row in h.iterrows():
        hosted = [s for s in bed.scenarios if house in s["houses"]]
        if not hosted:
            assert row["tier"] == "control" and not isinstance(row["primary_scenario"], str)
        else:
            hardest = max(hosted, key=lambda s: rank[s["tier"]])
            assert row["tier"] == hardest["tier"] and row["primary_scenario"] == hardest["id"]
    assert set(h["tier"]) == {"easy", "medium", "hard", "control"} and set(h["type"]) == {"A", "B"}
    assert h.loc["house_02", "type"] == "A" and h.loc["house_01", "type"] == "B"


@needs_v4
def test_every_event_of_a_scenario_is_in_the_truth_and_the_injection_is_marked(bed):
    ev = bed.events
    for s in bed.scenarios:
        got = set(ev[ev["scenario_id"] == s["id"]]["event_id"])
        assert got == set(s["event_ids"]), s["id"]
    inj = ev[ev["injected"]]
    assert set(inj["scenario_id"]) == {"S8"} and set(inj["label"]) == {"falsified_replay"}
    s8 = next(s for s in bed.scenarios if s["id"] == "S8")
    hol = ev[(ev["scenario_id"] == "S8") & (ev["kind"] == "hard_negative")].iloc[0]
    assert hol["house_id"] == inj.iloc[0]["house_id"] and hol["start_ts"] <= inj.iloc[0]["start_ts"] < hol["end_ts"]
    assert inj.iloc[0]["end_ts"] <= hol["end_ts"] and s8["houses"] == [inj.iloc[0]["house_id"]]
    assert {"fault", "hard_negative"} == set(ev["kind"]) and ev["in_history"].any() and (~ev["in_history"]).any()
    assert (ev["scenario_id"].isna()).any()                                          # v4 background events stay marked


@needs_v4
def test_the_replay_is_injected_into_a_copy_the_check_meter_is_untouched_and_v4_is_unchanged(bed):
    inj = bed.events[bed.events["injected"]].iloc[0]
    h = inj["house_id"]
    mine = bed.readings[bed.readings["house_id"] == h].set_index("ts")
    csv = pd.read_csv(V4 / "1_data_with_anomalies" / "houses" / f"{h}.csv", parse_dates=["timestamp"]).set_index("timestamp")
    ref = pd.read_csv(V4 / "references" / f"{h}.csv", parse_dates=["timestamp"]).set_index("timestamp")
    csv.index = csv.index.tz_localize(TZ)
    ref.index = ref.index.tz_localize(TZ)
    win = mine.loc[inj["start_ts"]:inj["end_ts"] - STEP]
    assert len(win) == 96 and not np.allclose(win["P_TOT"], csv.loc[win.index, "P_TOT"])
    np.testing.assert_allclose(win["check_meter_energy_kwh"], ref.loc[win.index, "check_meter_energy_kwh"])
    lag = mine["P_TOT"].shift(672)           # the replay re-sends what was recorded 7 days before, within the chain noise
    assert np.corrcoef(win["P_TOT"], lag.loc[win.index])[0, 1] > 0.99
    outside = mine.index.difference(win.index)
    outside = outside[~_removed_mask(outside.tz_localize(None), h, bed)]          # a removed fault's rows are the clean file's
    np.testing.assert_allclose(mine.loc[outside, "P_TOT"].fillna(-1), csv.loc[outside, "P_TOT"].fillna(-1))


# --------------------------------------------------------------------- one scenario a week: spacing and background
@needs_v4
def test_no_two_scenario_windows_start_closer_than_the_spacing_rule(bed):
    starts = sorted(pd.Timestamp(s["window"]["start"]) for s in bed.scenarios)
    assert min(b - a for a, b in zip(starts, starts[1:])) >= tb.MIN_SCENARIO_GAP
    assert bed.manifest["rate"]["scenarios_per_week"] == 1.0 and bed.manifest["rate"]["test_weeks"] == 8.0
    assert bed.manifest["rate"]["min_gap_achieved_days"] * pd.Timedelta(days=1) >= tb.MIN_SCENARIO_GAP


def _cand(start: str, eid: int) -> dict:
    return {"events": [eid], "house": "h", "houses": ["h"], "start": pd.Timestamp(start)}


def test_the_spacing_rule_takes_the_next_best_candidate_that_fits_and_backtracks():
    day = lambda d: f"2018-08-{d:02d}"                                                       # noqa: E731
    got = tb._place({"S1": [_cand(day(10), 1)], "S2": [_cand(day(11), 2), _cand(day(20), 3)]})
    assert got["S2"]["events"] == [3]                                    # the best S2 is 1 day from S1: the next best fits
    # greedy would take S1's best (day 10) and S2's day 20, leaving S3 (day 21) no room; back-tracking moves S1 off its best
    got = tb._place({"S1": [_cand(day(10), 1), _cand(day(1), 4)], "S2": [_cand(day(20), 3)], "S3": [_cand(day(14), 5), _cand(day(25), 6)]})
    starts = sorted(c["start"] for c in got.values())
    assert min(b - a for a, b in zip(starts, starts[1:])) >= tb.MIN_SCENARIO_GAP and len(got) == 3


def test_a_scenario_that_cannot_be_placed_raises_instead_of_being_dropped():
    with pytest.raises(tb.BedError, match="apart"):
        tb._place({"S1": [_cand("2018-08-10", 1)], "S2": [_cand("2018-08-11", 2)]})


@needs_v4
def test_no_background_fault_stays_in_the_truth_unless_it_is_marked_kept(bed):
    f = bed.events[(bed.events["kind"] == "fault") & bed.events["scenario_id"].isna()]
    kept = f["params"].apply(lambda s: json.loads(s).get("testbed_kept"))
    assert len(f) and kept.notna().all(), "a background fault the clean folder removed is still in the truth"
    assert set(kept) <= {tb.KEPT_UNCLEAN, tb.KEPT_OVERLAP, tb.KEPT_SCENARIO}
    gone = set(bed.manifest["cleaned_events"]["removed_event_ids"])
    assert gone and not gone & set(bed.events["event_id"])                      # removed means absent from the truth
    c = bed.manifest["cleaned_events"]
    assert sum(c["kept_event_house_pairs"].values()) == len(f)                   # the manifest counts what the truth holds
    assert set(c["kept_event_ids"]) == set(f["event_id"])
    assert (bed.events["kind"] == "hard_negative").any()                         # normal life stays


@needs_v4
def test_every_fault_with_a_span_of_its_own_in_unclean_windows_is_kept_never_removed(bed):
    own = set(pd.read_csv(V4 / "3_clean_data_without_anomalies" / "unclean_windows.csv")["event_id"])
    assert not own & set(bed.manifest["cleaned_events"]["removed_event_ids"])
    f = bed.events[(bed.events["kind"] == "fault") & bed.events["event_id"].isin(own) & bed.events["scenario_id"].isna()]
    assert len(f) and (f["params"].apply(lambda s: json.loads(s)["testbed_kept"]) == tb.KEPT_UNCLEAN).all()


@needs_v4
def test_the_replaced_rows_are_the_clean_files_rows_and_the_grid_is_available(bed):
    ev = pd.read_csv(V4 / "2_labels" / "anomaly_events.csv", parse_dates=["start", "end"])
    gone = ev[ev["event_id"].isin(bed.manifest["cleaned_events"]["removed_event_ids"])]
    assert len(gone) > 20
    checked = 0
    for r in gone.itertuples():
        for h in r.houses.split(";"):
            clean = pd.read_csv(V4 / "3_clean_data_without_anomalies" / "houses" / f"{h}.csv", parse_dates=["timestamp"]).set_index("timestamp")
            sel = bed.readings["house_id"] == h
            mine = bed.readings[sel].set_index(bed.readings["ts"].dt.tz_localize(None)[sel])
            w = mine.loc[(mine.index >= r.start) & (mine.index < r.end)]
            if not len(w):
                continue
            held = pd.read_csv(V4 / "1_data_with_anomalies" / "houses" / f"{h}.csv", nrows=1).columns   # only what both files hold
            cols = [c for c in clean.columns if c in held and c not in tb.REFERENCE_COLUMNS]
            pd.testing.assert_frame_equal(w[cols], clean.loc[w.index, cols], check_freq=False, check_dtype=False)
            if "grid_available" in w:
                assert (w["grid_available"] == 1).all()
            checked += 1
    assert checked > 20


@needs_v4
def test_every_scenario_window_is_exactly_what_v4_recorded_apart_from_the_s8_replay(bed):
    for s in bed.scenarios:
        a, b = (pd.Timestamp(s["window"][k]).tz_localize(None) for k in ("start", "end"))
        for h in s["houses"] or bed.manifest["houses"]:
            sel = bed.readings["house_id"] == h
            mine = bed.readings[sel].set_index(bed.readings["ts"].dt.tz_localize(None)[sel])
            csv = pd.read_csv(V4 / "1_data_with_anomalies" / "houses" / f"{h}.csv", parse_dates=["timestamp"]).set_index("timestamp")
            w = mine.loc[(mine.index >= a) & (mine.index < b)]
            if s["id"] == "S8":
                inj = bed.events[bed.events["injected"]].iloc[0]
                w = w.loc[w.index < inj["start_ts"].tz_localize(None)]
            cols = [c for c in csv.columns if c in w.columns]
            pd.testing.assert_frame_equal(w[cols], csv.loc[w.index, cols], check_freq=False, check_dtype=False), s["id"]


@needs_v4
def test_the_manifest_reports_the_boundary_jumps_and_the_cleaning(bed):
    c = bed.manifest["cleaned_events"]
    assert c["source"] == "3_clean_data_without_anomalies" and c["removed_event_ids"] and c["kept_event_ids"]
    jump = c["boundary_jump"]["P_TOT"]
    assert jump["edges"] > 20 and jump["edge_step_median"] < 5 * jump["natural_step_median"]
    assert 0 < c["boundary_jump"]["U_1"]["edge_step_max"] < 0.05                 # a voltage step of a few percent at most


# ------------------------------------------------------------------------------ the public catalogue
@needs_v4
def test_the_public_catalogue_carries_no_truth_field(bed):
    cat = bed.public_catalogue()
    assert [c["id"] for c in cat] == [f"S{i}" for i in range(1, 9)]
    for c in cat:
        assert set(c) == {*tb.PUBLIC_KEYS, "stream_start"}
        assert not (set(c) & tb.TRUTH_KEYS)
    assert bed.manifest["catalogue"] == cat
    blob = json.dumps(bed.manifest["catalogue"])
    for key in ("expected_family", "expected_cause", "expected_action_ids", "window", "value_drivers", "event_ids"):
        assert f'"{key}"' not in blob
    for action in tb.ACTION_IDS:
        assert action not in blob
    labels = set(pd.read_csv(V4 / "2_labels" / "anomaly_types.csv")["anomaly"]) | {"sensor_fault", "hard_negative"}
    text = " ".join((c["title"] + " " + c["description"]).lower() for c in cat)
    assert not [w for w in labels if w in text or w.replace("_", " ") in text], "a description names the answer"


def test_public_catalogue_is_a_whitelist_a_new_scenario_key_cannot_leak():
    sc = [{"id": "S9", "tier": "easy", "house": "h", "title": "t", "description": "d", "stream_start": "x",
           "expected_family": "physical_event", "window": {}, "future_secret_key": 1}]
    out = tb.public_catalogue(sc)
    assert out == [{"id": "S9", "tier": "easy", "house": "h", "title": "t", "description": "d", "stream_start": "x"}]


# --------------------------------------------------------------------------------- replay_rows (no v4 needed)
def _frame(n=1500):
    idx = pd.date_range("2018-01-01", periods=n, freq="15min")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.normal(100, 10, n) for c in tb.METER_CHANNELS}, index=idx)
    df["check_meter_energy_kwh"] = rng.random(n)
    return df


def test_replay_resends_the_recorded_channels_and_touches_nothing_else():
    f = _frame()
    a, b = f.index[900], f.index[996]
    out = tb.replay_rows(f, a, b, lag_steps=672, scale=1.0, chain_noise=0.0, seed=1)
    w = out.loc[a:b - STEP]
    np.testing.assert_allclose(w[list(tb.METER_CHANNELS)].to_numpy(), f.loc[w.index - 672 * STEP, list(tb.METER_CHANNELS)].to_numpy())
    pd.testing.assert_series_equal(out["check_meter_energy_kwh"], f["check_meter_energy_kwh"])
    pd.testing.assert_frame_equal(out.drop(index=w.index), f.drop(index=w.index))
    assert out is not f and not np.allclose(f.loc[w.index, "P_TOT"], out.loc[w.index, "P_TOT"])      # a copy


def test_replay_scales_current_and_power_not_voltage_or_power_factor_and_is_seeded():
    f = _frame()
    a, b = f.index[900], f.index[960]
    x = tb.replay_rows(f, a, b, lag_steps=96, scale=1.1, chain_noise=0.01, seed=7)
    y = tb.replay_rows(f, a, b, lag_steps=96, scale=1.1, chain_noise=0.01, seed=7)
    z = tb.replay_rows(f, a, b, lag_steps=96, scale=1.1, chain_noise=0.01, seed=8)
    pd.testing.assert_frame_equal(x, y)
    assert not x.equals(z)
    w = x.loc[a:b - STEP]
    src = f.loc[w.index - 96 * STEP]
    np.testing.assert_allclose(w["U_1"].to_numpy(), src["U_1"].to_numpy())
    np.testing.assert_allclose(w["PF_TOT"].to_numpy(), src["PF_TOT"].to_numpy())
    ratio = w["P_TOT"].to_numpy() / src["P_TOT"].to_numpy()
    assert 1.0 < ratio.mean() < 1.2


def test_replay_needs_its_source_rows():
    f = _frame(300)
    with pytest.raises(tb.BedError, match="before"):
        tb.replay_rows(f, f.index[100], f.index[150], lag_steps=672, scale=1.0, chain_noise=0.0, seed=1)
    with pytest.raises(tb.BedError, match="no rows"):
        tb.replay_rows(f, f.index[-1] + STEP, f.index[-1] + 5 * STEP, lag_steps=96, scale=1.0, chain_noise=0.0, seed=1)


def test_segments_refuse_overlapping_history():
    cal = pd.DataFrame({"block": [1, 2], "start": pd.to_datetime(["2018-01-01", "2018-01-20"]),
                        "end": pd.to_datetime(["2018-01-14 23:45", "2018-02-02 23:45"])})
    with pytest.raises(tb.BedError, match="overlaps"):
        tb.segments(cal)


def test_meter_channels_are_injects_own(monkeypatch):
    """16_build_testbed.py asserts this against inject_lib at build time; here against its published list, from source."""
    src = (SERVICES.parent / "detector" / "training" / "scripts" / "inject_lib.py").read_text(encoding="utf-8")
    common = (SERVICES.parent / "detector" / "training" / "scripts" / "common.py").read_text(encoding="utf-8")
    assert "METER_CH = (" in common and '[f"U_{k}" for k in PH] + [f"I_{k}" for k in PH]' in common
    assert 'src[t] = src[s - 96 + (i % 96)]' in src            # the replay semantic this module mirrors
    assert len(tb.METER_CHANNELS) == 22 and tb.METER_CHANNELS[-4:] == ("P_TOT", "Q_TOT", "S_TOT", "PF_TOT")


# ------------------------------------------------------------------------- the planned-maintenance calendar
def _calendar_builder():
    import importlib.util
    path = SERVICES / "scripts" / "build_maintenance_calendar.py"
    spec = importlib.util.spec_from_file_location("build_maintenance_calendar", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def test_the_calendar_holds_only_planned_comms_maintenance(tmp_path):
    mod, _ = _calendar_builder()
    hn = tmp_path / "hard_negatives.csv"
    pd.DataFrame({"event_id": [600, 601], "label": ["hn_comms_maintenance", "hn_cloud_passage"],
                  "houses": ["house_02;house_05", "house_03"],
                  "start": ["2018-02-13 10:00:00", "2018-02-14 12:00:00"],
                  "end": ["2018-02-13 12:00:00", "2018-02-14 13:00:00"]}).to_csv(hn, index=False)
    cal = mod.build(hn)
    assert list(cal.columns) == ["ref", "house_id", "start", "end", "kind"]
    assert len(cal) == 2 and (cal["kind"] == "comms").all()
    assert sorted(cal["house_id"]) == ["house_02", "house_05"] and cal["ref"].nunique() == 1


def test_the_calendar_never_reads_fault_labels():
    _, path = _calendar_builder()
    text = path.read_text(encoding="utf-8")
    assert "anomaly_events" not in text and "testbed_truth" not in text


def test_overlap_is_computed_in_the_grid_time_zone():
    from types import SimpleNamespace
    from energymind_services.data.feeder_data import FeederData
    cal = pd.DataFrame({"ref": ["WO-1"], "house_id": ["house_02"], "start": [pd.Timestamp("2018-02-13 10:00")],
                        "end": [pd.Timestamp("2018-02-13 12:00")], "kind": ["comms"]})
    site = SimpleNamespace(calendar=cal, tz=TZ)
    at = pd.Timestamp("2018-02-13 11:00", tz=TZ)
    hit = FeederData.maintenance(site, "house_02", at, at + STEP)
    assert len(hit) == 1 and hit[0]["ref"] == "WO-1" and hit[0]["kind"] == "comms"
    assert FeederData.maintenance(site, "house_05", at, at + STEP) == []
    later = pd.Timestamp("2018-02-13 12:15", tz=TZ)
    assert FeederData.maintenance(site, "house_02", later, later + STEP) == []
    utc = at.tz_convert("UTC")                     # the same instant asked in UTC: still inside the window
    assert len(FeederData.maintenance(site, "house_02", utc, utc + STEP)) == 1
