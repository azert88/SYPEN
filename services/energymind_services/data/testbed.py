"""The jury testbed: the v4 houses reduced to what a jury needs to see, with a catalogue of eight scenarios (easy,
medium, hard), a truth key kept apart from the readings, and a manifest that hashes all of it.

What it covers. ONLY the v4 TEST blocks (3, 9, 16, 22: data the detector never trained on) plus the 28 days of history
before each (the checks and the detector read that much to judge a step: causality). Rows are the v4 measured rows,
untouched, except (1) where a background fault is replaced by v4's clean rows (see "The rate") and (2) where a scenario
v4 does not hold is injected into a COPY (never the clean calibration slice, which is v4's own clean folder). Every
injection is recorded in the truth.

The scenarios are CHOSEN from the v4 events by their own measured difficulty (the ML owner's `events.csv` gives each
event a difficulty, an amplitude and a signal-to-noise estimate; without that file the amplitude is read from the
event's parameters, which gives the same picks). What the jury may know (id, tier, house, a symptom-level title and
description) is the PUBLIC catalogue; what only the inspection service may know (the window, expected family and cause,
expected actions, the evidence the value is computed from) is the truth.

The rate. The v4 test blocks hold v4's TRAINING-grade event density (about 2.5 labelled events per house per day), which on
a stream turns the whole neighbourhood red. A real low-voltage feeder is not like that. Meter faults are about 1 % of a
fleet per year (Sensus, Duffner); STEG loses about 7 points of its production to illegal consumption (7,741 meter-fraud
cases found in 2015); LV transformer and cable failures cluster in summer heat and the 21:00-midnight AC peak. For 13
houses the natural rate is far below one event a week, so the testbed keeps ONE scenario a week (8 scenarios over the 8
test weeks, `rate` in the manifest): a compressed but plausible demo schedule, not a measured rate. Two rules make it so.
  * Spacing: no two scenario windows start less than MIN_SCENARIO_GAP apart (`select_scenarios`).
  * Background: every other v4 fault is removed where v4's own clean folder can remove it
    (`remove_background_faults`); hard negatives (clouds, holidays) stay, they are normal life. Where the clean folder is
    not clean (PV houses and every real grid / equipment event: the clean view there is v4's measured series, see
    unclean_windows.csv) the fault STAYS in the readings and in the truth, marked `testbed_kept`, and the manifest counts
    it (`cleaned_events`). Nothing is hidden: the truth holds exactly the events the readings still hold.

Pure pandas: nothing here touches a database. `scripts/db/load_testbed.py` loads the result, `data/sources.py`
(`PostgresSource`) serves it.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = "testbed"
SEED = 1405
STEP = pd.Timedelta(minutes=15)
HISTORY_DAYS = 28                      # the detector's MIN_HISTORY_STEPS (configs/detector_runtime.yaml history_steps)
LEAD_STEPS = 8                         # a stream started at a scenario begins this many steps (2 h) before its window
TIERS = ("easy", "medium", "hard")
INJECTED_ID0 = 10_000                  # event ids of injected events (v4's go to 999)
# No two scenario windows start closer than this. 5 days was the aim (one scenario a week); an exhaustive search over the
# v4 candidates of the eight scenarios shows no placement keeps 5 days (the best keeps 4 d 21 h 45 min: S3 on 15 Aug and
# S8 on 19 Aug), and 4.5 days has exactly one, spread over the four blocks 2 + 2 + 3 + 1.
MIN_SCENARIO_GAP = pd.Timedelta(days=4, hours=12)

# the 22 meter channels, in inject_lib's order (inject_lib.METER_CH; 16_build_testbed.py checks they agree)
PH = ("1", "2", "3")
METER_CHANNELS = tuple([f"U_{k}" for k in PH] + [f"I_{k}" for k in PH] + [f"P_{k}" for k in PH] + [f"Q_{k}" for k in PH]
                       + [f"S_{k}" for k in PH] + [f"PF_{k}" for k in PH] + ["P_TOT", "Q_TOT", "S_TOT", "PF_TOT"])
SCALED_CHANNELS = tuple(c for c in METER_CHANNELS if c[0] in "IPQS" and not c.startswith("PF"))   # not U, not PF
REFERENCE_COLUMNS = ("check_meter_energy_kwh", "irradiance_w_m2", "module_temp_c")
TEXT_COLUMNS = ("transfer_switch_status", "inverter_status")

# the actions a scenario may expect (configs/actions.yaml names them; the action logic is another workstream)
ACTION_IDS = frozenset({"dispatch_crew", "notify_customers", "billing_review", "security_check", "relief_plan",
                        "remote_meter_restart", "request_inspection", "flag_sample", "quarantine_channel",
                        "advisory_estimate", "recalibrate_meter", "none_with_reason"})
PHYSICAL, MEASUREMENT, NORMAL = "physical_event", "measurement_problem", "normal"

# What the HTTP catalogue may carry. A whitelist, so a key added to a scenario can never leak by accident.
PUBLIC_KEYS = ("id", "tier", "house", "title", "description")
# What it may never carry (the truth); the tests assert none of these appears in any public payload.
TRUTH_KEYS = frozenset({"window", "window_start", "window_end", "expected_family", "expected_cause",
                        "expected_action_ids", "expected_actions", "value_drivers", "event_ids", "labels", "label",
                        "family", "primary_scenario", "houses", "notes", "composition"})


class BedError(ValueError):
    """The v4 data cannot yield the testbed as specified: building refuses, naming what is missing."""


# ------------------------------------------------------------------------------------------------------ event tables
def read_events(v4: Path, ml_events: Path | None = None) -> pd.DataFrame:
    """Every v4 event, faults and hard negatives, one row per event: event_id, kind, label, category, houses (list),
    start, end (naive local time, end exclusive), block, split, params (dict), mimics and the ML owner's difficulty,
    snr_est and amplitude (NaN / 'unknown' where the delivery does not carry them)."""
    lab = Path(v4) / "2_labels"
    ev = pd.read_csv(lab / "anomaly_events.csv", parse_dates=["start", "end"]).assign(kind="fault", mimics="")
    hn = pd.read_csv(lab / "hard_negatives.csv", parse_dates=["start", "end"]).assign(kind="hard_negative")
    cols = ["event_id", "kind", "label", "category", "houses", "start", "end", "duration_h", "split", "block", "params",
            "mimics"]
    out = pd.concat([ev[cols], hn[cols + ["difficulty", "snr_est", "amplitude"]]], ignore_index=True)
    out["houses"] = out["houses"].astype(str).str.split(";")
    out["params"] = out["params"].apply(lambda s: json.loads(s) if isinstance(s, str) else {})
    if ml_events is not None and Path(ml_events).exists():
        ml = pd.read_csv(ml_events)[["event_id", "difficulty", "snr_est", "amplitude"]].set_index("event_id")
        for c in ("difficulty", "snr_est", "amplitude"):
            out[c] = out[c].where(out[c].notna(), out["event_id"].map(ml[c]))
    for c in ("snr_est", "amplitude"):
        if c not in out:
            out[c] = np.nan
    if "difficulty" not in out:
        out["difficulty"] = None
    out["difficulty"] = out["difficulty"].fillna("unknown")
    out["amplitude"] = [r.amplitude if pd.notna(r.amplitude) else _param_amplitude(r.label, r.params)
                        for r in out.itertuples()]
    return out.sort_values(["start", "event_id"]).reset_index(drop=True)


def _param_amplitude(label: str, p: dict) -> float:
    """The size of an event's effect from its own parameters, where the ML owner's measured amplitude is absent."""
    if label in ("falsified_under_report", "meter_bias_current"):
        return abs(1.0 - float(p.get("gain", p.get("factor", 1.0))))
    if label == "meter_drift":
        return abs(float(p.get("final_gain_error", 0.0)))
    if label == "transformer_overload":
        return abs(float(p.get("target_loading", 100.0)) - 100.0) / 100.0
    if label in ("pv_partial_shading", "hn_cloud_passage"):
        return float(p.get("loss", 0.0))
    return float("nan")


def held_out_blocks(v4: Path) -> pd.DataFrame:
    """block, start, end (the last step, inclusive) of the v4 TEST blocks, from v4's split calendar."""
    cal = pd.read_csv(Path(v4) / "2_labels" / "split_calendar.csv", parse_dates=["start", "end"])
    cal = cal[cal["split"] == "test"].sort_values("start").reset_index(drop=True)
    if cal.empty:
        raise BedError("split_calendar.csv has no test block")
    return cal[["block", "start", "end"]]


def segments(blocks: pd.DataFrame) -> list[dict]:
    """The spans the testbed holds: each test block with its 28 days of history before it (naive local time, `to`
    inclusive). The history of one block may not run into the previous block's span."""
    segs = [{"block": int(r.block), "from": r.start - pd.Timedelta(days=HISTORY_DAYS), "test_from": r.start,
             "to": r.end} for r in blocks.itertuples()]
    for a, b in zip(segs, segs[1:]):
        if b["from"] <= a["to"]:
            raise BedError(f"block {b['block']}'s history overlaps block {a['block']}")
    return segs


def _in_segments(ts: pd.Series | pd.DatetimeIndex, segs: list[dict]) -> np.ndarray:
    t = pd.DatetimeIndex(ts)
    m = np.zeros(len(t), bool)
    for s in segs:
        m |= (t >= s["from"]) & (t <= s["to"])
    return m


# ---------------------------------------------------------------------------------------------------- the readings
def read_house(v4: Path, house: str) -> pd.DataFrame:
    """One house's measured readings joined with its reference readings (check meter, roof sensor), as
    CsvPerNodeSource serves them, indexed by naive local time."""
    base = Path(v4)
    raw = pd.read_csv(base / "1_data_with_anomalies" / "houses" / f"{house}.csv", parse_dates=["timestamp"])
    ref = pd.read_csv(base / "references" / f"{house}.csv", parse_dates=["timestamp"])
    out = raw.set_index("timestamp").join(ref.set_index("timestamp"), how="left")
    return out


def replay_rows(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, *, lag_steps: int, scale: float,
                chain_noise: float, seed: int) -> pd.DataFrame:
    """A COPY of `frame` in which the meter channels of [start, end) re-send what the meter recorded `lag_steps`
    earlier (a falsified replay: inject_lib's `src[t] = src[t - lag]`), current and power channels scaled by `scale` and
    a small multiplicative chain noise; voltage and power factor are re-sent as they were. The check meter and every
    other instrument are NOT touched: they still read the truth."""
    out = frame.copy()
    rows = out.index[(out.index >= start) & (out.index < end)]
    if not len(rows):
        raise BedError(f"no rows in the replay window {start}..{end}")
    src_t = rows - lag_steps * STEP
    missing = [t for t in src_t if t not in out.index]
    if missing:
        raise BedError(f"the replay needs readings {lag_steps} steps before {start}, which the testbed lacks")
    src = frame.loc[src_t, list(METER_CHANNELS)].to_numpy(float).copy()
    rng = np.random.default_rng(seed)
    f = scale * (1.0 + rng.normal(0.0, chain_noise, len(rows)))
    scaled = [METER_CHANNELS.index(c) for c in SCALED_CHANNELS]
    src[:, scaled] = src[:, scaled] * f[:, None]
    out.loc[rows, list(METER_CHANNELS)] = src
    return out


# ------------------------------------------------------------------------------------------- scenario definitions
@dataclass
class Spec:
    """The words and expectations of one scenario; the house, the window and the evidence come from the data."""
    id: str
    tier: str
    title: str
    description: str                   # symptom level: what the jury sees, never the answer
    family: str
    cause: str
    actions: list[str]
    drivers: list[str]


SPECS = [
    Spec("S1", "easy", "Easy: two houses on one branch lose their supply",
         "Two grid-only houses on the same branch of the feeder drop to no consumption and no voltage for about an "
         "hour and a half, then come back together. Both have a second (check) meter.",
         PHYSICAL, "outage", ["dispatch_crew", "notify_customers"], ["affected_houses", "duration_h"]),
    Spec("S2", "easy", "Easy: a solar house's meter repeats the same reading",
         "The meter of a house with solar panels and a battery reports exactly the same numbers for a couple of hours "
         "in the middle of the day, while its check meter keeps moving.",
         MEASUREMENT, "frozen_or_dropout", ["remote_meter_restart"], ["remote_check_closed_alone", "truck_roll_avoided"]),
    Spec("S3", "medium", "Medium: a house reads lower than its check meter for days",
         "A grid-only house reports noticeably less consumption than its check meter, steadily, for more than a day. "
         "Nothing else on its branch is unusual.",
         MEASUREMENT, "falsified_reporting", ["billing_review", "security_check", "request_inspection"],
         ["kwh_gap", "duration_h"]),
    Spec("S4", "medium", "Medium: the feeder transformer runs hot in the evening",
         "In the evening peak the transformer's loading climbs to its limit for a few hours, with every house on the "
         "feeder drawing a little more than usual. No single house stands out.",
         PHYSICAL, "transformer_overload", ["relief_plan"], ["overload_hours", "feeder_houses"]),
    Spec("S5", "medium", "Medium: a grid-only house's readings creep away over days",
         "A grid-only house's readings drift slowly away from its check meter over several days; each step looks "
         "plausible on its own.",
         MEASUREMENT, "sensor_drift", ["recalibrate_meter", "advisory_estimate", "quarantine_channel"],
         ["meter_error_pct", "kwh_gap", "duration_h"]),
    Spec("S6", "hard", "Hard: solar output dips on several roofs, one roof stays low",
         "Solar output falls on all neighbouring solar houses for an hour in the morning (the roof sensor reads low "
         "too), while one house's output had been persistently low the day before.",
         PHYSICAL, "pv_underperformance", ["none_with_reason", "request_inspection"],
         ["truck_roll_avoided", "houses_with_cloud_dip"]),
    Spec("S7", "hard", "Hard: a house goes silent for hours",
         "A house stops reporting for several hours around noon, while its check meter shows it was consuming "
         "heavily the whole time, then it resumes.",
         NORMAL, "normal", ["none_with_reason"], ["truck_roll_avoided", "customer_notifications_avoided"]),
    Spec("S8", "hard", "Hard: a house on holiday looks lived in",
         "A house whose family is away shows the same daily pattern as the week before, while its check meter reads "
         "the low standby of an empty home.",
         MEASUREMENT, "delay_or_replay", ["security_check", "quarantine_channel", "billing_review"],
         ["kwh_gap", "duration_h"]),
]
for _s in SPECS:
    assert _s.tier in TIERS and set(_s.actions) <= ACTION_IDS, _s.id


# ----------------------------------------------------------------------------------------------------- selection
def _overlaps(a0, a1, b0, b1) -> bool:
    return a0 < b1 and b0 < a1


def _busy(ev: pd.DataFrame, house: str, start, end, pad: pd.Timedelta, skip: set[int]) -> bool:
    """True when another FAULT event touches `house` within `pad` of [start, end)."""
    hit = ev[(ev["kind"] == "fault") & ~ev["event_id"].isin(skip) & ev["houses"].apply(lambda h: house in h)]
    return bool(any(_overlaps(r.start - pad, r.end + pad, start, end) for r in hit.itertuples()))


def _ranked(df: pd.DataFrame, by: str, ascending: bool, what: str) -> list[pd.Series]:
    """Every candidate, best first (ties by event id): the spacing rule takes the first one that fits."""
    if df.empty:
        raise BedError(f"the v4 test blocks hold no event for {what}")
    return [r for _, r in df.sort_values([by, "event_id"], ascending=[ascending, True]).iterrows()]


def window_of(sid: str, rows: list) -> tuple[pd.Timestamp, pd.Timestamp]:
    """A scenario's window from its v4 event rows: S6 the shading's last 12 h up to an hour after the cloud; every other
    scenario the event itself (S8: the holiday, the replay is inside it)."""
    if sid == "S6":
        sh, cl = rows
        return sh.end - pd.Timedelta(hours=12), cl.end + pd.Timedelta(hours=1)
    return rows[0].start, rows[0].end


def _place(cands: dict[str, list[dict]]) -> dict[str, dict]:
    """The best candidate of each scenario such that no two windows START less than MIN_SCENARIO_GAP apart: scenarios in
    order, each takes its best candidate that fits, backtracking when a later scenario has none left."""
    ids, chosen = list(cands), {}

    def go(i: int) -> bool:
        if i == len(ids):
            return True
        for c in cands[ids[i]]:
            if all(abs(c["start"] - p["start"]) >= MIN_SCENARIO_GAP for p in chosen.values()):
                chosen[ids[i]] = c
                if go(i + 1):
                    return True
                del chosen[ids[i]]
        return False

    if not go(0):
        raise BedError(f"no choice of the eight scenarios keeps their windows {MIN_SCENARIO_GAP} apart "
                       f"(candidates per scenario: { {k: len(v) for k, v in cands.items()} })")
    return chosen


def select_scenarios(ev: pd.DataFrame, type_a: set[str], blocks: list[int]) -> dict[str, dict]:
    """Per scenario: the chosen event(s) and house(s). Rules (all deterministic, ties by event id):
    S1  an outage on grid-only houses only (2 or more), the longest, no other fault on them within 3 h;
    S2  a frozen meter on a PV house, the longest;
    S3  falsified under-report of 24 h or more on a grid-only house, the smallest effect (medium, not obvious);
    S4  a transformer overload, the smallest effect;
    S5  a meter drift on a grid-only house, the smallest effect;
    S6  a pv_partial_shading and a cloud passage (hard negative) in one block, the cloud after the shading, the pair
        closest in time; the neighbour is the next PV house the cloud also reaches;
    S7  a comms-maintenance hard negative of 4 to 12 h on a house with no fault within 24 h, the longest;
    S8  a holiday absence of 48 h or more on a grid-only (type B) house with no fault inside, the shortest (a falsified
        replay is injected on its second day).
    Spacing: the best candidate of each scenario whose window starts at least MIN_SCENARIO_GAP from every other
    scenario's window (one scenario a week is the schedule; see the module docstring). BedError if none fits."""
    t = ev[ev["block"].isin(blocks)]
    faults, hns = t[t["kind"] == "fault"], t[t["kind"] == "hard_negative"]
    h3, h24 = pd.Timedelta(hours=3), pd.Timedelta(hours=24)
    cands: dict[str, list[dict]] = {}

    def one(sid: str, rows: list, house, houses, **extra) -> dict:
        return {"events": [int(r.event_id) for r in rows], "house": house, "houses": houses,
                "start": window_of(sid, rows)[0], **extra}

    c = faults[(faults["label"] == "localized_grid_outage") & faults["houses"].apply(lambda h: len(h) >= 2 and not set(h) & type_a)]
    c = c[[not any(_busy(ev, h, r.start, r.end, h3, {r.event_id}) for h in r.houses) for r in c.itertuples()]]
    cands["S1"] = [one("S1", [r], sorted(r.houses)[0], sorted(r.houses)) for r in _ranked(c, "duration_h", False, "S1")]

    c = faults[(faults["label"] == "meter_frozen") & faults["houses"].apply(lambda h: h[0] in type_a)]
    cands["S2"] = [one("S2", [r], r.houses[0], list(r.houses)) for r in _ranked(c, "duration_h", False, "S2")]

    c = faults[(faults["label"] == "falsified_under_report") & (faults["duration_h"] >= 24)
               & faults["houses"].apply(lambda h: h[0] not in type_a)]
    cands["S3"] = [one("S3", [r], r.houses[0], list(r.houses)) for r in _ranked(c, "amplitude", True, "S3")]

    cands["S4"] = [one("S4", [r], None, []) for r in
                   _ranked(faults[faults["label"] == "transformer_overload"], "amplitude", True, "S4")]

    c = faults[(faults["label"] == "meter_drift") & faults["houses"].apply(lambda h: h[0] not in type_a)]
    cands["S5"] = [one("S5", [r], r.houses[0], list(r.houses)) for r in _ranked(c, "amplitude", True, "S5")]

    pairs = []
    for s in faults[faults["label"] == "pv_partial_shading"].itertuples():
        for cl in hns[(hns["label"] == "hn_cloud_passage") & (hns["block"] == s.block)].itertuples():
            if cl.start >= s.end and s.houses[0] in cl.houses:
                pairs.append({"event_id": s.event_id, "gap": (cl.start - s.end) / pd.Timedelta(hours=1),
                              "shading": s, "cloud": cl})
    if not pairs:
        raise BedError("the v4 test blocks hold no cloud passage after a shading event in the same block (S6)")
    cands["S6"] = []
    for p in sorted(pairs, key=lambda p: (p["gap"], p["event_id"], p["cloud"].event_id)):
        sh, cl = p["shading"], p["cloud"]
        pv = sorted(set(cl.houses) & type_a)
        after = [h for h in pv if h > sh.houses[0]] or [h for h in pv if h != sh.houses[0]] or [sh.houses[0]]
        cands["S6"].append(one("S6", [sh, cl], sh.houses[0], [sh.houses[0], after[0]], gap_h=float(p["gap"]),
                               cloud_houses=sorted(cl.houses)))

    c = hns[(hns["label"] == "hn_comms_maintenance") & (hns["duration_h"] >= 4) & (hns["duration_h"] < 12)]
    c = c[[not _busy(ev, r.houses[0], r.start, r.end, h24, set()) for r in c.itertuples()]]
    cands["S7"] = [one("S7", [r], r.houses[0], list(r.houses)) for r in _ranked(c, "duration_h", False, "S7")]

    c = hns[(hns["label"] == "hn_holiday_absence") & (hns["duration_h"] >= 48) & hns["houses"].apply(lambda h: h[0] not in type_a)]
    c = c[[not _busy(ev, r.houses[0], r.start, r.end, pd.Timedelta(0), set()) for r in c.itertuples()]]
    cands["S8"] = [one("S8", [r], r.houses[0], list(r.houses)) for r in _ranked(c, "duration_h", True, "S8")]

    return _place(cands)


# ------------------------------------------------------------------------------------- the background faults
CLEAN_DIR = "3_clean_data_without_anomalies"
KEPT_UNCLEAN, KEPT_OVERLAP, KEPT_SCENARIO = "kept_unclean", "kept_unclean_overlap", "kept_scenario_overlap"
EDGE_CHANNELS = ("P_TOT", "U_1")


def _spans_by_house(ev: pd.DataFrame, v4: Path) -> tuple[dict[str, list], set[int]]:
    """v4's `unclean_windows.csv` (the spans where its clean view is itself not clean) per house, through the event each
    span belongs to, and the ids that have a span of their own."""
    u = pd.read_csv(Path(v4) / CLEAN_DIR / "unclean_windows.csv", parse_dates=["start", "end"])
    houses_of = ev.drop_duplicates("event_id").set_index("event_id")["houses"]
    out: dict[str, list] = {}
    for r in u.itertuples():
        for h in houses_of.get(r.event_id, []):
            out.setdefault(h, []).append((r.start, r.end, int(r.event_id)))
    return out, set(int(i) for i in u["event_id"])


def remove_background_faults(v4: Path, frames: dict[str, pd.DataFrame], ev: pd.DataFrame, pick: dict, segs: list[dict],
                            type_a: set[str]) -> dict:
    """Give back normal life: every v4 FAULT that overlaps the testbed and is not part of a scenario is removed where
    v4's clean folder can remove it, by replacing the house's rows over [start, end) with the clean file's rows (same
    timestamps; only the columns both files hold; `grid_available`, which the clean file lacks, is 1 = supplied).
    Mutates `frames`. Hard negatives (clouds, holidays: normal life) stay, and so does every scenario exactly as v4
    recorded it. A fault STAYS (truth keeps it, `testbed_kept` says why) when
      KEPT_UNCLEAN   v4's clean view is not clean for it: it has a span of its own in unclean_windows.csv. That is every
                     real grid / equipment event (the clean transformer meter IS the measured one, and the second meters
                     see them) and every fault on a PV house (their clean view is the measured series);
      KEPT_OVERLAP   its rows overlap the unclean span of another event on the same house, or the rows of a fault that
                     stays (chains settle: repeated until nothing changes);
      KEPT_SCENARIO  its rows overlap a scenario's window on that house (a scenario stays as v4 recorded it).
    The clean transformer.csv equals the measured one, so no transformer row is replaced. The check meters
    (references/) are v4's: the faults removed here are measurement faults, which they do not see (check/clean energy
    0.98-1.00 in these windows), so they are left. Returns the report the manifest hashes, plus (event, house) sets."""
    spans, own = _spans_by_house(ev, v4)
    sc_ids = {e for p in pick.values() for e in p["events"]}
    by_id = ev.set_index("event_id")
    prot: dict[str, list] = {}                                   # house -> [(start, end)] whose rows stay as measured
    for sid, p in pick.items():
        a, b = window_of(sid, [by_id.loc[e] for e in p["events"]])
        for h in set(p["houses"]).union(*(by_id.loc[e].houses for e in p["events"])):
            prot.setdefault(h, []).append((a, b))
    scen_prot = {h: list(w) for h, w in prot.items()}
    faults = ev[(ev["kind"] == "fault") & ~ev["event_id"].isin(sc_ids)]
    faults = faults[[any(_overlaps(r.start, r.end, s["from"], s["to"] + STEP) for s in segs) for r in faults.itertuples()]]

    kept: dict[tuple[int, str], str] = {}
    todo = []
    for r in faults.itertuples():
        for h in r.houses:
            if int(r.event_id) in own:
                kept[(int(r.event_id), h)] = KEPT_UNCLEAN
            else:
                todo.append((r, h))
    for h in {h for _, h in todo}:                               # what stays on h is protected, whatever the reason
        prot.setdefault(h, []).extend((r.start, r.end) for r in faults.itertuples()
                                      if h in r.houses and (int(r.event_id), h) in kept)
    changed = True
    while changed:
        changed = False
        for r, h in todo:
            k = (int(r.event_id), h)
            if k in kept:
                continue
            why = (KEPT_SCENARIO if any(_overlaps(r.start, r.end, a, b) for a, b in scen_prot.get(h, [])) else
                   KEPT_OVERLAP if any(_overlaps(r.start, r.end, a, b) for a, b in prot.get(h, []))
                   or any(i != r.event_id and _overlaps(r.start, r.end, a, b) for a, b, i in spans.get(h, [])) else None)
            if why:
                kept[k] = why
                prot.setdefault(h, []).append((r.start, r.end))
                changed = True
    removed = {(int(r.event_id), h) for r, h in todo if (int(r.event_id), h) not in kept}
    # a removed fault whose house is a PV house cannot exist here: PV-house faults have spans of their own
    assert not [k for k in removed if k[1] in type_a], "a PV-house fault was marked removable"

    tm = [pd.read_csv(Path(v4) / d / "transformer.csv", parse_dates=["timestamp"]) for d in ("1_data_with_anomalies", CLEAN_DIR)]
    if not tm[0].equals(tm[1]):          # today the "clean" transformer meter IS the measured one (v4 has no other)
        raise BedError("the clean transformer.csv now differs from the measured one: replace its rows over the removed "
                       "events that touch the feeder (not implemented: none could be removed while they were equal)")
    edges = _replace_rows(v4, frames, faults, removed)
    cleaned_ids = sorted({e for e, _ in removed})
    by_reason = {w: sum(1 for v in kept.values() if v == w) for w in (KEPT_UNCLEAN, KEPT_OVERLAP, KEPT_SCENARIO)}
    report = {"source": CLEAN_DIR, "faults_in_testbed": int(len(faults)), "event_house_pairs": len(removed) + len(kept),
              "removed_event_house_pairs": len(removed), "removed_event_ids": cleaned_ids,
              "kept_event_house_pairs": by_reason,
              "kept_event_ids": sorted({e for e, _ in kept}),
              "kept_scenario_conflicts": sorted([e, h] for (e, h), w in kept.items() if w == KEPT_SCENARIO),
              "boundary_jump": edges}
    return {"report": report, "removed": removed, "kept": kept}


def _replace_rows(v4: Path, frames: dict[str, pd.DataFrame], faults: pd.DataFrame, removed: set) -> dict:
    """Overwrite the removed faults' rows with the clean file's, and measure the step the replacement makes at each edge
    of a replaced run: the relative change of P_TOT and U_1 across the edge, against the same change between two
    ordinary neighbouring steps (load moves a lot from one step to the next, so the edge is judged against that)."""
    steps: dict[str, list[float]] = {c: [] for c in EDGE_CHANNELS}
    natural: dict[str, list[float]] = {c: [] for c in EDGE_CHANNELS}
    for h in sorted({h for _, h in removed}):
        f = frames[h]
        clean = pd.read_csv(Path(v4) / CLEAN_DIR / "houses" / f"{h}.csv", parse_dates=["timestamp"]).set_index("timestamp")
        if not clean.index.equals(f.index):
            raise BedError(f"{h}: the clean file's timestamps differ from the measured file's")
        m = pd.Series(False, index=f.index)
        for r in faults.itertuples():
            if (int(r.event_id), h) in removed:
                m[(m.index >= r.start) & (m.index < r.end)] = True
        cols = [c for c in clean.columns if c in f.columns and c not in REFERENCE_COLUMNS]
        f.loc[m, cols] = clean.loc[m, cols].to_numpy()
        if "grid_available" in f.columns:
            f.loc[m, "grid_available"] = 1
        run = m.to_numpy().astype(int)
        for i in np.flatnonzero(np.diff(run) != 0):                 # an edge between step i and step i+1
            for c in EDGE_CHANNELS:
                a, b = f[c].iloc[i], f[c].iloc[i + 1]
                (steps[c]).append(abs(b - a) / max(abs(a), 1e-9))
        calm = ~m.to_numpy()
        for c in EDGE_CHANNELS:
            v = f[c].to_numpy()
            ok = calm[1:] & calm[:-1] & (np.abs(v[:-1]) > 1e-9)
            natural[c].append(np.abs(np.diff(v))[ok] / np.abs(v[:-1])[ok])
    q = lambda x, p: round(float(np.nanpercentile(x, p)), 4) if len(x) else None          # noqa: E731
    return {c: {"edges": len(steps[c]), "edge_step_median": q(steps[c], 50), "edge_step_max": q(steps[c], 100),
                "natural_step_median": q(np.concatenate(natural[c]), 50) if natural[c] else None,
                "natural_step_p95": q(np.concatenate(natural[c]), 95) if natural[c] else None}
            for c in EDGE_CHANNELS}


# --------------------------------------------------------------------------------------------------------- build
@dataclass
class JuryBed:
    readings: pd.DataFrame             # house_id, ts (tz-aware), then the wide columns
    boundary: pd.DataFrame             # ts (tz-aware), the transformer meter's columns
    houses: pd.DataFrame               # house_id, type (A | B), tier, primary_scenario
    scenarios: list[dict]              # truth: everything about each scenario
    events: pd.DataFrame               # truth: every event overlapping the testbed, one row per (event, house)
    manifest: dict = field(default_factory=dict)

    def public_catalogue(self) -> list[dict]:
        return public_catalogue(self.scenarios)


def public_catalogue(scenarios: list[dict]) -> list[dict]:
    """What may leave the truth side: the whitelist of PUBLIC_KEYS, plus `stream_start`, which the replay service needs
    to start a stream a few steps before a scenario and its HTTP endpoint drops again."""
    return [{**{k: s.get(k) for k in PUBLIC_KEYS}, "stream_start": s["stream_start"]} for s in scenarios]


def _iso(t: pd.Timestamp, tz: str) -> str:
    return pd.Timestamp(t).tz_localize(tz).isoformat()


def build(v4: Path, *, tz: str = "Africa/Tunis", ml_events: Path | None = None, seed: int = SEED) -> JuryBed:
    """Build the testbed from a v4 folder (layout of services/data/v4). Deterministic: the same inputs and seed give the
    same `manifest['content_hash']`."""
    v4 = Path(v4)
    ev = read_events(v4, ml_events)
    blk = held_out_blocks(v4)
    segs = segments(blk)
    inv = pd.read_csv(v4 / "house_inventory.csv")
    houses = sorted(inv["house_id"])
    type_a = {str(r.house_id) for r in inv.itertuples() if bool(r.has_pv)}
    pick = select_scenarios(ev, type_a, [int(b) for b in blk["block"]])

    frames = {h: read_house(v4, h) for h in houses}
    cleaning = remove_background_faults(v4, frames, ev, pick, segs, type_a)      # before the replay: it re-sends clean rows
    inj: list[dict] = []

    # S8: a falsified replay of the week before, on the second day of the holiday (a copy; the check meter still tells)
    hol = ev[ev["event_id"] == pick["S8"]["events"][0]].iloc[0]
    h8 = pick["S8"]["house"]
    r_start, r_end = hol.start + pd.Timedelta(hours=24), hol.end
    frames[h8] = replay_rows(frames[h8], r_start, r_end, lag_steps=672, scale=1.0, chain_noise=0.004, seed=seed)
    inj.append({"event_id": INJECTED_ID0, "kind": "fault", "label": "falsified_replay", "category": "data_manipulation",
                "houses": [h8], "start": r_start, "end": r_end, "block": int(hol.block), "split": "test",
                "params": {"lag_steps": 672, "scale": 1.0, "chain_noise": 0.004, "seed": seed, "injected_by": "testbed"},
                "mimics": "", "difficulty": "injected", "snr_est": np.nan, "amplitude": 0.0, "duration_h": (r_end - r_start) / pd.Timedelta(hours=1)})
    pick["S8"]["events"].append(INJECTED_ID0)
    ev_all = pd.concat([ev, pd.DataFrame(inj)], ignore_index=True)

    parts = []
    for h in houses:
        f = frames[h]
        f = f[_in_segments(f.index, segs)]
        parts.append(f.assign(house_id=h))
    wide = pd.concat(parts)
    wide.index.name = "ts"
    value_cols = []
    for h in houses:
        value_cols += [c for c in frames[h].columns if c not in value_cols]
    wide = wide.reset_index()[["house_id", "ts", *value_cols]].sort_values(["house_id", "ts"]).reset_index(drop=True)
    wide["ts"] = pd.DatetimeIndex(wide["ts"]).tz_localize(tz)

    tr = pd.read_csv(v4 / "1_data_with_anomalies" / "transformer.csv", parse_dates=["timestamp"])
    tr = tr[_in_segments(tr["timestamp"], segs)].rename(columns={"timestamp": "ts"}).reset_index(drop=True)
    tr["ts"] = pd.DatetimeIndex(tr["ts"]).tz_localize(tz)

    scenarios = _scenarios(ev_all, pick, wide, tr, type_a, tz)
    house_tbl = _houses(houses, type_a, scenarios)
    truth = _truth_events(ev_all, scenarios, segs, tz, cleaning)
    tb = JuryBed(wide, tr, house_tbl, scenarios, truth)
    tb.manifest = _manifest(tb, segs, houses, seed, tz, cleaning)
    return tb


def _evidence(sid: str, p: dict, ev: pd.DataFrame, wide: pd.DataFrame, tr: pd.DataFrame, window: tuple, tz: str) -> dict:
    """The MEASURED quantities a scenario's value is computed from (no money: configs/value.yaml owns the prices)."""
    a, b = (pd.Timestamp(x).tz_localize(tz) for x in window)
    dur = (b - a) / pd.Timedelta(hours=1)
    out: dict = {"duration_h": round(dur, 2)}

    def gap(house: str, lo=a, hi=b) -> float:
        w = wide[(wide["house_id"] == house) & (wide["ts"] >= lo) & (wide["ts"] < hi)]
        main = (w["P_TOT"] * 0.25 / 1000.0).sum(min_count=1)
        return round(float(w["check_meter_energy_kwh"].sum() - (0.0 if pd.isna(main) else main)), 2)

    if sid == "S1":
        out["affected_houses"] = p["houses"]
    elif sid == "S2":
        out["remote_check_closed_alone"] = True
        out["truck_roll_avoided"] = 1
    elif sid in ("S3", "S5", "S8"):
        lo, hi = a, b
        if sid == "S8":                       # the replayed day only
            inj = ev[ev["event_id"] == INJECTED_ID0].iloc[0]
            lo, hi = (pd.Timestamp(inj.start).tz_localize(tz), pd.Timestamp(inj.end).tz_localize(tz))
            out["replay_duration_h"] = round((hi - lo) / pd.Timedelta(hours=1), 2)
        g = gap(p["house"], lo, hi)          # check meter minus the house's own meter: positive = the meter reads low
        out["kwh_gap"] = abs(g)
        out["meter_reads"] = "below_check_meter" if g > 0 else "above_check_meter"
        if sid == "S5":
            out["meter_error_pct"] = round(100 * float(ev[ev["event_id"] == p["events"][0]].iloc[0].params["final_gain_error"]), 2)
    elif sid == "S4":
        t = tr[(tr["ts"] >= a) & (tr["ts"] < b)]
        out["overload_hours"] = round(float((t["transformer_loading_percent"] >= 100.0).sum()) * 0.25, 2)
        out["peak_loading_percent"] = round(float(t["transformer_loading_percent"].max()), 1)
        out["feeder_houses"] = int(wide["house_id"].nunique())
    elif sid == "S6":
        out["houses_with_cloud_dip"] = len(p["cloud_houses"])
        out["truck_roll_avoided"] = len(p["cloud_houses"]) - 1        # every cloud-dipped roof but the truly shaded one
        out["gap_between_shading_and_cloud_h"] = round(p["gap_h"], 2)
    elif sid == "S7":
        out["truck_roll_avoided"] = 1
        out["customer_notifications_avoided"] = 1
        out["unreported_kwh_per_check_meter"] = gap(p["house"])
    return out


def _scenarios(ev: pd.DataFrame, pick: dict, wide: pd.DataFrame, tr: pd.DataFrame, type_a: set[str], tz: str) -> list[dict]:
    out = []
    by_id = ev.set_index("event_id")
    for spec in SPECS:
        p = pick[spec.id]
        rows = [by_id.loc[e] for e in p["events"]]
        a, b = window = window_of(spec.id, rows)
        out.append({
            "id": spec.id, "tier": spec.tier, "house": p["house"], "houses": p["houses"],
            "title": spec.title, "description": spec.description,
            "window": {"start": _iso(a, tz), "end": _iso(b, tz)},
            "stream_start": _iso(a - LEAD_STEPS * STEP, tz),
            "expected_family": spec.family, "expected_cause": spec.cause,
            "expected_action_ids": list(spec.actions),
            "value_drivers": {"evidence": list(spec.drivers), **_evidence(spec.id, p, ev, wide, tr, window, tz)},
            "event_ids": [int(e) for e in p["events"]],
            "composition": ("the v4 events are in sequence (the cloud follows the shading by "
                            f"{p['gap_h']:.1f} h): v4 holds no pair at the same time and a physical shading cannot be "
                            "injected without v4's physical baseline" if spec.id == "S6" else
                            "a falsified replay injected into a copy, inside the v4 holiday absence"
                            if spec.id == "S8" else "v4 event, unchanged"),
        })
        assert set(out[-1]["expected_action_ids"]) <= ACTION_IDS
    return out


def _houses(houses: list[str], type_a: set[str], scenarios: list[dict]) -> pd.DataFrame:
    rank = {t: i for i, t in enumerate(TIERS)}
    best: dict[str, tuple[int, str]] = {}
    for s in scenarios:
        for h in s["houses"]:
            if h not in best or rank[s["tier"]] > best[h][0]:
                best[h] = (rank[s["tier"]], s["id"])
    rows = []
    for h in houses:
        tier, sid = (TIERS[best[h][0]], best[h][1]) if h in best else ("control", None)
        rows.append({"house_id": h, "type": "A" if h in type_a else "B", "tier": tier, "primary_scenario": sid})
    return pd.DataFrame(rows)


def _truth_events(ev: pd.DataFrame, scenarios: list[dict], segs: list[dict], tz: str, cleaning: dict) -> pd.DataFrame:
    """Only what the readings still hold: scenario events, hard negatives (normal life) and the faults the clean folder
    could not remove (`params.testbed_kept` says why). The faults it removed are not here."""
    sc_of = {e: s["id"] for s in scenarios for e in s["event_ids"]}
    kept, gone = cleaning["kept"], cleaning["removed"]
    rows = []
    for r in ev.itertuples():
        seg = next((s for s in segs if _overlaps(r.start, r.end, s["from"], s["to"] + STEP)), None)
        if seg is None:
            continue
        family = NORMAL if r.kind == "hard_negative" else (
            PHYSICAL if r.category in ("real_grid_event", "real_equipment_event") else MEASUREMENT)
        for h in r.houses:
            if (int(r.event_id), h) in gone:
                continue
            params = dict(r.params)
            if (int(r.event_id), h) in kept:
                params["testbed_kept"] = kept[(int(r.event_id), h)]
            rows.append({"event_id": int(r.event_id), "house_id": h, "kind": r.kind, "label": r.label,
                         "category": r.category, "family": family,
                         "start_ts": pd.Timestamp(r.start).tz_localize(tz), "end_ts": pd.Timestamp(r.end).tz_localize(tz),
                         "block": int(r.block), "in_history": bool(r.start < seg["test_from"]),
                         "scenario_id": sc_of.get(int(r.event_id)),
                         "injected": int(r.event_id) >= INJECTED_ID0, "difficulty": r.difficulty,
                         "snr_est": None if pd.isna(r.snr_est) else float(r.snr_est),
                         "amplitude": None if pd.isna(r.amplitude) else float(r.amplitude),
                         "mimics": r.mimics or None, "params": json.dumps(params, sort_keys=True)})
    return pd.DataFrame(rows).sort_values(["start_ts", "event_id", "house_id"]).reset_index(drop=True)


def _digest(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, pd.DataFrame):
            h.update(",".join(map(str, p.columns)).encode())
            h.update(pd.util.hash_pandas_object(p, index=False).to_numpy().tobytes())
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()


def _manifest(tb: JuryBed, segs: list[dict], houses: list[str], seed: int, tz: str, cleaning: dict) -> dict:
    n = tb.readings.groupby("house_id").size()
    weeks = sum((s["to"] + STEP - s["test_from"]) / pd.Timedelta(days=7) for s in segs)
    starts = sorted(pd.Timestamp(s["window"]["start"]) for s in tb.scenarios)
    return {
        "dataset": DATASET, "houses": houses, "steps_per_house": int(n.iloc[0]), "rows": int(len(tb.readings)),
        "step_minutes": 15, "seed": seed, "timezone": tz, "history_days": HISTORY_DAYS,
        "segments": [{"block": s["block"], "from": _iso(s["from"], tz), "test_from": _iso(s["test_from"], tz),
                      "to": _iso(s["to"] + STEP, tz)} for s in segs],
        "catalogue": tb.public_catalogue(),
        "rate": {"scenarios": len(tb.scenarios), "test_weeks": round(weeks, 2),
                 "scenarios_per_week": round(len(tb.scenarios) / weeks, 2),
                 "min_gap_rule_days": MIN_SCENARIO_GAP / pd.Timedelta(days=1),
                 "min_gap_achieved_days": round(min((b - a) / pd.Timedelta(days=1) for a, b in zip(starts, starts[1:])), 2)},
        "cleaned_events": cleaning["report"],
        "content_hash": _digest(tb.readings, tb.boundary, tb.houses, tb.events, tb.scenarios, seed, cleaning["report"]),
    }


# ------------------------------------------------------------------------------------------------------- files
def write(tb: JuryBed, out: Path) -> Path:
    """Write the testbed as files (parquet + json) for `load_testbed.py`; returns the folder."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tb.readings.to_parquet(out / "readings.parquet", index=False)
    tb.boundary.to_parquet(out / "boundary.parquet", index=False)
    tb.houses.to_csv(out / "houses.csv", index=False)
    tb.events.to_parquet(out / "events.parquet", index=False)
    (out / "scenarios.json").write_text(json.dumps(tb.scenarios, indent=1), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({**tb.manifest, "created_at": pd.Timestamp.now("UTC").isoformat()},
                                                  indent=1), encoding="utf-8")
    return out


def read(folder: Path) -> JuryBed:
    folder = Path(folder)
    man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    return JuryBed(pd.read_parquet(folder / "readings.parquet"), pd.read_parquet(folder / "boundary.parquet"),
                   pd.read_csv(folder / "houses.csv").astype({"primary_scenario": "object"}),
                   json.loads((folder / "scenarios.json").read_text(encoding="utf-8")),
                   pd.read_parquet(folder / "events.parquet"), man)


__all__ = ["ACTION_IDS", "DATASET", "METER_CHANNELS", "MIN_SCENARIO_GAP", "PUBLIC_KEYS", "SEED", "SPECS", "TRUTH_KEYS",
           "JuryBed", "BedError", "build", "public_catalogue", "read", "read_events", "remove_background_faults",
           "replay_rows", "segments", "select_scenarios", "held_out_blocks", "window_of", "write"]
