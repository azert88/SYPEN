"""BENCHMARK ONLY: the ML teammate's v3 labels (2_labels/), in the forms our studies and scoring already use.

Never imported by the feeder, the detector runtime or any service the agent talks to (rule R10). One reader besides
the benchmark: the inspection service (design 2026-11-27), the simulated inspector, which the agent never calls (it
only receives its reports). Times are the dataset's naive local time, tagged with its timezone.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..detector.v3_verdict import DERIVED, TYPES

SPLITS = ("labels_train.csv", "labels_validation.csv", "labels_test.csv")
STEP = pd.Timedelta(minutes=15)
# v3 type -> the subtype of our generator whose expected check outcomes it shares (benchmark/check_power.EXPECTED)
V3_SUBTYPE = {
    "localized_grid_outage": "outage", "sustained_undervoltage": "voltage_sag", "transformer_overload": None,
    "battery_charge_failure": None, "battery_discharge_failure": None, "pv_partial_shading": None,
    "meter_frozen": "frozen", "meter_dropout": "dropout", "meter_drift": "drift:p", "meter_noise": "noise",
    "meter_bias_current": None, "voltage_sensor_fault": "bias:v", "falsified_under_report": "falsified",
    "falsified_replay": "replay",
}


def _dir(cfg: dict) -> Path:
    return Path(cfg["layout"]["root_abs"]) / "2_labels"


def v3_events(cfg: dict, after: pd.Timestamp | None) -> list[dict]:
    """One row per (event, house): event_id, type, house_id, start, end (last labelled step, inclusive; v3's `end` is
    exclusive), tz-aware, for events starting at or after `after`."""
    tz = cfg["grid"]["timezone"]
    ev = pd.read_csv(_dir(cfg) / "anomaly_events.csv")
    out = []
    for r in ev.itertuples():
        start = pd.Timestamp(r.start).tz_localize(tz)
        if after is not None and start < after:
            continue
        end = pd.Timestamp(r.end).tz_localize(tz) - STEP
        for h in str(r.houses).split(";"):
            out.append({"event_id": int(r.event_id), "type": r.label, "house_id": h, "start": start, "end": end,
                        "split": r.split, "block": int(r.block)})
    return out


def hard_negative_windows(cfg: dict, after: pd.Timestamp | None) -> list[dict]:
    """v4's hard negatives (2_labels/hard_negatives.csv; none on v3): normal events made to look like faults, one row
    per (event, house), as v3_events gives them, with `kind` (hn_cloud_passage, ...) and `mimics`."""
    p = _dir(cfg) / "hard_negatives.csv"
    if not p.exists():
        return []
    tz = cfg["grid"]["timezone"]
    out = []
    for r in pd.read_csv(p).itertuples():
        start = pd.Timestamp(r.start).tz_localize(tz)
        if after is not None and start < after:
            continue
        end = pd.Timestamp(r.end).tz_localize(tz) - STEP
        for h in str(r.houses).split(";"):
            out.append({"event_id": int(r.event_id), "kind": r.label, "mimics": str(r.mimics), "house_id": h,
                        "start": start, "end": end, "split": r.split, "block": int(r.block)})
    return out


def read_v3_labels(cfg: dict, splits=SPLITS) -> pd.DataFrame:
    """Every labelled (step, house, type): timestamp (naive), house_id, is_anomaly = 1, anomaly_type, event_id. A step
    with two types gives two rows; v3 numbers them event_id_1 / event_id_2 in its type-column order."""
    parts = []
    types = [t for t in TYPES if t not in DERIVED]          # the labels have the model's columns, not the merged type
    for name in splits:
        lab = pd.read_csv(_dir(cfg) / name, parse_dates=["timestamp"])
        lab = lab[lab["n_labels"] > 0]
        for _, r in lab.iterrows():
            on = [t for t in types if r[t] == 1]
            for k, t in enumerate(on):
                parts.append((r["timestamp"], r["house_id"], t, int(r[f"event_id_{min(k, 1) + 1}"])))
    return pd.DataFrame(parts, columns=["timestamp", "house_id", "anomaly_type", "event_id"]).assign(is_anomaly=1)


__all__ = ["V3_SUBTYPE", "hard_negative_windows", "read_v3_labels", "v3_events"]
