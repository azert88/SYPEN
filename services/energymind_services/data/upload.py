"""Bring your own data: validate a folder of per-house CSVs, then (scripts/db/load_upload.py) load it as the database owner.

No database in this module. The folder holds one `<house_id>.csv` per house of the topology the stack serves (the
inventory of the dataset config), with the columns of the testbed's `readings` table (scripts/db/testbed.sql), the
timestamp first, in the grid's local time, one row per 15-minute step. `validate_folder` finds EVERY problem and reports
them as plain sentences with the file and the row; it never stops at the first.

There is no answer key in an upload: a column that carries a label, an event or any truth is REFUSED (rule R10), and
`PostgresSource` never opens a `testbed_truth` relation whichever schema it reads.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

STEP_MINUTES = 15
HISTORY_DAYS = 28            # the detector's history (the testbed's HISTORY_DAYS): the stream starts after it
MIN_REPLAY_DAYS = 1          # ... and there must be something left to watch
SLUG = re.compile(r"[a-z0-9_]{1,24}")
SHOWN = 3                    # rows listed per problem; the rest are counted

# the columns of testbed.readings after (house_id, ts), in the table's order: a test pins this list to testbed.sql
READING_COLUMNS = (
    "U_1", "I_1", "P_1", "Q_1", "S_1", "PF_1", "U_2", "I_2", "P_2", "Q_2", "S_2", "PF_2", "U_3", "I_3", "P_3", "Q_3",
    "S_3", "PF_3", "P_TOT", "Q_TOT", "S_TOT", "PF_TOT", "app_fridge_W", "app_lighting_and_misc_W", "app_tv_W",
    "app_network_equipment_W", "app_bedroom_1_plugs_W", "app_dining_room_plugs_W", "app_utility_room_W",
    "app_washing_machine_W", "app_oven_W", "app_air_conditioner_W", "grid_available", "check_meter_energy_kwh",
    "app_bedroom_2_plugs_W", "app_home_office_W", "app_water_heater_W", "app_dishwasher_W", "P_PV_W", "E_PV_kWh",
    "backup_mode_active", "transfer_switch_status", "backup_load_demand_w", "battery_capacity_kwh",
    "battery_energy_kwh", "battery_soc_percent", "battery_voltage_v", "battery_current_a", "battery_charge_power_w",
    "battery_discharge_power_w", "inverter_status", "backup_load_served_w", "unmet_backup_demand_w",
    "inverter_ac_output_w", "irradiance_w_m2", "module_temp_c", "app_tumble_dryer_W")
TEXT_COLUMNS = frozenset({"transfer_switch_status", "inverter_status"})
# testbed.boundary's columns: an upload has no transformer meter, so its boundary table has them and no rows (the
# detector then reads them as missing readings); a test pins this list to testbed.sql
BOUNDARY_COLUMNS = ("transformer_loading_percent", "transformer_P_kw", "transformer_Q_kvar", "transformer_U_pu",
                    "other_feeders_P_kw")
# every house has the main meter: the per-phase and total electrical readings the checks read; a PV house also its PV power
REQUIRED = READING_COLUMNS[:22]
REQUIRED_PV = ("P_PV_W",)
# a column whose name says it is an answer key (labels, events, injected faults, physical state): refused, never loaded
TRUTH_COLUMN = re.compile(r"label|truth|anomal|fault|event|inject|scenario|physical_state|expected|is_attack", re.I)
_OFFSET = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$")


@dataclass
class Report:
    problems: list[str] = field(default_factory=list)
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)      # house -> readings on a tz-aware index (valid folders only)
    first: pd.Timestamp | None = None
    last: pd.Timestamp | None = None

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def rows(self) -> int:
        return sum(len(f) for f in self.frames.values())


def check_slug(slug: str) -> str:
    if not SLUG.fullmatch(slug or ""):
        raise ValueError(f"the dataset id {slug!r} must be 1 to 24 characters of a-z, 0-9 and _ (it names the schema "
                         "upload_<id>)")
    return slug


def topology(cfg: dict) -> tuple[list[str], set[str]]:
    """The houses the stack serves (the dataset inventory) and those with PV: facts, not measurements."""
    inv = pd.read_csv(Path(cfg["layout"]["root_abs"]) / cfg["layout"]["inventory"])
    pv = set(inv.loc[inv["has_pv"].astype(str).str.lower().isin(("true", "1")), "house_id"]) if "has_pv" in inv else set()
    return sorted(inv["house_id"]), pv


def _rows(rows: list[int]) -> str:
    shown = ", ".join(str(r) for r in rows[:SHOWN])
    return f"row {shown}" if len(rows) == 1 else f"rows {shown}" + (f" and {len(rows) - SHOWN} more" if len(rows) > SHOWN else "")


def _check_house(path: Path, pv: bool, tz: str, out: list[str]) -> pd.DataFrame | None:
    """One file: append its problems to `out`; return its readings (tz-aware index) when the file is clean."""
    name = path.name
    before = len(out)
    try:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as exc:  # noqa: BLE001 - an unreadable file is a problem to report, not a crash
        out.append(f"{name}: cannot be read as CSV ({type(exc).__name__}: {str(exc)[:120]}).")
        return None
    cols = [c for c in raw.columns if c != "timestamp"]
    truth = [c for c in cols if TRUTH_COLUMN.search(c)]
    if truth:
        out.append(f"{name}: column(s) {', '.join(truth)} look like an answer key (a label, an event or a fault flag). "
                   "REFUSED: an upload carries readings only, there is no answer key (truth firewall R10).")
    extra = [c for c in cols if c not in READING_COLUMNS and c not in truth]
    if extra:
        out.append(f"{name}: unknown column(s) {', '.join(extra)}; the columns are those of the testbed's readings table.")
    missing = [c for c in (*REQUIRED, *(REQUIRED_PV if pv else ())) if c not in cols]
    if missing:
        out.append(f"{name}: missing column(s) {', '.join(missing)}" + (" (a PV house also needs P_PV_W)." if pv else "."))
    if "timestamp" not in raw.columns:
        out.append(f"{name}: no `timestamp` column (the first column, local time like 2018-03-05 14:15:00).")
        return None

    stamp = raw["timestamp"].str.strip()
    offset = stamp.str.contains(_OFFSET)
    t = pd.to_datetime(stamp.where(~offset), format="ISO8601", errors="coerce")
    bad = (offset | t.isna())
    if bad.any():
        rows = (bad[bad].index + 2).tolist()                                           # line 1 is the header
        out.append(f"{name}: {_rows(rows)}: unparsable timestamp (use local time without an offset, like "
                   f"2018-03-05 14:15:00; first bad value {stamp[rows[0] - 2]!r}).")
    for c in cols:                      # non-numeric readings (an empty cell is a missing reading and stays allowed)
        if c in TEXT_COLUMNS or c in truth:
            continue
        val = raw[c].str.strip()
        broken = (val != "") & ~np.isfinite(pd.to_numeric(val.replace("", "nan"), errors="coerce"))
        if broken.any():
            rows = (broken[broken].index + 2).tolist()
            out.append(f"{name}: {_rows(rows)}: column {c} is not numeric (first bad value {raw[c][rows[0] - 2]!r}).")
    ts = t[~bad]
    if ts.empty:
        return None
    back = (ts.index[ts <= ts.shift(1)] + 2).tolist()
    if back:
        out.append(f"{name}: {_rows(back)}: timestamps are not strictly increasing (repeated or going back in time).")
    quarter = (ts.dt.minute % STEP_MINUTES == 0) & (ts.dt.second == 0)
    if not quarter.all():
        out.append(f"{name}: {_rows((ts.index[~quarter] + 2).tolist())}: timestamp is not on the {STEP_MINUTES}-minute "
                   "grid (:00, :15, :30, :45).")
    s = ts[quarter].drop_duplicates().sort_values()
    steps = s.diff().dropna()
    gaps = steps[steps > pd.Timedelta(minutes=STEP_MINUTES)]
    if len(gaps):
        i = gaps.index[0]
        out.append(f"{name}: {len(gaps)} gap(s) against the {STEP_MINUTES}-minute step, the first of "
                   f"{int(gaps.iloc[0] / pd.Timedelta(minutes=STEP_MINUTES)) - 1} missing step(s) before row {i + 2} "
                   f"({s[i]}); the history must be continuous.")
    span = ts.max() - ts.min()
    if span < pd.Timedelta(days=HISTORY_DAYS + MIN_REPLAY_DAYS):
        out.append(f"{name}: holds {span.days} days ({ts.min()} to {ts.max()}); the detector needs {HISTORY_DAYS} days of "
                   f"history and at least {MIN_REPLAY_DAYS} more day to replay.")
    if len(out) > before:
        return None
    df = raw.drop(columns="timestamp").replace("", np.nan)
    df = df.apply(lambda col: col if col.name in TEXT_COLUMNS else pd.to_numeric(col))
    df.index = pd.DatetimeIndex(t).tz_localize(tz)      # shortcut: a fixed-offset zone (Tunis); a DST zone needs ambiguous-hour handling
    return df


def validate_folder(folder: Path, houses: list[str], pv_houses: set[str], tz: str) -> Report:
    """Every problem of the folder, in one pass: the files against the topology, then each file, then the files against
    each other (the same period). `frames` is filled only when there is no problem."""
    rep, folder = Report(), Path(folder)
    if not folder.is_dir():
        rep.problems.append(f"{folder}: not a folder.")
        return rep
    files = {p.stem: p for p in sorted(folder.glob("*.csv"))}
    if not files:
        rep.problems.append(f"{folder}: no .csv file (one `<house_id>.csv` per house is expected).")
    for h in sorted(set(houses) - set(files)):
        rep.problems.append(f"{h}: no file {h}.csv in the folder; the stack serves {len(houses)} houses and each needs one.")
    for h in sorted(set(files) - set(houses)):
        rep.problems.append(f"{files[h].name}: {h} is not a house of the topology the stack serves "
                            f"({houses[0]} to {houses[-1]}).")
    frames = {h: _check_house(files[h], h in pv_houses, tz, rep.problems) for h in houses if h in files}
    done = {h: f for h, f in frames.items() if f is not None}
    if done:
        lo, hi = min(f.index[0] for f in done.values()), max(f.index[-1] for f in done.values())
        for h, f in done.items():
            if (f.index[0], f.index[-1]) != (lo, hi):
                rep.problems.append(f"{files[h].name}: covers {f.index[0]} to {f.index[-1]} but the houses together cover "
                                    f"{lo} to {hi}; every house must cover the same period.")
        rep.first, rep.last = lo, hi
    if rep.ok:
        rep.frames = done
    return rep


def render_config(slug: str, first: pd.Timestamp, last: pd.Timestamp, step_minutes: int = STEP_MINUTES) -> str:
    """configs/dataset_upload_<slug>.yaml: the testbed's config pointed at the upload's own schema (readings, an empty
    boundary, the house list), with no scenarios (the replay and inspection services see a non-testbed schema), and a live
    range that starts after the detector's history."""
    check_slug(slug)
    start = (first + pd.Timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%dT%H:%M")
    end = (last + pd.Timedelta(minutes=step_minutes)).strftime("%Y-%m-%dT%H:%M")
    return f"""# Generated by scripts/db/load_upload.py for the upload `{slug}` (git-ignored). Do not edit: load again with --replace.
# The jury testbed's config pointed at the schema upload_{slug}: the same site and the same calibration
# (calibration-testbed, learned on v4's clean view), new readings. No scenarios, no answer key, no transformer meter.
extends: dataset_testbed.yaml
name: dataset-upload-{slug}
measured:
  postgres:
    readings: upload_{slug}.readings
    boundary: upload_{slug}.boundary
    houses: upload_{slug}.houses
boundary:
  simulated: []
  map: null          # an upload has no transformer meter: the checks that need it say so
replay:
  anchor: "{first.isoformat()}"
  live_range: {{from: "{start}", to: "{end}"}}
  blocks:
    - {{block: 1, from: "{start}", to: "{end}"}}
"""


__all__ = ["BOUNDARY_COLUMNS", "READING_COLUMNS", "Report", "TEXT_COLUMNS", "check_slug", "render_config", "topology", "validate_folder"]
