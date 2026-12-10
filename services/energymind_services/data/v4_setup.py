r"""Set up the ML teammate's v4 dataset as a measurement source (v4 plan Task 1), once per machine.

    python -m energymind_services.data.v4_setup --from "C:\...\dtstfinal\data" --clean "C:\...\Cleandt\_baseline_measured_with_battery"

v4 ships parquet files and one labels table; this lays them out exactly as v3 (configs/dataset_v4.yaml `layout.root`,
EMS_DATA_ROOT overrides; git-ignored), so the feeder, the detector, the studies and the benchmark read v4 with v3's
code: measured houses and the transformer meter as CSV, the clean houses (columns in the measured order), the labels
in v3's 2_labels files (benchmark only, rule R10) with the hard negatives in a file of their own, and the reference
readings (05_references) in `references/`. v4 publishes no clean transformer meter: the measured one stands in, and the
clean folder's PV houses are another simulation's: their measured series stands in (see setup).
The house inventory and the meter model are v3's (same feeder, same PV and battery sizes).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from ..detector.v3_verdict import DERIVED, TYPES
from ..settings import CONFIGS, load_dataset_config
from .v3_setup import FEEDER_INVENTORY, METER_CALIBRATION, V3_EQUIPMENT, v3_inventory

TS_FORMAT = "%Y-%m-%d %H:%M:%S"
EVENT_COLS = ["event_id", "label", "category", "houses", "n_houses", "start", "end", "duration_h", "split", "block",
              "params", "cause_tunisia"]
LABEL_FILES = {"train": "labels_train.csv", "val": "labels_validation.csv", "test": "labels_test.csv"}


def _csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, date_format=TS_FORMAT)


def _labels(inj: Path, out: Path) -> None:
    ev = pd.read_csv(inj / "events.csv")
    hard = ev["is_hard_negative"].astype(str).str.lower() == "true"
    _csv(ev.loc[~hard, EVENT_COLS], out / "anomaly_events.csv")
    _csv(ev.loc[hard], out / "hard_negatives.csv")
    faults = ev.loc[~hard]
    _csv(faults.groupby("label").agg(category=("category", "first"), events=("event_id", "count"))
         .reset_index().rename(columns={"label": "anomaly"}), out / "anomaly_types.csv")
    lab = pd.read_parquet(inj / "labels.parquet")
    cols = ["timestamp", "house_id", "split", "block", "anomalies", "n_labels", *[t for t in TYPES if t not in DERIVED], "event_id_1", "event_id_2"]
    for split, name in LABEL_FILES.items():
        _csv(lab.loc[lab["split"] == split, cols], out / name)
    cal = lab.groupby("block").agg(split=("split", "first"), start=("timestamp", "min"), end=("timestamp", "max"))
    _csv(cal.reset_index(), out / "split_calendar.csv")


# the 2-hour baseline of the checks and laws before a window (checks reading days of history, e.g. replay_match, may
# still see an older event there: what they learn is then more cautious, not wrong)
UNCLEAN_BEFORE = pd.Timedelta(hours=3)
UNCLEAN_AFTER = pd.Timedelta(hours=1)
REAL = ("real_grid_event", "real_equipment_event")


def unclean_windows(events: pd.DataFrame, pv_houses: set[str]) -> pd.DataFrame:
    """The spans of the clean view that are NOT clean, padded: every fault event on a PV house (whose clean view is its
    measured series); every real grid or equipment event (the measured transformer meter, which stands in for a clean
    one, and the houses' second meters see them); every hard negative (real behaviour the second meters see but the
    clean houses do not). A measurement fault of a grid-only house is clean there (its clean house and its second meter
    are both untouched). Calibration never samples a window that overlaps a span (setup-time only, like the clean
    folder itself; no service reads it). `events`: faults and hard negatives (is_hard_negative)."""
    out = []
    for r in events.itertuples():
        on_pv = bool(set(str(r.houses).split(";")) & pv_houses)
        hard = str(getattr(r, "is_hard_negative", False)).lower() == "true"
        if on_pv or hard or r.category in REAL:
            out.append({"start": pd.Timestamp(r.start) - UNCLEAN_BEFORE, "end": pd.Timestamp(r.end) + UNCLEAN_AFTER,
                        "event_id": int(r.event_id)})
    return pd.DataFrame(out, columns=["start", "end", "event_id"]).sort_values("start")


def setup(source: Path, clean: Path, cfg: dict, feeder_inventory: Path = FEEDER_INVENTORY) -> Path:
    inj = source / "02_injected"
    if not (inj / "measured").is_dir() or not (inj / "labels.parquet").exists():
        raise SystemExit(f"{source} has no 02_injected/measured or labels.parquet: is it the v4 data folder?")
    dest = Path(cfg["layout"]["root_abs"])
    houses_dir = dest / cfg["layout"]["measured_dir"]
    clean_dir = dest / "3_clean_data_without_anomalies" / "houses"
    houses = sorted(p.stem for p in (inj / "measured").glob("house_*.parquet"))
    for h in houses:
        m = pd.read_parquet(inj / "measured" / f"{h}.parquet")
        _csv(m, houses_dir / f"{h}.csv")
        if h in V3_EQUIPMENT:
            # the clean folder's PV houses come from another simulation (up to 14 kW of PV on a 5 kWp roof, exported;
            # v4's measured houses, its truth and its second meter curtail at zero export): their clean view is v4's
            # own measured series, injected events included, which only makes what is learned on it more cautious
            _csv(m, clean_dir / f"{h}.csv")
        else:
            c = pd.read_csv(clean / f"{h}.csv")
            _csv(c[[x for x in m.columns if x in c.columns] + [x for x in c.columns if x not in m.columns]],
                 clean_dir / f"{h}.csv")
        ref = source / "05_references" / f"{h}.csv"
        if ref.exists():
            (dest / cfg["layout"]["references_dir"]).mkdir(parents=True, exist_ok=True)
            shutil.copy2(ref, dest / cfg["layout"]["references_dir"] / f"{h}.csv")
    tm = pd.read_parquet(inj / "transformer_meter.parquet")
    _csv(tm, dest / cfg["layout"]["boundary_file"])
    _csv(tm, dest / "3_clean_data_without_anomalies" / "transformer.csv")     # v4 has no clean transformer meter
    _labels(inj, dest / "2_labels")
    ev = pd.read_csv(inj / "events.csv")
    _csv(unclean_windows(ev, set(V3_EQUIPMENT)), dest / "3_clean_data_without_anomalies" / "unclean_windows.csv")
    inv = v3_inventory(pd.read_csv(feeder_inventory))
    lacking = sorted(set(houses) - set(inv["house_id"]))
    if lacking:
        raise SystemExit(f"the feeder inventory does not list {', '.join(lacking)}")
    inv[inv["house_id"].isin(houses)].to_csv(dest / cfg["layout"]["inventory"], index=False)
    shutil.copy2(METER_CALIBRATION, dest / cfg["layout"]["meter_calibration"])
    (dest / "README.md").write_text("The ML teammate's v4 dataset, laid out like v3 by energymind_services.data.v4_setup."
                                    "\n", encoding="utf-8")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="source", required=True, help="the v4 data folder (dtstfinal/data)")
    ap.add_argument("--clean", required=True, help="the clean houses (Cleandt/_baseline_measured_with_battery)")
    ap.add_argument("--feeder-inventory", default=str(FEEDER_INVENTORY))
    a = ap.parse_args()
    dest = setup(Path(a.source), Path(a.clean), load_dataset_config(str(CONFIGS / "dataset_v4.yaml")),
                 Path(a.feeder_inventory))
    print(f"v4 dataset set up in {dest}")


if __name__ == "__main__":
    main()
