"""Set up the ML teammate's v3 dataset as a measurement source (v3 plan Task 1), once per machine.

    python -m energymind_services.data.v3_setup --from "C:\\...\\energymind_v3_dataset"

Copies the dataset into the source's root (configs/dataset_v3.yaml `layout.root`, EMS_DATA_ROOT overrides; git-ignored)
and writes its house inventory: v3 publishes none, so the buses and ratings come from the feeder's inventory (the same
SimBench feeder) and the PV and battery sizes from the teammate's tunisia_config.json (stated in V3_EQUIPMENT).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from ..settings import CONFIGS, ROOT, load_dataset_config

# the teammate's tunisia_config.json (repo ed34ccd): kWp of PV, kWh of battery; every other house is grid-only
V3_EQUIPMENT = {"house_02": (5.0, 10.24), "house_04": (3.0, 5.12), "house_09": (4.0, 10.24), "house_11": (3.0, 5.12)}
COPIED = ("1_data_with_anomalies", "2_labels", "3_clean_data_without_anomalies", "README.md")
# copies shipped with the code (feeder metadata, no readings), so a fresh clone needs only the v3 folder: the feeder's
# house inventory of the published dataset (data/raw/pes-test/output/clean/house_inventory.csv) and, v3 being built
# on that dataset, its published meter model (data/raw/pes-test/output/meter_calibration.json, WPuQ calibration)
META = Path(__file__).resolve().parent / "v3_meta"
FEEDER_INVENTORY = META / "feeder_house_inventory.csv"
METER_CALIBRATION = META / "meter_calibration.json"


def v3_inventory(feeder_inventory: pd.DataFrame) -> pd.DataFrame:
    inv = feeder_inventory.copy()
    inv["has_pv"] = inv["house_id"].isin(V3_EQUIPMENT)
    inv["pv_kwp"] = [V3_EQUIPMENT.get(h, (0.0, 0.0))[0] for h in inv["house_id"]]
    inv["battery_kwh"] = [V3_EQUIPMENT.get(h, (0.0, 0.0))[1] for h in inv["house_id"]]
    return inv


def setup(source: Path, cfg: dict, feeder_inventory: Path = FEEDER_INVENTORY) -> Path:
    dest = Path(cfg["layout"]["root_abs"])
    dest.mkdir(parents=True, exist_ok=True)
    for name in COPIED:
        src = source / name
        if not src.exists():
            raise SystemExit(f"{source} has no {name}: is it the v3 dataset folder?")
        if src.is_dir():
            shutil.copytree(src, dest / name, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dest / name)
    houses = sorted(p.stem for p in (dest / cfg["layout"]["measured_dir"]).glob("*.csv"))
    inv = v3_inventory(pd.read_csv(feeder_inventory))
    lacking = sorted(set(houses) - set(inv["house_id"]))
    if lacking:
        raise SystemExit(f"the feeder inventory does not list {', '.join(lacking)}")
    inv[inv["house_id"].isin(houses)].to_csv(dest / cfg["layout"]["inventory"], index=False)
    shutil.copy2(METER_CALIBRATION, dest / cfg["layout"]["meter_calibration"])
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="source", required=True, help="the v3 dataset folder")
    ap.add_argument("--feeder-inventory", default=str(FEEDER_INVENTORY))
    a = ap.parse_args()
    dest = setup(Path(a.source), load_dataset_config(str(CONFIGS / "dataset_v3.yaml")), Path(a.feeder_inventory))
    print(f"v3 dataset set up in {dest}")


if __name__ == "__main__":
    main()
