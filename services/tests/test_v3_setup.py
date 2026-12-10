"""v3_setup works from a fresh clone: the feeder metadata it needs ships with the code (no raw folder)."""
from __future__ import annotations

import copy
import json

import pandas as pd

from energymind_services.data import v3_setup
from energymind_services.settings import CONFIGS, load_dataset_config


def test_setup_needs_only_the_v3_folder(tmp_path):
    src = tmp_path / "energymind_v3_dataset"
    (src / "1_data_with_anomalies" / "houses").mkdir(parents=True)
    (src / "2_labels").mkdir()
    (src / "3_clean_data_without_anomalies").mkdir()
    (src / "README.md").write_text("v3")
    for h in ("house_01", "house_02"):
        (src / "1_data_with_anomalies" / "houses" / f"{h}.csv").write_text("timestamp\n")
    cfg = copy.deepcopy(load_dataset_config(str(CONFIGS / "dataset_v3.yaml")))     # the loader caches it
    cfg["layout"]["root_abs"] = str(tmp_path / "v3")
    dest = v3_setup.setup(src, cfg)                       # the default inventory: the copy shipped with the code
    inv = pd.read_csv(dest / "house_inventory.csv")
    assert list(inv["house_id"]) == ["house_01", "house_02"] and bool(inv.set_index("house_id").loc["house_02", "has_pv"])
    assert json.loads((dest / "meter_calibration.json").read_text(encoding="utf-8"))
    assert "raw" not in str(v3_setup.FEEDER_INVENTORY) and "raw" not in str(v3_setup.METER_CALIBRATION)
