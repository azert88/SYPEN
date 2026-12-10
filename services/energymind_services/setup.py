"""Prepare everything the stand-in services need, once: dataset, check calibration, reference detector.

    python -m energymind_services.setup            # idempotent: skips what already exists
"""
from __future__ import annotations

from .data.fetch import fetch_dataset
from .settings import ROOT, calibration_dir, load_dataset_config


def main() -> None:
    cfg = load_dataset_config()
    cal = calibration_dir(cfg)
    print("dataset:", fetch_dataset())
    if not (cal / "current.json").exists():
        from .feeder.calibrate import main as calibrate
        calibrate()
    else:
        print("calibration: present")
    if not (cal / "laws.json").exists():
        from .lawdata.calibrate import main as learn_laws
        learn_laws()
    else:
        print("law tolerances: present")
    if not (cal / "laws.json").exists():
        from .lawdata.calibrate import main as learn_laws      # law tolerances, learned on the clean slice
        learn_laws()
    else:
        print("law tolerances: present")
    if cfg["measured"]["format"] != "csv_per_node":
        print("reference detector: skipped (it is our stand-in for the published dataset only)")
    elif not (ROOT / "data" / "work" / "detector" / "current.txt").exists():
        from .detector.train import main as train
        train()
    else:
        print("reference detector: present")


if __name__ == "__main__":
    main()
