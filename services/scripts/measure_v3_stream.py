r"""How long the v3 detector takes on this machine (v3 plan Task 2), to choose the replay's scoring chunk by measurement.

    .venv\Scripts\python services\scripts\measure_v3_stream.py

(a) detect_latest for the 13 houses on one step, each with a 2688-step (28-day) buffer;
(b) detect for the 13 houses over one day plus 28 days of history (what one replay chunk of 1 day costs).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / "detector" / "bundle"
DATA = REPO / "services" / "data" / "v3" / "1_data_with_anomalies"
PV = {"house_02": 5.0, "house_04": 3.0, "house_09": 4.0, "house_11": 3.0}
HISTORY = 2688
AT = pd.Timestamp("2018-02-13 00:00")          # inside test block 3


def main() -> int:
    sys.path.insert(0, str(BUNDLE))
    from predict import Detector
    det = Detector()
    trafo = pd.read_csv(DATA / "transformer.csv", parse_dates=["timestamp"])
    houses = {}
    for p in sorted((DATA / "houses").glob("*.csv")):
        h = pd.read_csv(p, parse_dates=["timestamp"])
        houses[p.stem] = h[[c for c in h.columns if not c.startswith("app_")]]
    end = int(trafo.index[trafo.timestamp == AT][0]) + 1
    t0 = time.perf_counter()
    for hid, h in houses.items():
        det.detect_latest(h[end - HISTORY:end], trafo[end - HISTORY:end], hid, PV.get(hid))
    one_step = time.perf_counter() - t0
    t0 = time.perf_counter()
    for hid, h in houses.items():
        det.detect(h[end - HISTORY - 96:end], trafo[end - HISTORY - 96:end], hid, PV.get(hid), explain=True)
    one_day = time.perf_counter() - t0
    print(json.dumps({"houses": len(houses), "detect_latest_13_houses_one_step_s": round(one_step, 2),
                      "detect_13_houses_one_day_with_history_s": round(one_day, 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
