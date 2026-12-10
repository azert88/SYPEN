r"""The planned-maintenance calendar: the gateway work a utility schedules, an OPERATIONAL record the feeder may read.

    .venv\Scripts\python services\scripts\build_maintenance_calendar.py [--config configs/dataset_v4.yaml]

For the testbed it is built from v4's hard negatives labelled `hn_comms_maintenance` (planned comms outages), and only
those: never a fault label, never the testbed's answer key. One row per (work order, house), times in naive local time,
`end` exclusive. Writes services/data/work/operations/maintenance_calendar.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SERVICES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICES))
OUT = SERVICES / "data" / "work" / "operations" / "maintenance_calendar.csv"
LABEL = "hn_comms_maintenance"


def build(hard_negatives: Path) -> pd.DataFrame:
    hn = pd.read_csv(hard_negatives)
    hn = hn[hn["label"] == LABEL]
    rows = [{"ref": f"WO-{int(r.event_id)}", "house_id": h, "start": r.start, "end": r.end, "kind": "comms"}
            for r in hn.itertuples() for h in str(r.houses).split(";")]
    return pd.DataFrame(rows, columns=["ref", "house_id", "start", "end", "kind"])


def main() -> int:
    from energymind_services.benchmark.v3_labels import _dir
    from energymind_services.settings import CONFIGS, load_dataset_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(CONFIGS / "dataset_v4.yaml"))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    cal = build(_dir(load_dataset_config(a.config)) / "hard_negatives.csv")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cal.to_csv(a.out, index=False)
    print(f"{len(cal)} calendar rows ({cal['ref'].nunique()} work orders) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
