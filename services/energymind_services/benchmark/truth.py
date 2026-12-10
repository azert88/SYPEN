"""BENCHMARK ONLY: the true loads and PV of each house (ground_truth view), needed to re-run the power flow.

Never imported by the feeder, the detector or any service the agent talks to (tests/test_isolation.py enforces it).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd


class TruthData:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.base = Path(cfg["layout"]["root_abs"]) / cfg["layout"]["ground_truth_dir"]
        self.tz = cfg["grid"]["timezone"]
        # the source's ground-truth columns (dataset config `ground_truth`), the published dataset's names by default.
        # p_net_of_pv: the source states the meter's net power; the true load is that plus the PV production.
        g = cfg.get("ground_truth") or {}
        self.col_p, self.col_q, self.col_pv = g.get("p_load", "P_load_W"), g.get("q", "Q_TOT"), g.get("pv", "P_PV_W")
        self.net_of_pv = bool(g.get("p_net_of_pv", False))

    @lru_cache(maxsize=16)
    def frame(self, node: str) -> pd.DataFrame:
        raw = pd.read_csv(self.base / f"{node}.csv")
        out = pd.DataFrame(index=pd.DatetimeIndex(pd.to_datetime(raw["timestamp"])).tz_localize(self.tz))
        out["P_PV_W"] = raw[self.col_pv].to_numpy(float) if self.col_pv in raw else 0.0   # grid-only: no PV column
        out["P_TOT"] = raw[self.col_p].to_numpy(float)
        out["P_load_W"] = out["P_TOT"] + out["P_PV_W"] if self.net_of_pv else out["P_TOT"]
        out["Q_TOT"] = raw[self.col_q].to_numpy(float)
        return out

    def loads_at(self, ts: pd.Timestamp, nodes) -> tuple[dict, dict, dict]:
        p, q, pv = {}, {}, {}
        for n in nodes:
            row = self.frame(n).loc[ts]
            p[n], q[n], pv[n] = float(row.P_load_W), float(row.Q_TOT), float(row.P_PV_W)
        return p, q, pv
