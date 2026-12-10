"""Learn every check threshold from CLEAN data of the training slice, with the same statistic functions the checks run.

    python -m energymind_services.feeder.calibrate        # writes data/work/calibration/calibration-<sha>.json
"""
from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.feeder_data import ChannelUnavailable, FeederData
from ..settings import calibration_dir, load_dataset_config, load_yaml
from ..data.unclean import UncleanSpans
from .checks import STATS, Ctx
from .topology import Topology

TWO_SIDED = ("upstream_voltage_consistency", "feeder_power_balance")


def _loss_per_w(data: FeederData, nodes, end: pd.Timestamp) -> float | None:
    if "p" not in data.boundary_channels:
        return None                      # no upstream power: the balance checks cannot run and need no loss model
    up = data.upstream("p")
    up = up[up.index < end]
    total = sum(data.frame(n)["p"].reindex(up.index) for n in nodes)
    res = (up - total).dropna()
    x = up.reindex(res.index).to_numpy()
    return float(np.polyfit(x, res.to_numpy(), 1)[0])


def fit_calibration(data: FeederData, topo: Topology, cfg: dict) -> dict:
    index = data.frame(data.nodes[0]).index
    train_end = index[int(len(index) * cfg["train_fraction"])]
    rng = np.random.default_rng(cfg["seed"])
    step = timedelta(minutes=data.cfg["grid"]["step_minutes"])
    params = dict(cfg["params"])
    params["loss_per_w"] = _loss_per_w(data, data.nodes, train_end)
    meter = data._meter
    params["meter_sigma"] = {"v": meter.sigma_u, "i": meter.sigma_i, "p": meter.sigma_i}
    hist = int(timedelta(days=params["history_days"]) / step)
    lo_idx, hi_idx = hist + params["baseline_steps"] + 1, int(len(index) * cfg["train_fraction"]) - 13
    values: dict[str, dict[str, list]] = {k: {} for k in STATS}
    frozen_runs: dict[str, list[int]] = {}
    unclean = UncleanSpans.of(data.cfg)          # v4: spans of the clean view that are not clean, never sampled
    for node in data.nodes:
        for _ in range(cfg["windows_per_house"]):
            a = int(rng.integers(lo_idx, hi_idx))
            n = int(rng.integers(cfg["window_steps"][0], cfg["window_steps"][1] + 1))
            if unclean.overlaps(index[a], index[a] + n * step):
                continue
            ctx = Ctx(data, topo, node, index[a], index[a] + n * step, ["v", "p"], dict(params))
            for check, fn in STATS.items():
                if check in ("load_context", "maintenance_window"):      # no clean-data threshold: a calendar
                    continue
                try:
                    st = fn(ctx)
                except ChannelUnavailable:
                    continue             # the boundary meter does not declare what this check reads
                if st is None:
                    continue
                if check == "frozen_run":
                    for col, r in st["stat"].items():
                        frozen_runs.setdefault(col, []).append(r)
                    continue
                values[check].setdefault(node, []).append(float(st["stat"]))
    fpr = cfg["target_fpr"]
    thresholds: dict[str, dict] = {}
    for check, per_node in values.items():
        if not per_node:
            continue
        allv = np.concatenate([np.asarray(v) for v in per_node.values()])
        if check in TWO_SIDED:
            thresholds[check] = {"*": float(np.quantile(np.abs(allv), 1 - fpr))}
        elif check == "neighbour_voltage_consistency":           # one-sided: two neighbours WITH the suspect
            thresholds[check] = {"*": float(np.quantile(allv, 1 - fpr))}
        elif check == "neighbour_pv_consistency":
            thresholds[check] = {"*": float(np.quantile(-allv, 1 - fpr))}         # a shared DROP of PV
        elif check == "replay_match":
            thresholds[check] = {"*": float(np.quantile(allv, fpr)),
                                 **{n: float(np.quantile(v, fpr)) for n, v in per_node.items() if len(v) >= 30}}
        else:
            thresholds[check] = {"*": float(np.quantile(allv, 1 - fpr)),
                                 **{n: float(np.quantile(v, 1 - fpr)) for n, v in per_node.items() if len(v) >= 30}}
    for check, floor in (cfg.get("min_threshold") or {}).items():       # below a meter's own resolution nothing is seen
        if check in thresholds:
            thresholds[check] = {k: max(v, float(floor)) for k, v in thresholds[check].items()}
    thresholds["frozen_run"] = {"*": float(np.quantile(np.concatenate(list(map(np.asarray, frozen_runs.values()))),
                                                       1 - fpr)),
                                **{c: float(np.quantile(r, 1 - fpr)) for c, r in frozen_runs.items()}}
    bundle = {
        "name": cfg["name"], "dataset": data.cfg["source"]["archive_sha256"], "train_end": train_end.isoformat(),
        "target_fpr": fpr, "gate_factor": cfg["gate_factor"], "missing_share": cfg["missing_share"],
        "noise_mde_frac": cfg["noise_mde_frac"], "load_context_q": cfg["load_context_q"],
        "phase_mde": cfg["phase_mde"], "params": params,
        "thresholds": thresholds, "samples": {k: int(sum(len(v) for v in d.values())) for k, d in values.items()},
    }
    body = json.dumps(bundle, sort_keys=True).encode()
    bundle["version"] = "sha256:" + hashlib.sha256(body).hexdigest()
    return bundle


def save(bundle: dict, out: Path | None = None) -> Path:
    out = out or calibration_dir(load_dataset_config())
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"calibration-{bundle['version'][7:19]}.json"
    path.write_text(json.dumps(bundle, indent=1, sort_keys=True), encoding="utf-8")
    (out / "current.json").write_text(json.dumps(bundle, indent=1, sort_keys=True), encoding="utf-8")
    return path


def load_current(out: Path | None = None) -> dict:
    out = out or calibration_dir(load_dataset_config())
    return json.loads((out / "current.json").read_text(encoding="utf-8"))


def build_topology(data: FeederData) -> Topology:
    g = data.cfg["grid"]
    return Topology(g["simbench_code"], data.inventory, feeder_id=g.get("feeder_id", "FDR-1"),
                    upstream_meter_id=g["upstream_meter_id"])


def main() -> None:
    cfg_ds = load_dataset_config()
    data = FeederData.load(cfg_ds)
    bundle = fit_calibration(data, build_topology(data), load_yaml("checks_calibration.yaml"))
    path = save(bundle)
    print(f"{path} written; thresholds: " + json.dumps({k: v["*"] for k, v in bundle["thresholds"].items()}))


if __name__ == "__main__":
    main()
