"""Event-level scoring of the reference detector on the TEST part of the year (report 6.2 protocol, scorer only)."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from ..benchmark.scenarios import read_labels
from ..data.feeder_data import FeederData
from ..data.scenario_view import load_measured
from ..settings import ROOT, load_dataset_config, load_yaml
from .infer import LABELS, Detector


def _segments(flags: np.ndarray, gap: int) -> list[tuple[int, int]]:
    segs, start, last = [], None, None
    for k in np.flatnonzero(flags):
        if start is None:
            start = last = k
        elif k - last <= gap:
            last = k
        else:
            segs.append((start, last + 1))
            start = last = k
    if start is not None:
        segs.append((start, last + 1))
    return segs


def evaluate_detector(set_dir=None) -> dict:
    cfg = load_yaml("detector.yaml")
    ds = load_dataset_config()
    det = Detector()
    clean = FeederData.load(ds)
    set_dir = set_dir or ROOT / det.meta["training_set"]
    view = load_measured(clean, set_dir)
    labels = read_labels(set_dir)
    step = timedelta(minutes=ds["grid"]["step_minutes"])
    tol = pd.Timedelta(minutes=15)
    out = {"in_house": {"tp": {1: 0, 2: 0}, "fn": {1: 0, 2: 0}, "fp": {1: 0, 2: 0}, "days": 0.0, "benign_alarm": [0, 0]},
           "held_out": {"tp": {1: 0, 2: 0}, "fn": {1: 0, 2: 0}, "fp": {1: 0, 2: 0}, "days": 0.0, "benign_alarm": [0, 0]}}
    for node in view.nodes:
        group = out["held_out" if node in cfg["held_out_houses"] else "in_house"]
        idx = view.frame(node).index
        test_start = idx[int(len(idx) * (cfg["split"][0] + cfg["split"][1])) + cfg["purge_steps"]]
        probs = det.scan(view, node, test_start, idx[-1] + step)
        lab = np.array([det.label_of(p)[0] for p in probs.to_numpy()])
        group["days"] += len(probs) * step / timedelta(days=1)
        evs = [i for i in labels if not i.dropped and node in (i.affected_nodes or [i.node])
               and pd.Timestamp(i.start) >= test_start]
        for cls in (1, 2):
            name = LABELS[cls]
            segs = _segments(lab == name, cfg["alert_merge_steps"])
            matched = set()
            for inc in evs:
                if {"measurement": 1, "physical": 2}.get(inc.family) != cls:
                    continue
                s, e = pd.Timestamp(inc.start) - tol, pd.Timestamp(inc.end) + tol
                hit = [k for k, (a, b) in enumerate(segs) if probs.index[a] < e and probs.index[b - 1] >= s]
                if hit:
                    group["tp"][cls] += 1
                    matched |= set(hit)
                else:
                    group["fn"][cls] += 1
            group["fp"][cls] += len(segs) - len(matched)
        for inc in evs:
            if inc.family == "benign":
                s, e = pd.Timestamp(inc.start), pd.Timestamp(inc.end)
                window = lab[(probs.index >= s) & (probs.index < e)]
                group["benign_alarm"][0] += int(any(x in ("measurement_problem", "physical_event") for x in window))
                group["benign_alarm"][1] += 1
    summary = {}
    for g, d in out.items():
        res = {}
        for cls in (1, 2):
            tp, fn, fp = d["tp"][cls], d["fn"][cls], d["fp"][cls]
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            res[LABELS[cls]] = {"precision": round(p, 3), "recall": round(r, 3),
                                "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}
        res["event_macro_f1"] = round(np.mean([res[LABELS[k]]["f1"] for k in (1, 2)]), 3)
        res["false_alarms_per_day"] = round(sum(d["fp"].values()) / max(d["days"], 1e-9), 3)
        b = d["benign_alarm"]
        res["benign_alarm_rate"] = round(b[0] / b[1], 3) if b[1] else None
        summary[g] = res
    return {"detector": det.version, "note": "STAND-IN detector on physically consistent injected incidents; "
            "not a Goal 1 result", "summary": summary, "raw": out}
