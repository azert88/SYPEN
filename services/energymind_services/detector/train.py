"""Train the reference detector on a physically consistent scenario set (offline; the detector owner's job).

    python -m energymind_services.detector.train            # -> data/work/detector/<version>/ + results/services/reference_detector.json

Report 6.2 protocol: split by time 60/15/25 with a purge, whole houses held out, temperature scaling on the
calibration slice, event-level scoring. These numbers describe a STAND-IN, never a Goal 1 result.
"""
from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from ..benchmark.scenarios import Generator, Incident, read_labels, write_set
from ..data.feeder_data import FeederData
from ..data.scenario_view import load_measured
from ..settings import RESULTS_DIR, ROOT, load_dataset_config, load_yaml
from .features import house_features

WORK = ROOT / "data" / "work"
CLASS_OF = {"measurement": 1, "physical": 2, "benign": 0}


def build_training_set(data: FeederData, cfg: dict, seed: int) -> Path:
    out = WORK / "scenarios" / f"train-{seed}"
    if (out / "measured" / "manifest.json").exists():
        return out
    scn = {**load_yaml("scenarios.yaml"), "rate_per_day": cfg["train_rate_per_day"]}
    gen = Generator(data, scn)
    index = data.frame(data.nodes[0]).index
    incs = gen.plan(seed, start=index[0], end=index[-1])
    applied, kept = gen.generate(incs)
    write_set(out, applied, kept, {"seed": seed, "purpose": "detector training", "rate_per_day": cfg["train_rate_per_day"]})
    return out


def label_series(index: pd.DatetimeIndex, incidents: list[Incident], node: str, w: int, step: timedelta) -> np.ndarray:
    """Class of each instant's window: an incident covering at least half of the window's steps on this node."""
    y = np.zeros(len(index), dtype=int)
    cover = np.zeros(len(index))
    for inc in incidents:
        if inc.dropped or node not in (inc.affected_nodes or [inc.node]):
            continue
        a, b = index.searchsorted(pd.Timestamp(inc.start)), index.searchsorted(pd.Timestamp(inc.end))
        hit = np.zeros(len(index))
        hit[a:b] = 1
        frac = pd.Series(hit).rolling(w, min_periods=1).mean().to_numpy()
        cls = CLASS_OF[inc.family]
        better = frac >= 0.5
        y[better & (frac > cover)] = cls
        cover = np.maximum(cover, frac * better)
    return y


def _split(n: int, fr, purge: int):
    b1, b2 = int(n * fr[0]), int(n * (fr[0] + fr[1]))
    r = np.arange(n)
    return r < b1 - purge, (r >= b1 + purge) & (r < b2 - purge), r >= b2 + purge


def fit_temperature(logp: np.ndarray, y: np.ndarray) -> float:
    def nll(t):
        z = logp / t
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        return -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))
    return float(minimize_scalar(nll, bounds=(0.2, 10.0), method="bounded").x)


def relation_tolerance(frames, *, train_fraction: float, window: int, margin: float) -> float:
    """Tolerance of the S = V·I relation: the worst window-median residual seen on the CLEAN training slice of every
    house, times a margin. A violation therefore never happened on clean training data; the test slice is unseen."""
    worst = 0.0
    for f in frames:
        head = f.iloc[:int(len(f) * train_fraction)]
        for ph in ("l1", "l2", "l3"):
            r = (head[f"s_{ph}"] - head[f"v_{ph}"] * head[f"i_{ph}"]).abs() / (head[f"s_{ph}"].abs() + 1)
            m = r.rolling(window).median().max()
            if np.isfinite(m):
                worst = max(worst, float(m))
    return round(margin * worst, 6)


def train(seed: int = 101) -> dict:
    cfg = load_yaml("detector.yaml")
    ds = load_dataset_config()
    clean = FeederData.load(ds)
    set_dir = build_training_set(clean, cfg, seed)
    view = load_measured(clean, set_dir)
    labels = read_labels(set_dir)
    step = timedelta(minutes=ds["grid"]["step_minutes"])
    rng = np.random.default_rng(seed)
    X_tr, y_tr, X_ca, y_ca = [], [], [], []
    names = None
    for node in view.nodes:
        f = view.frame(node)
        feats = house_features(f, w=cfg["window_steps"], b=cfg["baseline_steps"])
        names = list(feats.columns)
        y = label_series(f.index, labels, node, cfg["window_steps"], step)
        tr, ca, _ = _split(len(f), cfg["split"], cfg["purge_steps"])
        if node in cfg["held_out_houses"]:
            continue
        for mask, X_out, y_out in ((tr, X_tr, y_tr), (ca, X_ca, y_ca)):
            pos = np.flatnonzero(mask & (y > 0))
            neg = np.flatnonzero(mask & (y == 0))
            neg = rng.choice(neg, size=min(len(neg), max(len(pos), 50) * cfg["negatives_per_positive"]), replace=False)
            idx = np.concatenate([pos, neg])
            X_out.append(feats.iloc[idx].to_numpy(float))
            y_out.append(y[idx])
    X_tr, y_tr = np.vstack(X_tr), np.concatenate(y_tr)
    X_ca, y_ca = np.vstack(X_ca), np.concatenate(y_ca)
    model = lgb.LGBMClassifier(objective="multiclass", num_class=3, verbose=-1, **cfg["lightgbm"])
    model.fit(X_tr, y_tr)
    T = fit_temperature(np.log(model.predict_proba(X_ca) + 1e-12), y_ca)
    med = np.nanmedian(X_tr, axis=0)
    mad = np.nanmedian(np.abs(X_tr - med), axis=0) + 1e-9
    dist = np.nanmax(np.abs((X_tr[y_tr == 0] - med) / mad), axis=1)
    novelty = float(np.nanquantile(dist, cfg["novelty_quantile"]))
    rel_tol = relation_tolerance((clean.frame(n) for n in clean.nodes), train_fraction=cfg["split"][0],
                                 window=cfg["window_steps"], margin=cfg["relation_margin"])
    meta = {"name": cfg["name"], "seed": seed, "temperature": T, "relation_tolerance": rel_tol, "features": names, "median": med.tolist(),
            "mad": mad.tolist(), "novelty_threshold": novelty, "training_set": str(set_dir.relative_to(ROOT)),
            "n_train": int(len(y_tr)), "n_calib": int(len(y_ca)), "classes": ["normal", "measurement_problem",
                                                                               "physical_event"]}
    body = model.booster_.model_to_string()
    version = "sha256:" + hashlib.sha256((body + json.dumps(meta, sort_keys=True)).encode()).hexdigest()
    out = WORK / "detector" / version[7:19]
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.txt").write_text(body, encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({**meta, "version": version}, indent=1), encoding="utf-8")
    (WORK / "detector" / "current.txt").write_text(version[7:19], encoding="utf-8")
    return {**meta, "version": version, "dir": str(out)}


def main() -> None:
    meta = train()
    print("trained", meta["version"], "T =", round(meta["temperature"], 3), "train rows", meta["n_train"])
    from .evaluate import evaluate_detector
    report = evaluate_detector()
    out = RESULTS_DIR / "reference_detector.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()
