"""Reference detector at inference: measured data in, VerdictV1 out (TEAM_CONTRACTS §3.A). Never sees a label.

    python -m energymind_services.detector.infer --node house_07 --at 2018-07-14T18:15:00+01:00 --post <agent-url>
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

import energymind_contracts as c

from ..data.feeder_data import FeederData
from ..data.timeline import ReplayTimeline
from ..settings import ROOT, load_yaml
from .features import channel_scores, house_features

LABELS = ["normal", "measurement_problem", "physical_event"]


def relation_checks(w: pd.DataFrame, *, tolerance: float) -> list[c.PhysicsCheckV1]:
    """In-meter relation S = V·I per phase over the window (median residual). A phase without data is unsupported,
    never passed. The tolerance is learned on clean training data (train.relation_tolerance)."""
    out = []
    for ph in ("l1", "l2", "l3"):
        r = (w[f"s_{ph}"] - w[f"v_{ph}"] * w[f"i_{ph}"]).abs() / (w[f"s_{ph}"].abs() + 1)
        res = float(np.nanmedian(r)) if r.notna().any() else float("nan")
        ok = bool(np.isfinite(res))
        out.append(c.PhysicsCheckV1(check_id=f"s_equals_vi_{ph}", supported=ok,
                                    passed=(res <= tolerance) if ok else None,
                                    normalized_residual=round(res, 4) if ok else None))
    return out


class Detector:
    def __init__(self, bundle_dir: Path | None = None):
        work = ROOT / "data" / "work" / "detector"
        bundle_dir = Path(bundle_dir or work / (work / "current.txt").read_text(encoding="utf-8").strip())
        self.meta = json.loads((bundle_dir / "meta.json").read_text(encoding="utf-8"))
        self.booster = lgb.Booster(model_str=(bundle_dir / "model.txt").read_text(encoding="utf-8"))
        self.cfg = load_yaml("detector.yaml")
        policy = yaml.safe_load((ROOT / self.cfg["policy_path"]).read_text(encoding="utf-8"))
        self.abstain_below = float(policy["thresholds"]["abstain_below"])
        self.margin_min = float(policy["thresholds"]["top2_margin_min"])
        self.version = self.meta["version"]
        self._med, self._mad = np.asarray(self.meta["median"]), np.asarray(self.meta["mad"])
        if "relation_tolerance" not in self.meta:
            raise ValueError(f"detector bundle {bundle_dir.name} has no learned relation tolerance: retrain it "
                             "(python -m energymind_services.detector.train)")
        self.relation_tolerance = float(self.meta["relation_tolerance"])
        self._cache: dict[tuple[int, str], pd.DataFrame] = {}

    def features(self, data: FeederData, node: str) -> pd.DataFrame:
        key = (id(data), node)
        if key not in self._cache:
            self._cache[key] = house_features(data.frame(node), w=self.cfg["window_steps"],
                                              b=self.cfg["baseline_steps"])[self.meta["features"]]
        return self._cache[key]

    def probs(self, X: np.ndarray) -> np.ndarray:
        raw = self.booster.predict(X)
        z = np.log(raw + 1e-12) / self.meta["temperature"]
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    def label_of(self, p: np.ndarray) -> tuple[str, float]:
        order = np.argsort(p)[::-1]
        top, second = float(p[order[0]]), float(p[order[1]])
        if top < self.abstain_below or top - second < self.margin_min:
            return "unresolved", top                  # contract: unresolved carries max(probs)
        return LABELS[int(order[0])], top

    def novel(self, x: np.ndarray) -> bool:
        d = np.nanmax(np.abs((x - self._med) / self._mad))
        return bool(d > self.meta["novelty_threshold"])

    def scan(self, data: FeederData, node: str, start=None, end=None) -> pd.DataFrame:
        """Probabilities for every instant of a node (optionally restricted to [start, end))."""
        feats = self.features(data, node)
        if start is not None:
            feats = feats[(feats.index >= pd.Timestamp(start)) & (feats.index < pd.Timestamp(end))]
        p = self.probs(feats.to_numpy(float))
        return pd.DataFrame(p, index=feats.index, columns=LABELS)

    def verdict(self, data: FeederData, node: str, at: pd.Timestamp, *, timeline: ReplayTimeline,
                incident_hint: str = "pending", window: c.WindowManifest | None = None) -> c.VerdictV1:
        feats = self.features(data, node)
        at = pd.Timestamp(at)
        i = feats.index.searchsorted(at, "right") - 1
        x = feats.iloc[i].to_numpy(float)
        p = self.probs(x[None, :])[0]
        label, conf = self.label_of(p)
        if label != "unresolved":
            conf = float(p[LABELS.index(label)])
        step = timedelta(minutes=data.cfg["grid"]["step_minutes"])
        end_data = feats.index[i] + step
        start_data = end_data - self.cfg["window_steps"] * step
        scores = channel_scores(feats.iloc[[i]]).iloc[0]
        # every channel family that moved beyond noise: dropping one (e.g. v in a sag, where i moves as much) would
        # hide a cause from the agent
        channels = [q for q in scores.sort_values(ascending=False).index if scores[q] > 0.02] or ["p"]
        w = data.window(node, start_data, end_data)
        missing = float(w[["v", "p"]].isna().mean().mean()) if len(w) else 1.0
        checks = relation_checks(w, tolerance=self.relation_tolerance)
        start_live, end_live = timeline.to_live(start_data.to_pydatetime()), timeline.to_live(end_data.to_pydatetime())
        run = "M-" + hashlib.sha256(f"{self.version}|{node}|{end_live.isoformat()}".encode()).hexdigest()[:10]
        probs = [round(float(x), 6) for x in p]
        probs[int(np.argmax(probs))] += round(1 - sum(probs), 6)        # exact sum to 1 after rounding
        if label == "unresolved":
            conf = max(probs)
        else:
            conf = probs[LABELS.index(label)]
        return c.VerdictV1(
            incident_id=incident_hint, node_id=node, start=start_live, end=end_live, probs=probs, label=label,
            confidence=conf, channels=channels, physics_checks=checks,
            model_version=f"reference-detector:{self.version[7:19]}", policy_version="from-policy-file",
            window_id=window.window_id if window else "", content_hash=window.content_hash if window else "",
            model_run_id=run, evidence_ids=[f"E-{run}"], novel_regime=self.novel(x),
            confidence_components=c.ConfidenceComponents(surprise=round(1 - float(p[0]), 4), cause=round(float(np.max(p)), 4),
                                                         localisation=None, inputs=round(1 - missing, 4)))
