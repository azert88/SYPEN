"""The v4 detector (the teammate's improve_xgb final model) behind the interface our runtime calls on a bundle:
CFG, LABELS, INFO, Detector (model, th, _matrix, predict_proba_full) and combine. One XGBoost (multi:softprob, normal +
14 labels), weights in model/model.json (xgboost's own format, exported from their final.joblib: no pickle here),
per-label thresholds tuned on validation, and their optional review band: a step whose strongest label is within
abstention_delta of its threshold is flagged `review` (a human check is advised)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "model" / "model_config.json").read_text(encoding="utf-8"))
INFO = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
LABELS: list[str] = CFG["labels"]
PRIORITY = {"battery_discharge_failure", "localized_grid_outage", "transformer_overload",
            "sustained_undervoltage", "falsified_replay"}


def load_model():
    import xgboost as xgb
    b = xgb.Booster()
    b.load_model(str(HERE / "model" / "model.json"))
    return b


class Detector:
    def __init__(self):
        self.model = load_model()
        self.features: list[str] = CFG["features"]
        self.th = np.asarray(CFG["thresholds"], np.float64)
        self.T = float(CFG.get("temperature") or 1.0)
        self.delta = float(CFG.get("abstention_delta") or 0.0)

    def _matrix(self, F: pd.DataFrame) -> np.ndarray:
        return F.reindex(columns=self.features).to_numpy(np.float32)   # grid-only house: PV/battery columns NaN

    def predict_proba_full(self, X) -> np.ndarray:
        """normal + 14 labels, softmax of the margin over the temperature (as their Detector.predict_X)."""
        import xgboost as xgb
        z = self.model.predict(xgb.DMatrix(np.asarray(X, np.float32), missing=np.nan), output_margin=True,
                               iteration_range=(0, int(CFG["n_trees_used"])))
        z = np.asarray(z, np.float64).reshape(len(z), -1) / self.T
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)


def combine(keys: pd.DataFrame, P: np.ndarray, th: np.ndarray, delta: float = float(CFG.get("abstention_delta") or 0.0)
            ) -> pd.DataFrame:
    """The same output columns as the v3 bundle's combine, plus `review` (their review band)."""
    on_all = P >= th[None, :]
    out = keys.copy()
    labs, prim, conf, cat, act, hum = [], [], [], [], [], []
    for i in range(len(P)):
        on = np.where(on_all[i])[0]
        on = on[np.argsort(-P[i, on])][:2]
        if len(on) == 0:
            labs.append("normal"); prim.append("normal"); conf.append(float(1 - P[i].max())); cat.append("normal")
            act.append("none"); hum.append("")
            continue
        names = [LABELS[j] for j in on]
        labs.append("|".join(names)); prim.append(names[0]); conf.append(float(P[i, on[0]]))
        cat.append(" + ".join(sorted({INFO[n]["category_text"] for n in names})))
        if len(names) == 2 or P[i, on[0]] < 0.7:
            act.append("UNCLEAR CASE (two anomalies or low confidence): flag, log, notify -> human decides. "
                       + " / ".join(f"{n}: {INFO[n]['agent_action']}" for n in names))
        else:
            act.append(("[HIGH] " if names[0] in PRIORITY else "") + INFO[names[0]]["agent_action"])
        hum.append(" / ".join(INFO[n]["human_decision"] for n in names))
    out["anomalies"], out["n_anomalies"] = labs, on_all.sum(1).clip(max=2)
    out["primary_anomaly"], out["confidence"], out["category"] = prim, np.round(conf, 3), cat
    out["agent_action"], out["needs_human"] = act, hum
    s = (P / th[None, :]).max(1)
    out["review"] = ((s >= 1 / (1 + delta)) & (s < 1 + delta)).astype(np.int8) if delta else 0
    for j, lab in enumerate(LABELS):
        out[f"p_{lab}"] = np.round(P[:, j], 4)
    return out
