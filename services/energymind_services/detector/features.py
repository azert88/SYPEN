"""Local features of a house, computed for every instant at once (each row = the window ENDING at that instant, past
data only). Physics residuals first, as in the report's detector v1: a faulty sensor breaks a relation, a real event
keeps them all. No label, no ground truth, no neighbour (the feeder context is the agent's job).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PHASES = ("l1", "l2", "l3")
BASE = ("v", "i", "p", "q", "s")


def house_features(f: pd.DataFrame, *, w: int, b: int) -> pd.DataFrame:
    out = {}
    eps = 1e-6
    for q in BASE:
        x = f[q]
        mw = x.rolling(w, min_periods=1).median()
        mb = x.shift(w).rolling(b, min_periods=max(1, b // 2)).median()
        yd = x.shift(96).rolling(w, min_periods=1).median()
        out[f"rel_{q}"] = (mw - mb) / (mb.abs() + eps)
        out[f"rely_{q}"] = (mw - yd) / (yd.abs() + eps)
        d2 = x.diff().diff().abs()
        out[f"noise_{q}"] = d2.rolling(w, min_periods=1).median() / (d2.shift(w).rolling(b, min_periods=2).median() + eps)
        same = (x.diff() == 0).astype(float)
        out[f"frozen_{q}"] = same.rolling(w, min_periods=1).sum()
        out[f"miss_{q}"] = x.isna().astype(float).rolling(w, min_periods=1).mean()
    for ph in PHASES:
        s, v, i = f[f"s_{ph}"], f[f"v_{ph}"], f[f"i_{ph}"]
        out[f"res_s_vi_{ph}"] = ((s - v * i).abs() / (s.abs() + 1.0)).rolling(w, min_periods=1).median()
        out[f"rel_v_{ph}"] = (v.rolling(w, min_periods=1).median() / (v.shift(w).rolling(b, min_periods=2).median() + eps)) - 1
    ib = f[[f"i_{ph}" for ph in PHASES]]
    unb = (ib.max(axis=1) - ib.min(axis=1)) / (ib.mean(axis=1) + eps)
    out["unbalance"] = unb.rolling(w, min_periods=1).median()
    out["d_unbalance"] = out["unbalance"] - unb.shift(w).rolling(b, min_periods=2).median()
    out["pf"] = f["pf"].rolling(w, min_periods=1).median()
    out["d_pf"] = out["pf"] - f["pf"].shift(w).rolling(b, min_periods=2).median()
    out["pv"] = f["pv"].rolling(w, min_periods=1).median() if "pv" in f else 0.0
    out["level_p"] = f["p"].rolling(w, min_periods=1).median()
    minutes = f.index.hour * 60 + f.index.minute
    out["tod_sin"] = np.sin(2 * np.pi * minutes / 1440)
    out["tod_cos"] = np.cos(2 * np.pi * minutes / 1440)
    feats = pd.DataFrame(out, index=f.index)
    return feats.replace([np.inf, -np.inf], np.nan).clip(-1e3, 1e3)


def channel_scores(feats: pd.DataFrame) -> pd.DataFrame:
    """How strongly each channel family moved (for the verdict's `channels`)."""
    return pd.DataFrame({q: feats[f"rel_{q}"].abs().fillna(0) + feats[f"miss_{q}"].fillna(0)
                         + (feats[f"frozen_{q}"] >= 2).astype(float) for q in ("v", "i", "p")}, index=feats.index)
