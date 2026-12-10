"""Score rows with the trained detector.
usage: python predict.py input.csv|parquet [output.csv]
Input: one row per (house, 15-min timestamp) with the 86 columns of feature_columns.json
(extra columns like timestamp/house_id/true_type are kept and ignored by the model; NaN is allowed).
Output: p_normal, p_measurement, p_physical (calibrated), label, confidence (VerdictV1 rules)."""
import sys, json, joblib, numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
M = Path(__file__).parent / "models"
b = joblib.load(M / "calibrator.joblib"); booster = lgb.Booster(model_file=str(M / "lgbm_3class.txt"))
f = sys.argv[1]; df = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
missing = [c for c in b["cols"] if c not in df]
if missing: sys.exit(f"missing {len(missing)} feature columns, e.g. {missing[:8]}")
X = df[b["cols"]].astype("float32")
p = b["cal"].predict_proba(np.log(np.clip(booster.predict(X), 1e-6, 1)))
top = p.argmax(1); srt = np.sort(p, 1)
unres = (p.max(1) < 0.55) | (srt[:, -1] - srt[:, -2] < 0.15)          # abstention rule, TEAM_CONTRACTS 3.A
out = df.copy()
for i, n in enumerate(["p_normal", "p_measurement", "p_physical"]): out[n] = p[:, i].round(4)
out["label"] = np.where(unres, "unresolved", np.array(b["classes"])[top])
out["confidence"] = p.max(1).round(4)   # = probs[label]; for unresolved = max(probs)
show = [c for c in ["timestamp", "house_id", "true_type"] if c in out] + ["p_normal", "p_measurement", "p_physical", "label", "confidence"]
print(out[show].to_string(index=False))
if len(sys.argv) > 2: out.to_csv(sys.argv[2], index=False)
