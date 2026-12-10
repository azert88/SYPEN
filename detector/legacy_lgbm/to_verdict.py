"""Convert detector output into VerdictV1 JSON (TEAM_CONTRACTS 3.A / MESSAGES.md section A).
usage: python to_verdict.py input.csv|parquet verdicts.json [--tz UTC|+01:00] [--top-features]
One verdict per input row (= one house, one 15-min window). Timestamps in the data are naive;
they are tagged with --tz (default UTC); the agent also accepts source_tz in the POST body.
NOT validated with `python -m energymind_contracts.check` (package not available to the author): please run it."""
import sys, json, hashlib, joblib, numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
from datetime import timedelta, timezone
M = Path(__file__).parent / "models"
MODEL_VERSION = "lgbm-3class-v1"; MODEL_RUN_ID = "run-1"
b = joblib.load(M / "calibrator.joblib"); booster = lgb.Booster(model_file=str(M / "lgbm_3class.txt"))

def score(df):
    X = df[b["cols"]].astype("float32")
    p = b["cal"].predict_proba(np.log(np.clip(booster.predict(X), 1e-6, 1)))
    p = np.round(p, 4); p = p / p.sum(1, keepdims=True)   # sums to 1 (+-1e-3 allowed)
    return X, np.round(p, 6)

def build(df, tz=timezone.utc, top_features=None):
    X, P = score(df); out = []
    for i, (_, r) in enumerate(df.iterrows()):
        p = P[i]; srt = np.sort(p); top = int(p.argmax())
        unres = p.max() < 0.55 or (srt[-1] - srt[-2]) < 0.15       # abstention rule
        label = "unresolved" if unres else b["classes"][top]
        start = pd.Timestamp(r["timestamp"]).to_pydatetime()
        start = start.replace(tzinfo=tz) if start.tzinfo is None else start
        end = start + timedelta(minutes=15)
        h = hashlib.sha256(X.iloc[i].round(6).to_json().encode()).hexdigest()
        out.append({
            "incident_id": f"I-{r['house_id']}-{start:%Y%m%dT%H%M}",
            "node_id": str(r["house_id"]),
            "start": start.isoformat(), "end": end.isoformat(),
            "probs": [float(x) for x in p], "label": label,
            "confidence": float(p.max() if unres else p[top]),     # == probs[label]
            "channels": [], "top_features": (top_features[i] if top_features else []), "physics_checks": [], "hypotheses": [], "missing": [],
            "window_id": f"W-{r['house_id']}-{start:%Y%m%dT%H%M}",
            "content_hash": "sha256:" + h, "model_run_id": MODEL_RUN_ID, "model_version": MODEL_VERSION,
            "topology_snapshot_id": "", "evidence_ids": [], "contradiction_ids": [],
            "novel_regime": None})
    return out

if __name__ == "__main__":
    f = sys.argv[1]; df = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
    tz = timezone.utc
    if "--tz" in sys.argv:
        s = sys.argv[sys.argv.index("--tz") + 1]
        if s != "UTC": sg = 1 if s[0] == "+" else -1; hh, mm = s[1:].split(":"); tz = timezone(sg * timedelta(hours=int(hh), minutes=int(mm)))
    tf = None
    if "--top-features" in sys.argv:                      # SHAP top-5 per row (needs shap): slower
        import explain; tf = explain.shap_top_features(df, 5)
    v = build(df, tz, tf); json.dump(v, open(sys.argv[2], "w"), indent=2); print(f"{len(v)} verdicts -> {sys.argv[2]}")
