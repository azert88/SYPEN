"""Explanation worker for the EnergyMind detector (TEAM_CONTRACTS 3.B): SHAP + LIME -> ExplanationArtifact JSON.

usage:
  python explain.py input.csv|parquet artifacts.json [--methods shap,lime] [--topk 10] [--rows 0,5,7]
  python explain.py --global input.csv outdir          # global SHAP importance (csv + png)

One ExplanationArtifact per (row, method). The explained target is the class the detector chose
(for `unresolved`, the class with the highest probability). incident_id / input_hash match to_verdict.py,
so an artifact can be joined to its verdict.
SHAP explains the RAW LightGBM log-odds (before calibration); LIME explains the CALIBRATED probability
(what the agent sees). Neither is proof of a physical cause (contract 3.B, report 7.3).
Not validated with `python -m energymind_contracts.check ExplanationArtifact` (package unavailable to the author)."""
import sys, json, hashlib, warnings
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd, joblib, lightgbm as lgb

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
M = HERE / "models"
MODEL_RUN_ID = "run-1"                      # keep identical to to_verdict.py
SHAP_VERSION = LIME_VERSION = None
_cal = joblib.load(M / "calibrator.joblib")
CAL, COLS, CLASSES = _cal["cal"], _cal["cols"], _cal["classes"]
BOOSTER = lgb.Booster(model_file=str(M / "lgbm_3class.txt"))
BG = pd.read_parquet(M / "background_train_sample.parquet")[COLS].astype("float64")
MEDIAN = BG.median().fillna(0.0)


def probs(X):
    """Calibrated probabilities, same pipeline as predict.py."""
    r = BOOSTER.predict(np.asarray(X, dtype="float32"))
    return CAL.predict_proba(np.log(np.clip(r, 1e-6, 1)))


def _chosen(p):
    """(class index explained, label) with the abstention rule of TEAM_CONTRACTS 3.A."""
    s = np.sort(p); k = int(p.argmax())
    unres = p.max() < 0.55 or (s[-1] - s[-2]) < 0.15
    return k, ("unresolved" if unres else CLASSES[k])


def _row_hash(x):  # identical to to_verdict.py (content_hash of the feature row)
    return "sha256:" + hashlib.sha256(pd.Series(np.asarray(x, "float32"), index=COLS).round(6).to_json().encode()).hexdigest()


# ---------------------------------------------------------------- SHAP
_SHAP = None
def shap_values(X, cls):
    """TreeSHAP values of the raw log-odds of class `cls`; returns (values[n, f], base_value)."""
    global _SHAP, SHAP_VERSION
    import shap
    if _SHAP is None:
        _SHAP = shap.TreeExplainer(BOOSTER); SHAP_VERSION = shap.__version__
    sv = _SHAP.shap_values(np.asarray(X, dtype="float32"))
    ev = np.atleast_1d(_SHAP.expected_value)
    if isinstance(sv, list):  sv = np.stack(sv, -1)          # older shap: list per class
    return sv[:, :, cls], float(ev[cls])


def explain_shap(x, cls, topk, rng):
    sv, base = shap_values(x[None, :], cls)
    sv = sv[0]
    raw = BOOSTER.predict(np.asarray(x[None, :], dtype="float32"), raw_score=True)[0, cls]
    err = abs(sv.sum() + base - raw)
    fidelity = float(max(0.0, 1.0 - min(1.0, err / max(1.0, abs(raw)))))   # additivity of TreeSHAP (~1.0)
    top = np.argsort(-np.abs(sv))[:topk]
    # stability: top-k overlap (Jaccard) when the row is perturbed by 1% relative gaussian noise (5 draws)
    js = []
    for _ in range(5):
        xn = x * (1 + rng.normal(0, 0.01, x.shape))
        s2, _ = shap_values(xn[None, :], cls)
        t2 = set(np.argsort(-np.abs(s2[0]))[:topk]); js.append(len(t2 & set(top)) / len(t2 | set(top)))
    return [(COLS[i], float(sv[i])) for i in top], fidelity, float(np.mean(js)), \
        f"TreeSHAP, tree_path_dependent (training cover of the train_balanced set); base value {base:.3f} log-odds of '{CLASSES[cls]}'"


# ---------------------------------------------------------------- LIME
_LIME = None
def explain_lime(x, cls, topk, nsamples=2000):
    global _LIME, LIME_VERSION
    import lime, lime.lime_tabular as lt
    LIME_VERSION = getattr(lime, "__version__", "0.2.0.1")
    xf = np.where(np.isnan(x), MEDIAN.values, x)            # LIME cannot take NaN: median-imputed
    # calibrated probabilities saturate at 0/1 near most rows (LIME then sees a constant): explain the
    # calibrated log-odds of the target class instead (regression mode)
    logit_fn = lambda Z: (lambda p: np.log(p / (1 - p)))(np.clip(probs(Z)[:, cls], 1e-6, 1 - 1e-6))
    runs, scores, ex0 = [], [], None
    for seed in (0, 1, 2):                                  # 3 seeds -> stability
        e = lt.LimeTabularExplainer(BG.fillna(MEDIAN).values, feature_names=COLS, class_names=CLASSES,
                                    mode="regression", discretize_continuous=True, random_state=seed, kernel_width=1.5)
        ex = e.explain_instance(xf, logit_fn, num_features=topk, num_samples=nsamples)
        runs.append(set(i for i, _ in ex.as_map()[1])); scores.append(float(ex.score))
        if seed == 0: ex0 = ex
    jac = [len(a & b) / len(a | b) for i, a in enumerate(runs) for b in runs[i + 1:]]
    attrs = [(name, float(w)) for name, w in ex0.as_list()]   # readable rules, e.g. "P_residual_rel > 0.3"
    return attrs, float(np.clip(np.mean(scores), 0, 1)), float(np.mean(jac)), \
        f"LIME tabular (kernel width 1.5), {nsamples} perturbed samples drawn around the training distribution (1500-row train_balanced sample); weights are on the calibrated log-odds of '{CLASSES[cls]}'"


# ---------------------------------------------------------------- artifacts
LIMITS = {
    "shap": ["relative to the stated background (training cover); not proof of a physical cause",
             "explains the raw LightGBM log-odds, before calibration",
             "attributions are additive per feature and ignore interactions between features",
             "rolling features (…_mean_8, …_trend_96) summarise past windows, not only this timestamp"],
    "lime": ["local linear approximation: valid only near this row; fidelity is the local R2 (typically 0.2-0.5: the model is step-like, so trust SHAP for the exact attribution and LIME as a readable rule view)",
             "NaN features are median-imputed for LIME (the model itself handles NaN natively)",
             "weights are on discretised feature ranges and can change between random seeds (see stability)",
             "not proof of a physical cause"],
}


def make_artifact(row, x, method, topk, rng, pr):
    cls, label = _chosen(pr)
    fn = explain_shap if method == "shap" else explain_lime
    attrs, fid, stab, bg = fn(x, cls, topk, rng) if method == "shap" else fn(x, cls, topk)
    start = pd.Timestamp(row["timestamp"])
    inc = f"I-{row['house_id']}-{start:%Y%m%dT%H%M}"
    return {
        "artifact_id": f"X-{inc}-{method}", "incident_id": inc, "node_id": str(row["house_id"]),
        "model_run_id": MODEL_RUN_ID, "method": method,
        "method_version": f"{method}-{SHAP_VERSION if method == 'shap' else LIME_VERSION}",
        "target": CLASSES[cls] if label != "unresolved" else f"{CLASSES[cls]} (detector label: unresolved)",
        "attributions": [{"feature": f, "contribution": round(c, 6)} for f, c in attrs],
        "background": bg, "fidelity": round(fid, 4), "stability": round(stab, 4),
        "limits": LIMITS[method], "input_hash": _row_hash(x),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def run(df, methods=("shap", "lime"), topk=10, rows=None):
    rng = np.random.default_rng(0)
    X = df[COLS].astype("float64").values
    P = probs(X)
    idx = range(len(df)) if rows is None else rows
    out = []
    for i in idx:
        for m in methods:
            out.append(make_artifact(df.iloc[i], X[i], m, topk, rng, P[i]))
    return out


def shap_top_features(df, k=5):
    """[{feature, contribution}] per row for VerdictV1.top_features (SHAP, chosen class)."""
    X = df[COLS].astype("float64").values; P = probs(X); out = []
    for i in range(len(df)):
        cls, _ = _chosen(P[i]); sv, _b = shap_values(X[i:i + 1], cls)
        t = np.argsort(-np.abs(sv[0]))[:k]
        out.append([{"feature": COLS[j], "contribution": round(float(sv[0][j]), 6)} for j in t])
    return out


def global_importance(df, outdir):
    """Mean |SHAP| per feature and class on the given rows (csv + png)."""
    import shap
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    X = df[COLS].astype("float32").values
    sv = shap.TreeExplainer(BOOSTER).shap_values(X)
    sv = np.stack(sv, -1) if isinstance(sv, list) else sv
    imp = pd.DataFrame(np.abs(sv).mean(0), index=COLS, columns=CLASSES)
    imp["mean_all"] = imp.mean(1); imp = imp.sort_values("mean_all", ascending=False)
    imp.round(5).to_csv(outdir / "shap_global_importance.csv")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t = imp.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(8, 7)); left = np.zeros(len(t))
    for c, col in zip(CLASSES, ["#4c78a8", "#e45756", "#f58518"]):
        ax.barh(t.index, t[c], left=left, label=c, color=col); left += t[c].values
    ax.set_xlabel("mean |SHAP| (raw log-odds)"); ax.set_title(f"Top 20 features, global SHAP (n={len(df)} rows)")
    ax.legend(); fig.tight_layout(); fig.savefig(outdir / "shap_global_importance.png", dpi=140)
    return imp


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    def opt(name, default):
        return a[a.index(name) + 1] if name in a else default
    if a[0] == "--global":
        f = a[1]; df = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
        print(global_importance(df, a[2]).head(15).round(4)); sys.exit()
    f = a[0]; df = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
    miss = [c for c in COLS if c not in df]
    if miss: sys.exit(f"missing {len(miss)} feature columns, e.g. {miss[:8]}")
    methods = opt("--methods", "shap,lime").split(","); topk = int(opt("--topk", 10))
    rows = [int(i) for i in opt("--rows", "").split(",")] if "--rows" in a else None
    art = run(df, methods, topk, rows)
    json.dump(art, open(a[1], "w"), indent=2); print(f"{len(art)} artifacts -> {a[1]}")
