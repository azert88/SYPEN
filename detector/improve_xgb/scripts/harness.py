"""improve_xgb - the shared harness. Every step (00..06) builds its data, trains and measures with THIS code, so the
numbers of different steps are directly comparable.

Protocol (identical to v4, and never relaxed here):
  * train  = the 18 training blocks (balanced exactly as v4: every anomalous row + a down-sample of normal rows)
  * val    = blocks 6, 12, 19, 24 (whole 14-day blocks - never a random split of steps). Used for early stopping, for
             threshold tuning, and for EVERY design decision of steps 1-5.
  * test   = blocks 3, 9, 16, 22. Not read by steps 0-5 at all. Read once, by 06_final_test.py.
"""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from common import D_INJ, D_REF, HOUSES, LABELS
from features_lib import build_single_house_features
from ml_common import copy_transform, decide, event_metrics, point_metrics, tune_thresholds

warnings.filterwarnings("ignore")

K = len(LABELS) + 1                       # class 0 = normal, class j+1 = label j  (v4's "copy" multi-class scheme)
CHANCE_MULTIPLE, PR_AUC_FLOOR = 3.0, 0.03  # v4's label gate (05b_single_house_model.py), unchanged
SNR_BINS = [0, 2, 5, 10, 20, 50, np.inf]
SNR_NAMES = ["<2", "2-5", "5-10", "10-20", "20-50", ">50"]

# v4's XGBoost, exactly as energymind_v4/scripts/05_benchmark_single_models.make("xgboost")
BASE_PARAMS = dict(objective="multi:softprob", n_estimators=1500, learning_rate=0.08, max_depth=8, subsample=0.8,
                   colsample_bytree=0.7, tree_method="hist", n_jobs=6, early_stopping_rounds=50, eval_metric="mlogloss")


# ======================================================================================================== data
def build_data(extra=None, verbose=True):
    """Line-for-line the same as energymind_v4/scripts/05b_single_house_model.build_data(), with one hook:
    `extra(X)` may append columns computed on each house's FULL, continuous yearly series, before any split or
    sub-sampling. The hard-negative flag is carried alongside but is NOT a feature (feats is taken from X only)."""
    t0 = time.time()
    tm = pd.read_parquet(D_INJ / "transformer_meter.parquet")
    X = pd.concat([build_single_house_features(pd.read_parquet(D_INJ / "measured" / f"{h}.parquet"), tm, h,
                                               refs=pd.read_csv(D_REF / f"{h}.csv", parse_dates=["timestamp"]))
                   for h in HOUSES], ignore_index=True)
    if extra is not None:
        X = extra(X)
    feats = [c for c in X.columns if c not in ("timestamp", "house_id")]
    X[feats] = X[feats].astype(np.float32)
    lab = pd.read_parquet(D_INJ / "labels.parquet")
    assert (X.timestamp.values == lab.timestamp.values).all() and (X.house_id.values == lab.house_id.values).all()
    D = pd.concat([X, lab[LABELS + ["n_labels", "event_id_1", "event_id_2", "split", "hard_negative", "hn_kind"]]
                   .reset_index(drop=True)], axis=1)
    del X, lab
    D["is_anomaly"] = (D.n_labels > 0).astype(np.int8)
    tr = D[D.split == "train"]
    an, no = tr[tr.is_anomaly == 1], tr[tr.is_anomaly == 0]
    keep = [g.sample(n=min(len(g), max(int((an.house_type_A == t).sum()), 8000)), random_state=11)
            for t, g in no.groupby(no.house_type_A)]
    train = pd.concat([an] + keep).sort_values(["house_id", "timestamp"]).reset_index(drop=True)
    cnt = train[LABELS].sum()
    wl = np.clip(cnt.median() / cnt.clip(lower=1), 1, 25)
    W = train[LABELS].to_numpy() * wl.to_numpy()[None, :]
    train["weight"] = np.where(train.is_anomaly == 1, W.max(axis=1), 1.0).astype(np.float32)
    va = D[D.split == "val"].reset_index(drop=True)
    te = D[D.split == "test"].reset_index(drop=True)
    assert "hard_negative" not in feats and "hn_kind" not in feats
    if verbose:
        print(f"{len(feats)} features, data built in {time.time() - t0:.0f}s "
              f"(train {len(train):,} balanced rows, val {len(va):,}, test {len(te):,})")
    return feats, train, va, te


# ======================================================================================================== training
def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _weights(train, scheme):
    w = train.weight.to_numpy(np.float32)
    if scheme == "current":                 # v4: per-label median/count, clipped to [1, 25], normal rows weight 1
        return w
    if scheme == "none":                    # plain cross-entropy: no class weight at all
        return np.ones_like(w)
    if scheme == "sqrt":                    # a softer version of v4's weights
        return np.sqrt(w)
    raise KeyError(scheme)


def focal_objective(gamma):
    """Softmax focal loss FL = -w (1 - p_y)^gamma log p_y (Lin et al. 2017), as an XGBoost custom objective.
    Exact gradient: g_k = A (p_k - 1[k=y]) with A = w [(1-p_y)^gamma - gamma (1-p_y)^(gamma-1) p_y log p_y].
    The Hessian is APPROXIMATED as A p_k (1 - p_k) (A held constant, Gauss-Newton style), floored at 1e-6.
    gamma = 0 gives exactly weighted cross-entropy, which is used as the sanity check of this code path."""
    def obj(predt, dtrain):
        y = dtrain.get_label().astype(int)
        w = dtrain.get_weight()
        z = predt.reshape(len(y), K)
        p = _softmax(z)
        pt = np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)
        A = np.ones_like(pt) if gamma == 0 else (1 - pt) ** gamma - gamma * (1 - pt) ** (gamma - 1) * pt * np.log(pt)
        if len(w):
            A = A * w
        onehot = np.zeros_like(p)
        onehot[np.arange(len(y)), y] = 1.0
        grad = A[:, None] * (p - onehot)
        hess = np.maximum(A[:, None] * p * (1 - p), 1e-6)
        return grad, hess
    return obj


def _mlogloss_margin(predt, dmat):
    y = dmat.get_label().astype(int)
    p = _softmax(predt.reshape(len(y), K))
    return "mlogloss", float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean())


def train_xgb(train, va, feats, params=None, weights="current", objective="softprob", gamma=2.0, drop=(), seed=0):
    """Train one XGBoost on the balanced training rows, early-stopped on VALIDATION (as v4 does).
    Returns the model, the validation logits / probabilities and the training time.
    objective: "softprob" = v4's built-in multi:softprob; "focal" = custom softmax focal loss (gamma)."""
    import xgboost as xgb
    use = [f for f in feats if f not in set(drop)]
    Xtr, Ytr = train[use].to_numpy(np.float32), train[LABELS].to_numpy(np.int8)
    Xc, yc, wc = copy_transform(Xtr, Ytr, _weights(train, weights))
    Xva, Yva = va[use].to_numpy(np.float32), va[LABELS].to_numpy(np.int8)
    yva_c = np.where(Yva.sum(1) > 0, np.argmax(Yva, 1) + 1, 0)
    p = dict(BASE_PARAMS)
    p.update(params or {})
    t0 = time.time()
    if objective == "softprob":
        p["random_state"] = seed
        mdl = xgb.XGBClassifier(**p)
        mdl.fit(Xc, yc, sample_weight=wc, eval_set=[(Xva, yva_c)], verbose=False)
        fit_s = time.time() - t0
        logits = mdl.predict(Xva, output_margin=True)
        best_it = int(mdl.best_iteration)
    elif objective == "focal":
        native = {"num_class": K, "learning_rate": p["learning_rate"], "max_depth": p["max_depth"],
                  "subsample": p["subsample"], "colsample_bytree": p["colsample_bytree"], "tree_method": "hist",
                  "nthread": p.get("n_jobs", 6), "disable_default_eval_metric": 1, "seed": seed}
        for k in ("min_child_weight", "reg_lambda", "reg_alpha", "gamma"):
            if k in p:
                native[{"reg_lambda": "lambda", "reg_alpha": "alpha", "gamma": "min_split_loss"}.get(k, k)] = p[k]
        dtr = xgb.DMatrix(Xc, label=yc, weight=wc)
        dva = xgb.DMatrix(Xva, label=yva_c)
        mdl = xgb.train(native, dtr, num_boost_round=p["n_estimators"], evals=[(dva, "val")],
                        obj=focal_objective(gamma), custom_metric=_mlogloss_margin, maximize=False,
                        early_stopping_rounds=p["early_stopping_rounds"], verbose_eval=False)
        fit_s = time.time() - t0
        best_it = int(mdl.best_iteration)
        logits = mdl.predict(dva, output_margin=True, iteration_range=(0, best_it + 1)).reshape(len(Xva), K)
    else:
        raise KeyError(objective)
    P = _softmax(np.asarray(logits, np.float64))
    return {"model": mdl, "features": use, "logits_val": np.asarray(logits, np.float32),
            "P_val": P[:, 1:].astype(np.float32), "fit_seconds": fit_s, "best_iteration": best_it}


def predict(model, X, objective="softprob"):
    """(logits, P over the 14 labels) for a trained model."""
    import xgboost as xgb
    if objective == "softprob":
        z = model.predict(X, output_margin=True)
    else:
        z = model.predict(xgb.DMatrix(X), output_margin=True,
                          iteration_range=(0, int(model.best_iteration) + 1)).reshape(len(X), K)
    z = np.asarray(z, np.float64)
    return z.astype(np.float32), _softmax(z)[:, 1:].astype(np.float32)


# ======================================================================================================== evaluation
def ev_frame(D):
    return D[["house_id", "timestamp", "event_id_1", "event_id_2", "n_labels"] + LABELS].reset_index(drop=True)


def gated_thresholds(Y, P):
    """v4's rule: per-label F1-optimal threshold on the given split, then a label is switched off when its PR-AUC is
    below three times its prevalence (floor 0.03) - i.e. when the model is near chance on it."""
    th = tune_thresholds(Y, P)
    disabled = []
    for j, l in enumerate(LABELS):
        if not Y[:, j].sum():
            continue
        ap = float(average_precision_score(Y[:, j], P[:, j]))
        if ap < max(CHANCE_MULTIPLE * float(Y[:, j].mean()), PR_AUC_FLOOR):
            th[j] = 1.01
            disabled.append(l)
    return th, disabled


def evaluate(D, P, th=None):
    """All the numbers the brief asks for, on split D. If th is None, thresholds are tuned on D itself (that is how
    v4 reports its validation F1, and how every step here is compared); otherwise th is applied as given."""
    Y = D[LABELS].to_numpy(np.int8)
    disabled = None
    if th is None:
        th, disabled = gated_thresholds(Y, P)
    H = decide(P, th)
    pm, per = point_metrics(Y, H, P)
    em, E = event_metrics(ev_frame(D), H)
    y_any, h_any = Y.max(1), H.max(1)
    hn = D.hard_negative.fillna(0).to_numpy() > 0
    pure = hn & (y_any == 0)                         # a hard negative that overlaps an unrelated real fault is not a
    ordinary = (~hn) & (y_any == 0)                  # clean test of the confuser: excluded (as in v4's step 23/24)
    kind = pd.Series(D.hn_kind.fillna("").to_numpy()[pure]).str.split("|").str[0].to_numpy()
    per_kind = pd.Series(h_any[pure]).groupby(kind).mean().to_dict()
    out = {"macro_f1": pm["macro_f1"], "detect_precision": pm["detect_precision"],
           "detect_recall": pm["detect_recall"], "detect_f1": pm["detect_f1"],
           "macro_pr_auc": pm.get("macro_pr_auc"),
           "event_recall_macro": em["event_recall_macro"], "event_precision_detection": em["event_precision_detection"],
           "false_alarms_per_house_day": em["false_alarms_per_house_day"],
           "median_delay_h": em["median_delay_h"],
           "hn_false_alarm_rate": float(h_any[pure].mean()) if pure.any() else None,
           "ordinary_false_alarm_rate": float(h_any[ordinary].mean()),
           "hn_fa_per_kind": {k: float(v) for k, v in per_kind.items()},
           "per_type_f1": {l: float(per[l]["f1"]) for l in LABELS},
           "per_type_precision": {l: float(per[l]["precision"]) for l in LABELS},
           "per_type_recall": {l: float(per[l]["recall"]) for l in LABELS},
           "thresholds": [float(t) for t in th], "disabled": disabled}
    return out, H


def snr_recall(D, H, split):
    """Event recall per SNR band (v4's 24_difficulty_curve.py definition, no point adjustment): an event is caught
    when at least one of its observable steps is flagged with its OWN type."""
    ev = pd.read_csv(D_INJ / "events.csv")
    ev = ev[(ev.split == split) & (~ev.is_hard_negative) & ev.amplitude.notna()]
    Y = D[LABELS].to_numpy(np.int8)
    rows_of = {}
    for col in ("event_id_1", "event_id_2"):
        s = D[col].to_numpy()
        for eid, idx in pd.Series(np.arange(len(D))).groupby(s):
            if eid >= 0:
                rows_of.setdefault(int(eid), []).append(idx.to_numpy())
    recs = []
    for r in ev.itertuples():
        if int(r.event_id) not in rows_of:
            continue
        idx = np.concatenate(rows_of[int(r.event_id)])
        li = LABELS.index(r.label)
        obs = idx[Y[idx, li] == 1]
        if not len(obs):
            continue
        recs.append({"event_id": int(r.event_id), "label": r.label, "snr": float(r.snr_est),
                     "amplitude": float(r.amplitude), "caught": bool(H[obs, li].any())})
    E = pd.DataFrame(recs)
    E["band"] = pd.cut(E.snr, SNR_BINS, labels=SNR_NAMES, right=False)
    curve = E.groupby("band", observed=False).agg(events=("event_id", "size"), recall=("caught", "mean"))
    return curve, E


def rule_predictions(D):
    """v4's one-line hand rules (rules_lib, unchanged), aligned to the rows of D."""
    from common import CONFIG, load_json
    from rules_lib import load_raw, rules
    raw = load_raw()
    cfg = load_json(CONFIG / "tunisia_config.json")
    parts = []
    for h in HOUSES:
        d = raw[h]
        R = rules(d, h, cfg["type_a_systems"].get(h, {}).get("pv_kwp", 3.0))
        idx = pd.MultiIndex.from_arrays([pd.Series([h] * len(d)), pd.to_datetime(d.timestamp)])
        parts.append(pd.DataFrame(R, index=idx))
    key = pd.MultiIndex.from_arrays([D.house_id, pd.to_datetime(D.timestamp)])
    return pd.concat(parts).reindex(key).fillna(False)[LABELS].to_numpy(np.int8)


def row(step, variant, m, retained=None, note=""):
    """one line of the running comparison table (validation unless stated)."""
    r = {"step": step, "variant": variant, "macro_f1": m["macro_f1"], "detect_precision": m["detect_precision"],
         "event_recall_macro": m["event_recall_macro"], "false_alarms_per_house_day": m["false_alarms_per_house_day"],
         "hn_false_alarm_rate": m["hn_false_alarm_rate"], "retained": retained, "note": note}
    r.update({f"f1_{l}": m["per_type_f1"][l] for l in LABELS})
    return r


# ======================================================================================================== bookkeeping
def log_rows(rows):
    """append (or replace, on a re-run) lines of reports/steps.csv - the running before/after table."""
    import json  # noqa: F401
    from common import REPORTS
    p = REPORTS / "steps.csv"
    new = pd.DataFrame(rows)
    if p.exists():
        old = pd.read_csv(p)
        k_old = list(zip(old.step.astype(str), old.variant))
        k_new = set(zip(new.step.astype(str), new.variant))
        old = old[[k not in k_new for k in k_old]]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values("step", kind="stable")
    new.to_csv(p, index=False)
    return new


def load_state():
    import json
    from common import OWN_MODELS
    p = OWN_MODELS / "state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(state):
    import json
    from common import OWN_MODELS
    (OWN_MODELS / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")


def load_protocol():
    import json
    from common import REPORTS
    return json.loads((REPORTS / "protocol.json").read_text())


def is_better(new, best, proto):
    """The retention rule, written to reports/protocol.json at step 0 BEFORE any experiment ran:
    retained iff val false alarms / house-day <= the limit fixed at step 0, AND
      (val macro F1 > best + eps)  or  (|val macro F1 - best| <= eps and val FA / house-day < best's)."""
    eps, lim = proto["macro_f1_noise_eps"], proto["fa_per_house_day_limit"]
    if new["false_alarms_per_house_day"] > lim:
        return False, f"rejected: val FA/house-day {new['false_alarms_per_house_day']:.3f} > limit {lim:.3f}"
    d = new["macro_f1"] - best["macro_f1"]
    if d > eps:
        return True, f"macro F1 {d:+.4f} > +{eps}"
    if abs(d) <= eps and new["false_alarms_per_house_day"] < best["false_alarms_per_house_day"]:
        return True, (f"macro F1 within noise ({d:+.4f}), FA/house-day lower "
                      f"({best['false_alarms_per_house_day']:.3f} -> {new['false_alarms_per_house_day']:.3f})")
    return False, f"macro F1 {d:+.4f}, FA/house-day {best['false_alarms_per_house_day']:.3f} -> {new['false_alarms_per_house_day']:.3f}"
