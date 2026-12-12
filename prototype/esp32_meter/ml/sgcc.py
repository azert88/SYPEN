"""Same detector as the ESP32, validated on REAL grid data: the SGCC electricity-theft dataset.

Data: State Grid Corporation of China, daily consumption (kWh) of 42,372 customers over 1,035 days
(2014-01-01 .. 2016-10-31), 3,615 of them labelled as electricity thieves.
Zheng et al., "Wide and Deep Convolutional Neural Networks for Electricity-Theft Detection to
Secure Smart Grids", IEEE Trans. Industrial Informatics 14(4), 2018. doi:10.1109/TII.2017.2785963

Method (identical in spirit to the ESP32 bench):
  * ref   model (median)       : expected consumption today, from the customer's own history
  * floor model (quantile 5 %) : lowest plausible honest consumption today
  * a day is suspect when the meter reports < thr x floor
Both are trained on HONEST customers only. Customers are split 70/15/15 (no customer appears in two
splits); the threshold is chosen on validation; every number is reported on the test customers.

Evaluations
  1. injected attacks (standard false-data-injection patterns from the theft literature) on honest
     test customers: the same customer, attacked vs. not attacked
  2. the REAL labelled thieves vs. honest test customers (ROC AUC), plus a supervised XGBoost
     classifier trained on the real labels as a point of comparison

    python ml/sgcc.py          (expects data/public/sgcc/x/data.csv)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "public" / "sgcc" / "x" / "data.csv"
OUT = ROOT / "results" / "sgcc"
SEED = 42
HIST = 28            # days of history needed before a day is scored
LAGS = [1, 2, 3, 4, 5, 6, 7, 14, 21, 28]
FEATURES = ([f"lag{k}" for k in LAGS] +
            ["mean7", "std7", "min7", "max7", "mean28", "std28", "same_dow4", "nan28", "dow", "month"])
N_TRAIN_CUSTOMERS = 4000   # honest training customers used to fit (keeps memory reasonable)


# ------------------------------------------------------------------------------ loading
def load():
    d = pd.read_csv(CSV)
    cons = d.drop(columns=["CONS_NO", "FLAG"])
    dates = pd.to_datetime(cons.columns, format="%Y/%m/%d")
    order = np.argsort(dates.values)
    X = cons.to_numpy(np.float64)[:, order]
    dates = dates[order]
    # outlier rule used with this dataset (Zheng et al.): cap at mean + 2 std of the customer
    mu, sd = np.nanmean(X, 1, keepdims=True), np.nanstd(X, 1, keepdims=True)
    X = np.where(X > mu + 2 * sd, mu + 2 * sd, X)
    return X.astype(np.float32), d["FLAG"].to_numpy(), dates


def nan_window(a, w):
    """(C, T) -> (C, T, w) of the w days BEFORE each day (NaN-padded)."""
    pad = np.full((a.shape[0], w), np.nan, np.float32)
    full = np.concatenate([pad, a], 1)
    return np.lib.stride_tricks.sliding_window_view(full, w, axis=1)[:, :-1, :]


def features(X, dates, chunk=800):
    """Chunked over customers to keep memory low."""
    if X.shape[0] > chunk:
        parts = [_features(X[i:i + chunk], dates) for i in range(0, X.shape[0], chunk)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    return _features(X, dates)


def _features(X, dates):
    """One row per (customer, day >= HIST). Everything is divided by the median of the
    previous 28 days so one model fits small and large customers alike."""
    C, T = X.shape
    w28 = nan_window(X, 28)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        scale = np.nanmedian(w28, 2)
        w7 = w28[:, :, -7:]
        F = {f"lag{k}": w28[:, :, -k] for k in LAGS}
        F["mean7"], F["std7"] = np.nanmean(w7, 2), np.nanstd(w7, 2)
        F["min7"], F["max7"] = np.nanmin(w7, 2), np.nanmax(w7, 2)
        F["mean28"], F["std28"] = np.nanmean(w28, 2), np.nanstd(w28, 2)
        F["same_dow4"] = np.nanmean(w28[:, :, [-7, -14, -21, -28]], 2)
    for k in list(F):
        F[k] = F[k] / scale
    F["nan28"] = np.isnan(w28).mean(2)
    F["dow"] = np.broadcast_to(dates.dayofweek.values[None, :], (C, T)).astype(np.float32)
    F["month"] = np.broadcast_to(dates.month.values[None, :], (C, T)).astype(np.float32)
    feats = np.stack([F[f] for f in FEATURES], 2).astype(np.float32)   # (C, T, F)
    return feats, scale.astype(np.float32)


def rows(Xc, dates):
    feats, scale = features(Xc, dates)
    f = feats[:, HIST:]
    s = scale[:, HIST:]
    y = Xc[:, HIST:] / s
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0.1)
    return f[ok], y[ok], s[ok]


# ------------------------------------------------------------------------------ attacks
def attack(x, kind, rng, start):
    """Standard false-data-injection patterns, applied from day `start` on."""
    x = x.copy()
    seg = x[start:]
    n = len(seg)
    if kind == "scale_0.4":        # the ESP32 demo: the meter shows 40 % of the truth
        seg *= 0.4
    elif kind == "scale_0.7":
        seg *= 0.7
    elif kind == "random_0.1_0.8":  # a different reduction factor every day
        seg *= rng.uniform(0.1, 0.8, n)
    elif kind == "zero_some_days":  # meter bypassed on random days
        seg[rng.random(n) < 0.5] = 0.0
    elif kind == "cap":             # readings capped at a fraction of the usual level
        seg[:] = np.minimum(seg, 0.5 * np.nanmedian(x[:start]))
    elif kind == "mean_0.5":        # reports half of the average, flat
        seg[:] = 0.5 * np.nanmean(x[:start])
    x[start:] = seg
    return x


def score_days(model_floor, Xc, dates, thr):
    """Suspect flag per day for a (C, T) block of reported consumption."""
    f, s = features(Xc, dates)
    p = model_floor.inplace_predict(f.reshape(-1, f.shape[2])).reshape(f.shape[:2])
    floor = np.maximum(p, 0) * s
    valid = np.isfinite(Xc) & np.isfinite(floor) & (s > 0.1)
    valid[:, :HIST] = False
    suspect = valid & (Xc < thr * floor)
    return suspect, valid


# --------------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("loading SGCC ...")
    X, flag, dates = load()
    C, T = X.shape
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(C)
    a1, a2 = int(C * 0.70), int(C * 0.85)
    split = {"train": idx[:a1], "val": idx[a1:a2], "test": idx[a2:]}
    honest = {k: v[flag[v] == 0] for k, v in split.items()}
    thieves = {k: v[flag[v] == 1] for k, v in split.items()}
    for k in split:
        print(f"  {k}: {len(honest[k])} honest, {len(thieves[k])} thieves")

    print("features ...")
    tr = rng.choice(honest["train"], N_TRAIN_CUSTOMERS, replace=False)
    va = honest["val"][:1500]
    Ftr, ytr, _ = rows(X[tr], dates)
    Fva, yva, _ = rows(X[va], dates)
    print(f"  train rows {len(ytr):,}  val rows {len(yva):,}")

    models = {}
    for name, obj in (("ref", {"objective": "reg:absoluteerror"}),
                      ("floor", {"objective": "reg:quantileerror", "quantile_alpha": 0.05})):
        m = xgb.XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.08, subsample=0.8,
                             min_child_weight=50, tree_method="hist", early_stopping_rounds=30,
                             random_state=SEED, **obj)
        m.fit(Ftr, ytr, eval_set=[(Fva, yva)], verbose=False)
        models[name] = m.get_booster()[: m.best_iteration + 1]
        print(f"  model {name}: {m.best_iteration + 1} trees")

    # ---- forecast accuracy on honest TEST customers (kWh/day)
    te = honest["test"][:3000]
    Fte, yte, s_te = rows(X[te], dates)
    p_ref = np.maximum(models["ref"].inplace_predict(Fte), 0)
    p_flo = np.maximum(models["floor"].inplace_predict(Fte), 0)
    mae = float(np.mean(np.abs(p_ref - yte) * s_te))
    naive = float(np.mean(np.abs(Fte[:, 0] - yte)[np.isfinite(Fte[:, 0])] * s_te[np.isfinite(Fte[:, 0])]))
    below = float(np.mean(yte < p_flo))
    print(f"test honest: ref MAE {mae:.2f} kWh/day (yesterday's value: {naive:.2f}); "
          f"honest days under the floor {below * 100:.1f} %")

    # ---- threshold on validation honest customers: per-day false-suspect rate <= 1 %
    sus_v, val_v = score_days(models["floor"], X[honest["val"]], dates, 1.0)
    f_tmp, s_tmp = features(X[honest["val"]], dates)
    pf = np.maximum(models["floor"].inplace_predict(f_tmp.reshape(-1, f_tmp.shape[2])), 0).reshape(f_tmp.shape[:2]) * s_tmp
    ratio = (X[honest["val"]] / pf)[val_v]
    ratio = ratio[np.isfinite(ratio)]
    thr = float(np.round(min(1.0, np.quantile(ratio, 0.01)), 3))
    print(f"threshold: day suspect if consumption < {thr} x floor (1 % of honest validation days)")

    # ---- 1. injected attacks on honest test customers (last 90 days)
    start = T - 90
    sus0, val0 = score_days(models["floor"], X[te], dates, thr)
    base_score = sus0[:, start:].sum(1) / np.maximum(val0[:, start:].sum(1), 1)
    keep = val0[:, start:].sum(1) >= 30
    attacks = {}
    for kind in ["scale_0.4", "scale_0.7", "random_0.1_0.8", "zero_some_days", "cap", "mean_0.5"]:
        Xa = np.stack([attack(x, kind, rng, start) for x in X[te]])
        susa, vala = score_days(models["floor"], Xa, dates, thr)
        sc = susa[:, start:].sum(1) / np.maximum(vala[:, start:].sum(1), 1)
        y = np.r_[np.zeros(keep.sum()), np.ones(keep.sum())]
        s = np.r_[base_score[keep], sc[keep]]
        auc = roc_auc_score(y, s)
        # a customer is flagged when >= 30 % of its days in the window are suspect
        tpr = float(np.mean(sc[keep] >= 0.3)); fpr = float(np.mean(base_score[keep] >= 0.3))
        attacks[kind] = {"auc": float(auc), "detected_at_30pct_days": tpr, "false_flag_rate": fpr,
                         "customers": int(keep.sum())}
        print(f"  attack {kind:16s} AUC {auc:.3f}  detected {tpr * 100:5.1f} %  false flags {fpr * 100:4.1f} %")

    # ---- 2. real labelled thieves (whole period) vs honest test customers
    ev = np.r_[honest["test"], thieves["test"]]
    sus_r, val_r = score_days(models["floor"], X[ev], dates, thr)
    nval = val_r.sum(1)
    ok = nval >= 60
    score_r = sus_r.sum(1) / np.maximum(nval, 1)
    auc_unsup = float(roc_auc_score(flag[ev][ok], score_r[ok]))
    print(f"real thieves, our detector (trained without any theft label): AUC {auc_unsup:.3f} "
          f"on {ok.sum()} test customers ({int(flag[ev][ok].sum())} thieves)")

    # supervised comparison: XGBoost classifier on per-customer summaries, trained on real labels
    def summary(ids, chunk=800):
        if len(ids) > chunk:
            return np.concatenate([summary(ids[i:i + chunk]) for i in range(0, len(ids), chunk)])
        f, s = features(X[ids], dates)
        pr = np.maximum(models["ref"].inplace_predict(f.reshape(-1, f.shape[2])), 0).reshape(f.shape[:2]) * s
        pf2 = np.maximum(models["floor"].inplace_predict(f.reshape(-1, f.shape[2])), 0).reshape(f.shape[:2]) * s
        x = X[ids]
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        r = np.where(pr > 0.1, x / pr, np.nan)[:, HIST:]
        rf = np.where(pf2 > 0.1, x / pf2, np.nan)[:, HIST:]
        xs = x[:, HIST:]
        return np.c_[np.nanmean(r, 1), np.nanmedian(r, 1), np.nanstd(r, 1),
                     np.nanmean(rf < thr, 1), np.nanmean(xs == 0, 1), np.isnan(xs).mean(1),
                     np.nanmean(xs, 1), np.nanstd(xs, 1) / (np.nanmean(xs, 1) + 1e-3),
                     np.nanmean(xs[:, -180:], 1) / (np.nanmean(xs[:, :180], 1) + 1e-3)]
    tr_ids, te_ids = split["train"], split["test"]
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                            scale_pos_weight=(flag[tr_ids] == 0).sum() / (flag[tr_ids] == 1).sum(),
                            random_state=SEED)
    clf.fit(summary(tr_ids), flag[tr_ids])
    auc_sup = float(roc_auc_score(flag[te_ids], clf.predict_proba(summary(te_ids))[:, 1]))
    print(f"real thieves, supervised XGBoost on the real labels: AUC {auc_sup:.3f} on {len(te_ids)} test customers")

    res = {"dataset": "SGCC (Zheng et al., IEEE TII 2018)", "customers": int(C), "days": int(T),
           "thieves": int(flag.sum()),
           "split_customers": {k: {"honest": int(len(honest[k])), "thieves": int(len(thieves[k]))} for k in split},
           "train_rows": int(len(ytr)), "trees": {k: int(b.num_boosted_rounds()) for k, b in models.items()},
           "forecast_test_honest": {"ref_mae_kwh_day": mae, "yesterday_mae_kwh_day": naive,
                                    "honest_days_under_floor": below},
           "threshold_ratio_to_floor": thr,
           "injected_attacks_last_90_days": attacks,
           "real_thieves": {"our_detector_auc_no_theft_labels": auc_unsup,
                            "supervised_xgboost_auc": auc_sup}}
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    for k, b in models.items():
        b.save_model(OUT / f"model_{k}.json")
    print(f"wrote {OUT / 'metrics.json'}")


if __name__ == "__main__":
    main()
