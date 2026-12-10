"""Step 6 - the FINAL TEST, read once: blocks 3, 9, 16, 22. Nothing below is tuned on it.

Compared on exactly the same test rows:
  * v4 XGBoost, as saved (its own test probabilities and its own validation thresholds)
  * the improved XGBoost: the configuration retained by steps 1-4 (state.json), re-trained deterministically
    (seed 0) on the training blocks, early-stopped on validation, temperature and thresholds from validation
  * the one-line hand rules (reference, for the SNR curve)

Confidence intervals: a PAIRED cluster bootstrap BY EVENT, 2000 draws. Each draw resamples clusters with
replacement - one cluster per fault event (all its rows), one per house-day of normal rows - and evaluates BOTH
models on the same draw, so the interval on the DIFFERENCE accounts for the fact that they face the same events.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import LABELS, MODELS, OWN_MODELS, REPORTS  # noqa: E402
import harness as H  # noqa: E402
from dur_features import add_duration_features  # noqa: E402
from ml_common import decide, event_metrics  # noqa: E402

B = 2000
RNG = np.random.default_rng(2024)


def cluster_ids(D):
    ev = D.event_id_1.to_numpy()
    lab = D.n_labels.to_numpy() > 0
    day = pd.to_datetime(D.timestamp).dt.strftime("%Y%m%d").to_numpy()
    return np.where(lab & (ev >= 0), np.char.add("e", ev.astype(str)), np.char.add(D.house_id.to_numpy().astype(str), day))


def cluster_stats(D, Hm, cl, keys):
    """per-cluster sufficient statistics of one model's decisions."""
    Y = D[LABELS].to_numpy(np.int8)
    idx = pd.Index(keys).get_indexer(cl)
    C = len(keys)
    tp = np.zeros((C, len(LABELS))); fp = np.zeros_like(tp); fn = np.zeros_like(tp)
    np.add.at(tp, idx, (Y == 1) & (Hm == 1)); np.add.at(fp, idx, (Y == 0) & (Hm == 1)); np.add.at(fn, idx, (Y == 1) & (Hm == 0))
    ya, ha = Y.max(1), Hm.max(1)
    dtp = np.zeros(C); dpp = np.zeros(C)
    np.add.at(dtp, idx, (ya == 1) & (ha == 1)); np.add.at(dpp, idx, ha == 1)
    steps = np.bincount(idx, minlength=C).astype(float)
    normal = D.n_labels.to_numpy() == 0
    fa = np.zeros(C)
    for _, g in D.groupby("house_id", sort=False):
        ii = g.index.to_numpy()
        f = (ha[ii] == 1) & normal[ii]
        start = f & ~np.r_[False, f[:-1]]
        np.add.at(fa, idx[ii[start]], 1)
    return {"tp": tp, "fp": fp, "fn": fn, "dtp": dtp, "dpp": dpp, "steps": steps, "fa": fa}


def event_table(D, Hm):
    _, E = event_metrics(H.ev_frame(D), Hm)
    return E[["label", "event", "detected"]]


def metrics_from(S, w, ev, ev_w):
    tp, fp, fn = w @ S["tp"], w @ S["fp"], w @ S["fn"]
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    out = {"macro_f1": f1.mean(1), "detect_precision": (w @ S["dtp"]) / np.maximum(w @ S["dpp"], 1e-9),
           "false_alarms_per_house_day": (w @ S["fa"]) / np.maximum((w @ S["steps"]) / 96, 1e-9)}
    rec = []
    for l in LABELS:
        m = (ev.label == l).to_numpy()
        if not m.any():
            continue
        n = ev_w[:, m].sum(1)
        rec.append(np.where(n > 0, (ev_w[:, m] * ev.detected.to_numpy()[m]).sum(1) / np.maximum(n, 1e-9), np.nan))
    out["event_recall_macro"] = np.nanmean(np.vstack(rec), axis=0)
    return out


def main():
    gate = REPORTS / "READY_FOR_TEST"
    if not gate.exists():                     # the test is read ONCE: only after every validation step is frozen
        print(f"test NOT read: create {gate} once all validation steps are final")
        sys.exit(3)
    state = H.load_state()
    feats, train, va, te = H.build_data(extra=add_duration_features if state["duration_features"] else None)

    # ---------------- the improved model (re-trained from the retained configuration, deterministic)
    r = H.train_xgb(train, va, feats, params=state["params"], weights=state["weights"], objective=state["objective"], drop=state.get("drop", ()),
                    gamma=state["gamma"] or 2.0)
    zt, _ = H.predict(r["model"], te[r["features"]].to_numpy(np.float32), state["objective"])
    zt = zt.astype(np.float64)
    T = state.get("temperature")
    P_new = H._softmax(zt / T if T else zt)[:, 1:]
    th_new = np.array(state["thresholds"])
    m_new, H_new = H.evaluate(te, P_new, th=th_new)
    joblib.dump({"model": r["model"], "features": r["features"], "objective": state["objective"], "temperature": T,
                 "thresholds": th_new.tolist(), "abstention_delta": state.get("abstention_delta", 0.0),
                 "labels": list(LABELS), "duration_features": state["duration_features"],
                 "best_iteration": r["best_iteration"]}, OWN_MODELS / "final.joblib", compress=3)

    # ---------------- v4 as saved
    bundle = joblib.load(MODELS / "single_house_refs" / "xgboost.joblib")
    P_v4 = np.load(MODELS / "single_house_refs" / "xgboost_P_test.npy")
    assert len(P_v4) == len(te)
    m_v4, H_v4 = H.evaluate(te, P_v4, th=np.array(bundle["thresholds"]))
    v4_reported = json.loads((MODELS / "single_house_refs" / "xgboost_results.json").read_text())["overall"]["macro_f1"]
    assert abs(m_v4["macro_f1"] - v4_reported) < 1e-6, "v4 test rows are not aligned"

    # ---------------- hand rules
    R = H.rule_predictions(te)
    m_rule, _ = H.evaluate(te, R.astype(np.float32), th=np.full(len(LABELS), 0.5))

    # ---------------- SNR curves
    curves = {}
    for name, Hm in (("improved XGBoost", H_new), ("v4 XGBoost", H_v4), ("hand rule", R)):
        c, _ = H.snr_recall(te, Hm, "test")
        curves[name] = c

    # ---------------- abstention on test, band chosen on validation
    from importlib import import_module
    cal = import_module("04_calibration")
    ab = cal.abstain_mask(P_new, th_new, state.get("abstention_delta", 0.0))
    abst = cal.abstention_report(te, P_new, th_new, ab)

    # ---------------- paired bootstrap by event
    cl = cluster_ids(te)
    E_new, E_v4 = event_table(te, H_new), event_table(te, H_v4)
    ev_keys = np.array([f"e{e}" for e in E_new.event])
    keys = np.unique(np.r_[cl, ev_keys])
    S_new, S_v4 = cluster_stats(te, H_new, cl, keys), cluster_stats(te, H_v4, cl, keys)
    W = RNG.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=B).astype(float)
    pos = pd.Index(keys).get_indexer(ev_keys)
    EVW = W[:, pos]
    E_v4 = E_v4.set_index(["label", "event"]).reindex(pd.MultiIndex.from_frame(E_new[["label", "event"]])).reset_index()
    bn = metrics_from(S_new, W, E_new, EVW)
    bo = metrics_from(S_v4, W, E_v4, EVW)
    full = np.ones((1, len(keys)))
    pn, po = metrics_from(S_new, full, E_new, full[:, pos]), metrics_from(S_v4, full, E_v4, full[:, pos])
    ci = {}
    for k in ("macro_f1", "detect_precision", "false_alarms_per_house_day", "event_recall_macro"):
        d = bn[k] - bo[k]
        ci[k] = {"v4": float(po[k][0]), "v4_ci": np.nanpercentile(bo[k], [2.5, 97.5]).tolist(),
                 "improved": float(pn[k][0]), "improved_ci": np.nanpercentile(bn[k], [2.5, 97.5]).tolist(),
                 "difference": float(pn[k][0] - po[k][0]), "difference_ci": np.nanpercentile(d, [2.5, 97.5]).tolist(),
                 "share_of_draws_improved": float(np.mean(d > 0) if k != "false_alarms_per_house_day" else np.mean(d < 0))}

    out = {"improved": m_new, "v4": m_v4, "hand_rules": m_rule, "bootstrap": ci, "B": B,
           "n_clusters": int(len(keys)), "n_events": int(len(E_new)), "abstention_test": abst,
           "snr": {k: v.reset_index().to_dict("records") for k, v in curves.items()},
           "state_used": {k: state.get(k) for k in ("duration_features", "weights", "objective", "gamma", "params",
                                                     "temperature", "abstention_delta", "best_label")},
           "improved_fit_seconds": r["fit_seconds"], "improved_trees": r["best_iteration"]}
    (REPORTS / "step6_final_test.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    print(f"TEST (read once) - {len(E_new)} events, {len(keys)} bootstrap clusters, B = {B}")
    for k, v in ci.items():
        print(f"  {k:28s} v4 {v['v4']:.4f} [{v['v4_ci'][0]:.3f}, {v['v4_ci'][1]:.3f}]  improved {v['improved']:.4f} "
              f"[{v['improved_ci'][0]:.3f}, {v['improved_ci'][1]:.3f}]  diff {v['difference']:+.4f} "
              f"[{v['difference_ci'][0]:+.3f}, {v['difference_ci'][1]:+.3f}]")
    print("\nper type F1 (test)            v4     improved")
    for l in LABELS:
        print(f"  {l:28s} {m_v4['per_type_f1'][l]:.3f}  {m_new['per_type_f1'][l]:.3f}")
    print("\nhard-negative FA rate (test):  v4", round(m_v4["hn_false_alarm_rate"], 4), "| improved",
          round(m_new["hn_false_alarm_rate"], 4))


if __name__ == "__main__":
    main()
