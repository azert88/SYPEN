"""Train the reference-meter model, choose the alert threshold, export it for the ESP32.

    python ml/train.py                  # simulated motors + real DC motor (Zenodo), weight chosen on validation
    python ml/train.py --ablation       # compare training on sim only / real only / both

Outputs
    firmware/sypen_meter/sypen_model.h   the model + detector parameters, ready to flash
    results/model_ref.json, model_floor.json   the two XGBoost models
    results/metrics.json                 accuracy, false alarms, detection per fraud level
    results/replay/*.csv                 sessions the C++ host test must reproduce exactly
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from export_c import flatten, predict_flat, write_header
from features import CAL_SAMPLES, DT_S, FEATURES, V_ON, calibrate, compute_features
from sim import simulate
from zenodo_dc import feature_rows, load as load_zenodo

ROOT = Path(__file__).resolve().parents[1]

MIN_TON = 5          # ignore the first 0.5 s after power-on (inrush)
MIN_PRED_MA = 20.0   # motor considered off below this
N_CONFIRM = 5        # 0.5 s of consecutive suspect samples -> alarm
N_CLEAR = 10         # 1 s of normal samples -> alarm cleared
MARGIN = 0.05        # safety margin beyond the strictest threshold with zero false alarm
DEMO_OVER = 3.0      # replay test: the inflated meter shows 3 x the real current (as the demo)


# ----------------------------------------------------------------------------------- data
def load_real(folder: Path) -> pd.DataFrame:
    frames = []
    for j, f in enumerate(sorted(folder.glob("*.csv"))):
        d = pd.read_csv(f, comment="#")
        d = d.rename(columns={"bus_V": "v", "current_mA": "i"})
        frames.append(pd.DataFrame({"session": 100000 + j, "k": np.arange(len(d)), "v": d["v"].astype(float),
                                    "i": d["i"].astype(float), "i_true": np.nan, "load": np.nan,
                                    "source": f"real:{f.name}"}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def prepare(df: pd.DataFrame):
    """Calibrate each session like the firmware does, then build features and target."""
    out = []
    for sid, g in df.groupby("session", sort=False):
        v, i = g["v"].to_numpy(float), g["i"].to_numpy(float)
        cal = calibrate(v, i)
        if cal is None:
            print(f"  session {sid}: no {CAL_SAMPLES} powered samples to calibrate, skipped")
            continue
        i_cal, v_cal, cal_end = cal
        x = compute_features(v, v_cal)
        g = g.copy()
        g[FEATURES] = x
        g["i_cal"], g["v_cal"], g["cal_end"] = i_cal, v_cal, cal_end
        g["y"] = i / i_cal
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------- detector
# Alarm types: 0 = none, 1 = UNDER (meter < thr_lo x floor: under-billing, energy theft),
#              2 = OVER  (meter > thr_hi x ceiling: over-billing, inflated meter)
NO_LO = -1e9   # disables the under test
NO_HI = 1e9    # disables the over test


def run_detector(t_on, ref_mA, floor_mA, ceil_mA, i_rep, cal_end, thr):
    """Streaming alarm rule, identical to SypenDetector::update() in sypen_detector.h."""
    lo, hi = thr
    n = len(t_on)
    alarm = np.zeros(n, np.int8)
    susp = ok = 0
    a = last = 0
    for k in range(cal_end + 1, n):
        active = t_on[k] >= MIN_TON and ref_mA[k] >= MIN_PRED_MA
        under = active and i_rep[k] < lo * floor_mA[k]
        over = active and i_rep[k] > hi * ceil_mA[k]
        if under or over:
            susp += 1; ok = 0; last = 1 if under else 2
        else:
            ok += 1; susp = 0
        if a == 0:
            if susp >= N_CONFIRM:
                a = last
        elif ok >= N_CLEAR:
            a = 0
        elif susp > 0:
            a = last
        alarm[k] = a
    return alarm


def to_mA(g, pred_norm):
    """Same as the firmware: float32, clipped at 0, times i_cal."""
    return np.maximum(np.asarray(pred_norm, np.float32), np.float32(0)) * np.float32(g["i_cal"].iloc[0])


def detect(g, p, i_rep, thr):
    ref, flo, cei = p
    return run_detector(g["t_on"].to_numpy(), to_mA(g, ref), to_mA(g, flo), to_mA(g, cei), i_rep,
                        int(g["cal_end"].iloc[0]), thr)


def false_alarms(sessions, preds, thr):
    events, hours = 0, 0.0
    for g, p in zip(sessions, preds):
        ce = int(g["cal_end"].iloc[0])
        al = detect(g, p, g["i"].to_numpy(), thr) > 0
        events += int(np.sum(al[1:] & ~al[:-1]))
        hours += (len(g) - ce) * DT_S / 3600
    return events, hours


def fraud_windows(g, rng, dur, n_max=3):
    on = g["t_on"].to_numpy() >= 10
    ce = int(g["cal_end"].iloc[0])
    starts = []
    cand = [s for s in range(ce + 20, len(g) - dur) if on[s:s + dur].all()]
    rng.shuffle(cand)
    for s in cand:
        if all(abs(s - t) > dur + 50 for t in starts):
            starts.append(s)
        if len(starts) == n_max:
            break
    return starts


def detection_table(sessions, preds, thr, factors, seed=1, dur_s=10):
    """The meter reports f x the real current for 10 s. Detected = the alarm of the right
    type (UNDER if f < 1, OVER if f > 1) fires inside the window."""
    rng = np.random.default_rng(seed)
    dur = int(dur_s / DT_S)
    windows = [fraud_windows(g, rng, dur) for g in sessions]
    rows = []
    for f in factors:
        want = 1 if f < 1 else 2
        hit, tot, delays = 0, 0, []
        for g, p, ws in zip(sessions, preds, windows):
            i_rep = g["i"].to_numpy().copy()
            for s in ws:
                i_rep[s:s + dur] *= f
            al = detect(g, p, i_rep, thr)
            for s in ws:
                tot += 1
                idx = np.flatnonzero(al[s:s + dur] == want)
                if len(idx):
                    hit += 1; delays.append(idx[0] * DT_S)
        rows.append({"reported_fraction": f, "windows": tot, "detected": hit,
                     "detection_rate": hit / max(tot, 1),
                     "median_delay_s": float(np.median(delays)) if delays else None})
    return rows


# ------------------------------------------------------------------- real motor (Zenodo)
def snapshot_alarms(z, p, thr, factor=1.0):
    """Detector on 2 s real snapshots: counters start fresh in each snapshot (11 scored samples).
    One bool per snapshot: did an alarm of the expected type fire (any type if factor == 1)?"""
    lo, hi = thr
    ref, flo, cei = (to_mA(z, x) for x in p)
    i_rep = z["i"].to_numpy() * factor
    keys = (z["session"].astype(str) + "/" + z["snapshot"].astype(str)).to_numpy()
    want = {True: (1, 2)}.get(factor == 1.0, (1,) if factor < 1 else (2,))
    out, start = [], 0
    for e in np.r_[np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]:
        susp, last, fired = 0, 0, False
        for k in range(start, e):
            active = ref[k] >= MIN_PRED_MA
            under = active and i_rep[k] < lo * flo[k]
            over = active and i_rep[k] > hi * cei[k]
            if under or over:
                susp += 1; last = 1 if under else 2
            else:
                susp = 0
            fired |= susp >= N_CONFIRM and last in want
        out.append(fired); start = e
    return np.array(out)


def fit(train, val, w, seed):
    Xtr, Xva = train[FEATURES].to_numpy(np.float32), val[FEATURES].to_numpy(np.float32)
    boosters = {}
    for name, obj in (("ref", {"objective": "reg:absoluteerror"}),
                      ("floor", {"objective": "reg:quantileerror", "quantile_alpha": 0.05}),
                      ("ceiling", {"objective": "reg:quantileerror", "quantile_alpha": 0.95})):
        m = xgb.XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.08, subsample=0.8,
                             min_child_weight=20, tree_method="hist", early_stopping_rounds=30,
                             random_state=seed, **obj)
        m.fit(Xtr, train["y"], sample_weight=w, eval_set=[(Xva, val["y"])], verbose=False)
        boosters[name] = m.get_booster()[: m.best_iteration + 1]
    return boosters


FACTORS = [0.9, 0.8, 0.7, 0.6, 0.4, 0.0, 1.1, 1.2, 1.3, 1.5, 2.0, 2.5, 3.0]
MODELS = ("ref", "floor", "ceiling")


def run(source, D, Z, a, verbose=True):
    """Train on `source` (sim | real | both), pick the threshold on that source's validation,
    report on the simulated test sessions AND on the real motor session B (never trained on)."""
    say = print if verbose else (lambda *x, **k: None)
    parts_tr, parts_va, w = [], [], []
    if source in ("sim", "both"):
        parts_tr.append(D["train"]); parts_va.append(D["val"]); w.append(np.ones(len(D["train"])))
    if source in ("real", "both"):
        parts_tr.append(Z["train"]); parts_va.append(Z["val"])
        w.append(np.full(len(Z["train"]), a.real_weight if source == "both" else 1.0))
    cols = FEATURES + ["y"]
    boosters = fit(pd.concat([p[cols] for p in parts_tr]), pd.concat([p[cols] for p in parts_va]),
                   np.concatenate(w), a.seed)
    say(f"[{source}] trees: " + ", ".join(f"{k} {b.num_boosted_rounds()}" for k, b in boosters.items()))

    def predict(d):
        x = d[FEATURES].to_numpy(np.float32)
        return tuple(boosters[k].inplace_predict(x) for k in MODELS)

    # threshold: strictest with zero false alarm on this source's validation data, minus a margin
    val_s = [g for _, g in D["val"].groupby("session")] if source != "real" else []
    val_p = [predict(g) for g in val_s]
    zv = Z["val"][~Z["val"]["is_cal"]]
    zv_p = predict(zv) if source != "sim" else None
    def clean(thr):
        ok = false_alarms(val_s, val_p, thr)[0] == 0 if val_s else True
        if source != "sim":
            ok = ok and not snapshot_alarms(zv, zv_p, thr).any()
        return ok

    best_lo = next((float(t) for t in np.round(np.arange(1.10, 0.49, -0.01), 2) if clean((t, NO_HI))), None)
    best_hi = next((float(t) for t in np.round(np.arange(0.90, 5.01, 0.01), 2) if clean((NO_LO, t))), None)
    if best_lo is None or best_hi is None:
        raise SystemExit("no threshold without false alarms on validation")
    thr = (round(best_lo - MARGIN, 2), round(best_hi + MARGIN, 2))
    best = (best_lo, best_hi)
    say(f"[{source}] thresholds: UNDER if meter < {thr[0]} x floor, OVER if meter > {thr[1]} x ceiling "
        f"(strictest clean on val: {best_lo} / {best_hi}, margin {MARGIN})")

    # validation score (used to choose the real-data weight; the test sets are never looked at)
    vs = []
    if val_s:
        vs += [r["detection_rate"] for r in detection_table(val_s, val_p, thr, [0.8, 0.7, 0.6, 1.3, 1.5, 2.0])]
    if source != "sim":
        vs += [snapshot_alarms(zv, zv_p, thr, f).mean() for f in (0.8, 0.7, 0.6, 0.4, 1.3, 1.5, 2.0)]
    val_score = float(np.mean(vs))
    say(f"[{source}] validation detection score = {val_score:.3f}")

    res = {"source": source, "real_weight": a.real_weight, "val_score": val_score,
           "threshold": thr, "strictest_clean_val": best,
           "trees": {k: int(b.num_boosted_rounds()) for k, b in boosters.items()}}
    # simulated test sessions
    test_s = [g for _, g in D["test"].groupby("session")]
    test_p = [predict(g) for g in test_s]
    ev, hours = false_alarms(test_s, test_p, thr)
    flo_cov = np.mean(np.concatenate([g["i"].to_numpy()[(g["t_on"] >= MIN_TON).to_numpy()] <
                                      to_mA(g, p[1])[(g["t_on"] >= MIN_TON).to_numpy()] for g, p in zip(test_s, test_p)]))
    cei_cov = np.mean(np.concatenate([g["i"].to_numpy()[(g["t_on"] >= MIN_TON).to_numpy()] >
                                      to_mA(g, p[2])[(g["t_on"] >= MIN_TON).to_numpy()] for g, p in zip(test_s, test_p)]))
    say(f"[{source}] sim test: honest samples under floor {flo_cov * 100:.1f} %, above ceiling {cei_cov * 100:.1f} %")
    res["sim_test"] = {"false_alarms": ev, "hours": hours,
                       "detection": detection_table(test_s, test_p, thr, FACTORS)}
    # REAL motor, session B: never seen in training or threshold selection
    zs = Z["test"][Z["test"]["near_stop"]]
    stop_alarms = int(snapshot_alarms(zs, predict(zs), thr).sum()) if len(zs) else 0
    zt = Z["test"][~Z["test"]["is_cal"] & ~Z["test"]["near_stop"]]
    zp = predict(zt)
    err = np.maximum(zp[0], 0) * zt["i_cal"].to_numpy() - zt["i"].to_numpy()
    honest = snapshot_alarms(zt, zp, thr)
    res["real_motor_B"] = {
        "snapshots": int(len(honest)), "samples": int(len(zt)),
        "ref_mape_pct": float(np.mean(np.abs(err) / zt["i"].to_numpy()) * 100),
        "const_ical_mape_pct": float(np.mean(np.abs(zt["i_cal"] - zt["i"]) / zt["i"]) * 100),
        "honest_snapshots_with_alarm": int(honest.sum()),
        "fault_snapshots_before_stop": int(zs["snapshot"].nunique()), "fault_snapshots_alarmed": stop_alarms,
        "detection": [{"reported_fraction": f, "detected": int(snapshot_alarms(zt, zp, thr, f).sum()),
                       "snapshots": int(len(honest))} for f in FACTORS]}
    say(f"[{source}] sim test: {ev} false alarm(s) in {hours:.1f} h")
    r = res["real_motor_B"]
    say(f"[{source}] REAL motor B: reference MAPE {r['ref_mape_pct']:.1f} % (constant i_cal {r['const_ical_mape_pct']:.1f} %), "
        f"false alarms {r['honest_snapshots_with_alarm']}/{r['snapshots']} snapshots | "
        f"motor-fault snapshots before a stop alarmed {stop_alarms}/{r['fault_snapshots_before_stop']}")
    for x, y in zip(res["sim_test"]["detection"], r["detection"]):
        say(f"    meter reports {round(x['reported_fraction'] * 100):3d} %  sim detected {x['detection_rate'] * 100:5.1f} %"
            f"  | real motor detected {y['detected']}/{y['snapshots']}")
    return boosters, predict, thr, res, (test_s, test_p)


# ---------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=300)
    ap.add_argument("--source", choices=["sim", "real", "both"], default="both")
    ap.add_argument("--ablation", action="store_true", help="compare sim / real / both, no export")
    ap.add_argument("--real-weight", type=float, default=None,
                    help="weight of real samples; default: chosen on validation among 5, 20, 60")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    print(f"simulating {a.sessions} bench sessions ...")
    data = prepare(simulate(a.sessions, seed=a.seed))
    rng = np.random.default_rng(a.seed)
    ids = rng.permutation(data["session"].unique())
    n = len(ids); a1, a2 = int(n * 0.7), int(n * 0.85)
    D = {"train": data[data["session"].isin(ids[:a1])], "val": data[data["session"].isin(ids[a1:a2])],
         "test": data[data["session"].isin(ids[a2:])]}

    print("real DC motor (Zenodo 4314249) ...")
    z = feature_rows(load_zenodo(), V_ON, CAL_SAMPLES)
    zA = z[z["session"] == "A"]
    cut = zA["order"].quantile(0.8)
    Z = {"train": zA[(zA["order"] <= cut) & ~zA["near_stop"]], "val": zA[(zA["order"] > cut) & ~zA["near_stop"]],
         "test": z[z["session"] == "B"]}
    for k in D:
        print(f"  {k}: sim {D[k]['session'].nunique()} sessions ({len(D[k]) * DT_S / 3600:.1f} h) | "
              f"real motor {len(Z[k]):,} samples ({'session A' if k != 'test' else 'session B'})")

    candidates = []
    if a.real_weight is None:
        if a.source == "both":
            for w_ in (5.0, 20.0, 60.0):
                a.real_weight = w_
                print(f"choosing the real-data weight on validation: trying {w_:g} ...")
                r_ = run("both", D, Z, a, verbose=False)[3]
                candidates.append({"real_weight": w_, "val_score": r_["val_score"]})
                print(f"  weight {w_:g}: validation score {r_['val_score']:.3f}")
            a.real_weight = max(candidates, key=lambda c: c["val_score"])["real_weight"]
            print(f"  -> real-data weight {a.real_weight:g}")
        else:
            a.real_weight = 1.0

    if a.ablation:
        table = [run(src, D, Z, a, verbose=True)[3] for src in ("sim", "real", "both")]
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / "ablation.json").write_text(json.dumps(table, indent=2))
        print("wrote results/ablation.json")
        return

    boosters, predict, thr, res_run, (test_s, test_p) = run(a.source, D, Z, a)
    best_thr = res_run["strictest_clean_val"]
    tr, va, te = ids[:a1], ids[a1:a2], ids[a2:]
    real_ids = []

    # ---- export + self-check of the flattened trees against XGBoost
    out_fw = ROOT / "firmware" / "sypen_meter"
    res = ROOT / "results"; (res / "replay").mkdir(parents=True, exist_ok=True)
    params = {"SYPEN_RATIO_THR": f"{thr[0]}f", "SYPEN_RATIO_THR_HIGH": f"{thr[1]}f", "SYPEN_MIN_TON": MIN_TON, "SYPEN_MIN_PRED_MA": f"{MIN_PRED_MA}f",
              "SYPEN_N_CONFIRM": N_CONFIRM, "SYPEN_N_CLEAR": N_CLEAR}
    info = write_header(boosters, out_fw / "sypen_model.h", FEATURES, params)
    xs = np.r_[D["test"][FEATURES].to_numpy(np.float32)[:: max(1, len(D["test"]) // 2000)],
               Z["test"][FEATURES].to_numpy(np.float32)[::5]]
    for name, bst in boosters.items():
        flat = flatten(bst)
        diff = max(abs(predict_flat(x, *flat) - float(bst.inplace_predict(x[None])[0])) for x in xs)
        print(f"header {name}: {info[name]}; flattened vs xgboost max |diff| = {diff:.2e}")
        assert diff < 1e-5, "flattened trees do not reproduce XGBoost"

    # ---- replay files for the C++ host test: 3 test sessions, an UNDER and an OVER fraud
    for j, g in enumerate(test_s[:3]):
        p = test_p[j]
        i_rep = g["i"].to_numpy().copy()
        if j in (0, 1):
            for s in fraud_windows(g, np.random.default_rng(7), 100, 2):
                i_rep[s:s + 100] *= 0.4 if j == 0 else DEMO_OVER
        al = detect(g, p, i_rep, thr)
        with open(res / "replay" / f"session_{j}.csv", "w", newline="") as fh:
            fh.write(f"# i_cal={float(g['i_cal'].iloc[0])!r} v_cal={float(g['v_cal'].iloc[0])!r} cal_end={int(g['cal_end'].iloc[0])}\n")
            fh.write("v,i_rep,ref_norm,floor_norm,ceil_norm,alarm\n")
            for v, ir, pr, pf, pc, aa in zip(g["v"].to_numpy(), i_rep, p[0], p[1], p[2], al):
                fh.write(f"{float(v)!r},{float(ir)!r},{float(pr)!r},{float(pf)!r},{float(pc)!r},{int(aa)}\n")

    imp = {}
    for name, bst in boosters.items():
        bst.save_model(res / f"model_{name}.json")
        imp[name] = {FEATURES[int(k[1:])]: v for k, v in bst.get_score(importance_type="gain").items()}
    metrics = {"features": FEATURES, "source": a.source,
               "sim_sessions": {"train": len(tr), "val": len(va), "test": len(te)},
               "real_motor": "Zenodo 4314249 (F.A.I.R. brushed DC motor), train/val = session A (temporal 80/20), test = session B",
               "threshold": {"ratio": thr[0], "ratio_high": thr[1], "strictest_clean_val": best_thr, "min_ton": MIN_TON,
                             "n_confirm": N_CONFIRM, "n_clear": N_CLEAR},
               "real_weight_selection_on_validation": candidates,
               "results": res_run, "export": info, "gain_importance": imp}
    (res / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"wrote {out_fw / 'sypen_model.h'} and {res / 'metrics.json'}")


if __name__ == "__main__":
    main()
