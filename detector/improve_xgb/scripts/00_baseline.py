"""Step 0 - starting point: v4's XGBoost exactly as saved, measured on VALIDATION. Also fixes the rules of the game
BEFORE any experiment runs, and writes them to reports/protocol.json:

  * the noise margin eps on val macro F1 = the spread (max - min) of val macro F1 over 3 retrainings of the
    unchanged v4 configuration with different random seeds (XGBoost's row/column subsampling is the only source of
    randomness). A difference smaller than that is indistinguishable from re-running the same model.
  * the false-alarm limit for steps 1-3 = the HIGHEST validation false alarms per house-day that v4 itself reaches
    over the same 3 retrainings (and the saved model). A first version used the saved model's value alone (0.929);
    the seed runs then showed identical retrainings of v4 vary from 0.929 to 1.058 false alarms / house-day, so a
    limit at 0.929 would reject variants on chance alone. Changed BEFORE any step-1..5 experiment ran, on the
    strength of v4's own numbers only: "no worse than v4 itself when it is re-trained".
  * the retention rule (harness.is_better).

Also checks that the harness reproduces v4 bit for bit, so later steps compare against the true v4 and not against
an approximation of it. Test is not read.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import CACHE, LABELS, MODELS, REPORTS  # noqa: E402
import harness as H  # noqa: E402

SEEDS = [0, 1, 2]


def main():
    feats, train, va, te = H.build_data()
    del te                                                    # step 0 never looks at test
    bundle = joblib.load(MODELS / "single_house_refs" / "xgboost.joblib")
    assert feats == bundle["features"], "the harness does not rebuild v4's feature set in the same order"
    print("feature set identical to v4's saved model (127 columns, same order)")

    # ---- v4 as saved: its own validation probabilities and its own thresholds
    P_saved = np.load(MODELS / "single_house_refs" / "xgboost_P_val.npy")
    th_saved = np.array(bundle["thresholds"])
    m_saved, H_saved = H.evaluate(va, P_saved, th=th_saved)
    v4_reported = json.loads((MODELS / "single_house_refs" / "xgboost_results.json").read_text())["overall"]["val_macro_f1"]
    print(f"v4 as saved: val macro F1 {m_saved['macro_f1']:.4f} (v4 reported {v4_reported:.4f}) | "
          f"FA/house-day {m_saved['false_alarms_per_house_day']:.3f} | hard-negative FA {m_saved['hn_false_alarm_rate']:.3f}")

    # ---- reproduction + seed noise
    seed_f1, seed_fa, repro = [], [], None
    for s in SEEDS:
        r = H.train_xgb(train, va, feats, seed=s)
        m, _ = H.evaluate(va, r["P_val"])
        seed_f1.append(m["macro_f1"])
        seed_fa.append(m["false_alarms_per_house_day"])
        if s == 0:
            repro = {"max_abs_prob_diff_vs_saved": float(np.abs(r["P_val"] - P_saved).max()),
                     "val_macro_f1": m["macro_f1"], "best_iteration": r["best_iteration"], "fit_seconds": r["fit_seconds"]}
        print(f"  seed {s}: val macro F1 {m['macro_f1']:.4f} | FA/house-day {m['false_alarms_per_house_day']:.3f} | "
              f"{r['best_iteration']} trees | {r['fit_seconds']:.0f}s")
    eps = float(max(seed_f1) - min(seed_f1))
    print(f"reproduction (seed 0) vs saved v4: max |dP| = {repro['max_abs_prob_diff_vs_saved']:.2e}")
    print(f"seed spread of val macro F1 = {eps:.4f} -> noise margin eps")
    print(f"seed range of val FA/house-day = {min(seed_fa):.3f} .. {max(seed_fa):.3f} -> FA limit "
          f"{max(seed_fa + [m_saved['false_alarms_per_house_day']]):.3f}")

    proto = {
        "macro_f1_noise_eps": max(eps, 0.001),
        "macro_f1_noise_eps_measured": eps, "seed_val_macro_f1": dict(zip(map(str, SEEDS), seed_f1)),
        "fa_per_house_day_limit": float(max(seed_fa + [m_saved["false_alarms_per_house_day"]])),
        "seed_val_fa_per_house_day": dict(zip(map(str, SEEDS), seed_fa)),
        "fa_limit_definition": "max validation FA/house-day of v4 over its saved model and 3 seed retrainings",
        "retention_rule": "retained iff val FA/house-day <= limit AND (val macro F1 > best + eps, or |delta| <= eps "
                          "and val FA/house-day lower than the current best)",
        "decisions_on": "validation blocks 6, 12, 19, 24 only; test blocks 3, 9, 16, 22 read once, at step 6",
        "reproduction_of_v4": repro, "v4_val_macro_f1_reported": v4_reported,
        "written_before_any_experiment": True,
    }
    (REPORTS / "protocol.json").write_text(json.dumps(proto, indent=1), encoding="utf-8")

    # ---- SNR curve on validation: v4 and the hand rules
    R_val = H.rule_predictions(va)
    np.save(CACHE / "rules_val.npy", R_val)
    curve_v4, _ = H.snr_recall(va, H_saved, "val")
    curve_rule, _ = H.snr_recall(va, R_val, "val")
    snr = {"v4": curve_v4.reset_index().to_dict("records"), "rule": curve_rule.reset_index().to_dict("records")}
    (REPORTS / "snr_val_step0.json").write_text(json.dumps(snr, indent=1, default=str), encoding="utf-8")

    m_rule, _ = H.evaluate(va, R_val.astype(np.float32), th=np.full(len(LABELS), 0.5))
    H.log_rows([H.row(0, "v4 XGBoost (as saved)", m_saved, True, "starting point"),
                H.row(0, "hand rules (reference)", m_rule, None, "no learning, for comparison only")])
    state = {"step": 0, "duration_features": False, "weights": "current", "objective": "softprob", "gamma": None,
             "params": {}, "temperature": None, "best_val": {k: m_saved[k] for k in
                                                              ("macro_f1", "false_alarms_per_house_day")},
             "best_label": "v4 XGBoost (as saved)"}
    H.save_state(state)
    (REPORTS / "step0_detail.json").write_text(json.dumps(
        {"v4_saved": m_saved, "hand_rules": m_rule}, indent=1, default=float), encoding="utf-8")

    print("\nper type, val F1 (v4 as saved):")
    for l in LABELS:
        print(f"  {l:28s} {m_saved['per_type_f1'][l]:.3f}")
    print("\nSNR band   v4 recall   rule recall   events")
    for a, b in zip(snr["v4"], snr["rule"]):
        print(f"  {str(a['band']):8s} {a['recall'] if a['recall'] == a['recall'] else float('nan'):9.3f} "
              f"{b['recall'] if b['recall'] == b['recall'] else float('nan'):11.3f}   {a['events']}")
    print("\nhard-negative FA per kind (val):", {k: round(v, 3) for k, v in m_saved["hn_fa_per_kind"].items()})
    print("\nwritten", REPORTS / "protocol.json")


if __name__ == "__main__":
    main()
