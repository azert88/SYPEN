"""Step 1 - duration and dynamics features (dur_features.py). Goal: fewer false alarms on the hard negatives that
look like the real fault for a few steps (overload / voltage transients, a legal shallow dip, planned maintenance).
Same model, same weights, same training rows - only the 23 new columns are added. Measured on VALIDATION only.
"""
import json
import sys
from pathlib import Path

import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import LABELS, OWN_MODELS, REPORTS  # noqa: E402
import harness as H  # noqa: E402
from dur_features import DUR_COLUMNS, add_duration_features  # noqa: E402

TARGET_HN = ["hn_overload_transient", "hn_voltage_transient", "hn_voltage_dip_ok", "hn_comms_maintenance"]


def main():
    proto, state = H.load_protocol(), H.load_state()
    feats, train, va, te = H.build_data(extra=add_duration_features)
    del te
    assert all(c in feats for c in DUR_COLUMNS)
    before = json.loads((REPORTS / "step0_detail.json").read_text())["v4_saved"]

    r = H.train_xgb(train, va, feats, weights=state["weights"], objective=state["objective"],
                    gamma=state["gamma"] or 2.0, params=state["params"])
    m, Hv = H.evaluate(va, r["P_val"])
    ok, why = H.is_better(m, state["best_val"], proto)
    print(f"with duration features: val macro F1 {m['macro_f1']:.4f} (best {state['best_val']['macro_f1']:.4f}) | "
          f"FA/house-day {m['false_alarms_per_house_day']:.3f} | hard-negative FA {m['hn_false_alarm_rate']:.3f} | "
          f"{r['best_iteration']} trees, {r['fit_seconds']:.0f}s -> {'RETAINED' if ok else 'not retained'}: {why}")

    hn = {k: {"before": before["hn_fa_per_kind"].get(k), "after": m["hn_fa_per_kind"].get(k)}
          for k in sorted(set(before["hn_fa_per_kind"]) | set(m["hn_fa_per_kind"]))}
    print("\nfalse-alarm rate per hard negative (val)        before    after")
    for k, v in hn.items():
        tag = "  <- target" if k in TARGET_HN else ""
        print(f"  {k:28s} {v['before'] if v['before'] is not None else float('nan'):8.3f} "
              f"{v['after'] if v['after'] is not None else float('nan'):8.3f}{tag}")
    print("\nper type val F1                 before   after")
    for l in LABELS:
        print(f"  {l:28s} {before['per_type_f1'][l]:.3f}   {m['per_type_f1'][l]:.3f}")

    curve, _ = H.snr_recall(va, Hv, "val")
    (REPORTS / "step1_detail.json").write_text(json.dumps(
        {"metrics": m, "hn_before_after": hn, "fit_seconds": r["fit_seconds"], "best_iteration": r["best_iteration"],
         "decision": why, "retained": ok, "snr_val": curve.reset_index().to_dict("records")},
        indent=1, default=str), encoding="utf-8")
    H.log_rows([H.row(1, "+ duration/dynamics features (23 cols)", m, ok, why)])
    if ok:
        state.update({"step": 1, "duration_features": True, "best_val": {k: m[k] for k in
                      ("macro_f1", "false_alarms_per_house_day")}, "best_label": "+ duration features"})
        joblib.dump({"model": r["model"], "features": r["features"]}, OWN_MODELS / "step1.joblib", compress=3)
    H.save_state(state)


if __name__ == "__main__":
    main()
