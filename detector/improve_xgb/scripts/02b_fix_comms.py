"""Step 2b - targeted fix for the one regression step 1 introduced: false alarms on hn_comms_maintenance rose
(0.472 -> 0.620 on validation). In v4 a planned comms maintenance and a meter dropout write the SAME signal (P, Q,
S... = NaN) with nearly the same duration law (lognormal, median 2.5 h; caps 24 h vs 36 h); only the hour of day
differs (maintenance in working hours), and hour_sin / hour_cos are already features. The two step-1 columns that
count the length of the NaN run (dur_run_p_nan, dur_epi_p_nan) therefore add no separating signal and may only
push long maintenance windows toward "dropout". Variant: the retained configuration WITHOUT those two columns.
Validation only, same retention rule (harness.is_better). Test not read.
"""
import json
import sys
from pathlib import Path

import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import OWN_MODELS, REPORTS  # noqa: E402
import harness as H  # noqa: E402
from dur_features import add_duration_features  # noqa: E402

DROP = ["dur_run_p_nan", "dur_epi_p_nan"]


def main():
    proto, state = H.load_protocol(), H.load_state()
    assert state["duration_features"], "step 2b only makes sense when the duration features were retained"
    feats, train, va, te = H.build_data(extra=add_duration_features)
    del te
    base_drop = list(state.get("drop", []))
    r = H.train_xgb(train, va, feats, params=state["params"], weights=state["weights"], objective=state["objective"],
                    gamma=state["gamma"] or 2.0, drop=base_drop + DROP)
    m, _ = H.evaluate(va, r["P_val"])
    ok, why = H.is_better(m, state["best_val"], proto)
    prev = json.loads((REPORTS / "step2_detail.json").read_text()) if (REPORTS / "step2_detail.json").exists() else {}
    print(f"without {DROP}: val macro F1 {m['macro_f1']:.4f} (best {state['best_val']['macro_f1']:.4f}) | "
          f"FA/house-day {m['false_alarms_per_house_day']:.3f} | hn_comms_maintenance FA "
          f"{m['hn_fa_per_kind'].get('hn_comms_maintenance', float('nan')):.3f} | meter_dropout F1 "
          f"{m['per_type_f1']['meter_dropout']:.3f} -> {'RETAINED' if ok else 'not retained'}: {why}")
    H.log_rows([H.row(2, "2b: without the 2 NaN-run-length columns", m, ok, why)])
    if ok:
        state.update({"drop": base_drop + DROP, "step": 2,
                      "best_val": {k: m[k] for k in ("macro_f1", "false_alarms_per_house_day")},
                      "best_label": state["best_label"] + " - NaN-run columns"})
        joblib.dump({"model": r["model"], "features": r["features"]}, OWN_MODELS / "step2b.joblib", compress=3)
    else:
        state.setdefault("drop", base_drop)
    H.save_state(state)
    (REPORTS / "step2b_detail.json").write_text(json.dumps(
        {"dropped": DROP, "metrics": m, "retained": ok, "decision": why}, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
