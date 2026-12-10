"""Step 2 - class weighting of the loss (weighted loss; Luo et al. 2024, arXiv 2407.14381, cited as requested in
the brief) and focal loss (Lin et al. 2017). Compared on VALIDATION; the test is not read.

  plain CE            : multi:softprob, every training row weight 1 (no class weight)
  current weights     : v4's per-label weights, median/count clipped to [1, 25] - the current model (not re-run)
  sqrt weights        : the square root of v4's weights (a softer version)
  focal, gamma = 2    : custom softmax focal loss with v4's weights as the alpha term
  custom CE, gamma = 0: the SAME custom code path with gamma = 0, which is mathematically weighted cross-entropy -
                        a control: if it does not land near the current model, the focal comparison is confounded
                        by the code path, not by the loss, and the report says so.
"""
import json
import sys
from pathlib import Path

import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import LABELS, OWN_MODELS, REPORTS  # noqa: E402
import harness as H  # noqa: E402
from dur_features import add_duration_features  # noqa: E402

VARIANTS = [("plain CE (no class weight)", "none", "softprob", None),
            ("sqrt of v4 weights", "sqrt", "softprob", None),
            ("focal loss gamma=2 (+ v4 weights)", "current", "focal", 2.0),
            ("control: custom CE gamma=0 (+ v4 weights)", "current", "focal", 0.0)]


def main():
    proto, state = H.load_protocol(), H.load_state()
    feats, train, va, te = H.build_data(extra=add_duration_features if state["duration_features"] else None)
    del te
    best, best_m, rows, detail = None, state["best_val"], [], {}
    for name, w, obj, g in VARIANTS:
        r = H.train_xgb(train, va, feats, weights=w, objective=obj, gamma=g if g is not None else 2.0,
                        params=state["params"])
        m, _ = H.evaluate(va, r["P_val"])
        control = name.startswith("control")
        ok, why = (False, "control run, not a candidate") if control else H.is_better(m, state["best_val"], proto)
        print(f"{name:44s} val macro F1 {m['macro_f1']:.4f} | FA/house-day {m['false_alarms_per_house_day']:.3f} | "
              f"{r['best_iteration']:4d} trees {r['fit_seconds']:4.0f}s -> {'better' if ok else 'no'}: {why}")
        detail[name] = {"metrics": m, "fit_seconds": r["fit_seconds"], "best_iteration": r["best_iteration"],
                        "decision": why, "better_than_current": ok}
        rows.append((name, m, ok, why, w, obj, g, r))
        if ok and (best is None or m["macro_f1"] > best_m["macro_f1"]):
            best, best_m = (name, w, obj, g, r), m

    cur = state["best_val"]["macro_f1"]
    ctrl = detail["control: custom CE gamma=0 (+ v4 weights)"]["metrics"]["macro_f1"]
    detail["control_gap_vs_current"] = ctrl - cur
    print(f"\ncontrol: custom-objective CE (gamma=0) {ctrl:.4f} vs current model {cur:.4f} -> gap {ctrl - cur:+.4f} "
          f"(noise margin {proto['macro_f1_noise_eps']:.4f})")

    log = []
    for name, m, ok, why, w, obj, g, r in rows:
        retained = (best is not None and name == best[0])
        note = why if not name.startswith("control") else "control of the custom-objective code path"
        log.append(H.row(2, name, m, retained if not name.startswith("control") else None, note))
    H.log_rows(log)
    if best is not None:
        name, w, obj, g, r = best
        state.update({"step": 2, "weights": w, "objective": obj, "gamma": g,
                      "best_val": {k: best_m[k] for k in ("macro_f1", "false_alarms_per_house_day")},
                      "best_label": name})
        joblib.dump({"model": r["model"], "features": r["features"]}, OWN_MODELS / "step2.joblib", compress=3)
        print(f"\nRETAINED: {name}")
    else:
        print("\nnone of the variants beats the current weighting -> step 2 tested, not retained")
    H.save_state(state)
    (REPORTS / "step2_detail.json").write_text(json.dumps(detail, indent=1, default=float), encoding="utf-8")
    print("\nper type val F1:", "".join(f"\n  {l:28s} " + "  ".join(f"{detail[n]['metrics']['per_type_f1'][l]:.3f}"
                                                                       for n, *_ in VARIANTS) for l in LABELS))


if __name__ == "__main__":
    main()
