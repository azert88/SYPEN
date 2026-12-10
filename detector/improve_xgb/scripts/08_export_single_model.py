"""Export ONE model for the teammate: improve_xgb's single improved 14-type XGBoost (models/step2b.joblib), with the
per-type thresholds tuned on VALIDATION only (blocks 6, 12, 19, 24). The test blocks are NOT read by this script.

The bundle layout is what deliverable/energymind_xgb.py (class Detector) expects. 06_final_test.py, when the test is
released, retrains this same configuration deterministically (seed 0) and overwrites final.joblib with an identical model.
Temperature scaling was tested and not retained (step 4), so temperature = None. The optional review band is the one
chosen on validation in step 4 (<= 2 % of steps).
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import LABELS, OWN_MODELS, REPORTS  # noqa: E402
import harness as H  # noqa: E402
from dur_features import add_duration_features  # noqa: E402


def main():
    state = H.load_state()
    assert state["duration_features"] and state["weights"] == "none" and state["objective"] == "softprob"
    feats, train, va, te = H.build_data(extra=add_duration_features)
    del te, train
    b = joblib.load(OWN_MODELS / "step2b.joblib")
    _, P = H.predict(b["model"], va[b["features"]].to_numpy(np.float32))
    m, _ = H.evaluate(va, P)
    out = {"model": b["model"], "features": b["features"], "objective": "softprob", "temperature": None,
           "thresholds": m["thresholds"], "abstention_delta": state.get("abstention_delta", 0.0),
           "labels": list(LABELS), "duration_features": True, "disabled_labels": m["disabled"],
           "validation_macro_f1": m["macro_f1"], "validation_false_alarms_per_house_day": m["false_alarms_per_house_day"],
           "note": "one XGBoost (multi:softprob, 14 labels + normal); thresholds tuned on validation only; test unread"}
    joblib.dump(out, OWN_MODELS / "final.joblib", compress=3)
    print(f"final.joblib written: {len(b['features'])} features, val macro F1 {m['macro_f1']:.4f}, "
          f"FA/house-day {m['false_alarms_per_house_day']:.3f}, disabled labels {m['disabled']}")


if __name__ == "__main__":
    main()
