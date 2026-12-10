"""Step 5 - control ablation: the best version so far, re-trained WITHOUT the 7 ref_meter_* columns and without
inverter_status_code, transformer_loading_percent and battery_I_consistency. Validation only.

Not a candidate for the final model: it is a test for shortcuts. A drop concentrated on the types whose PHYSICS
depends on the removed signals (the gain faults on the reference meter, the overload on the transformer loading,
the battery faults on the inverter/battery channels) is expected and legitimate. A drop on types that have no
physical link to the removed columns would mean the model leant on them as a proxy - a shortcut.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import LABELS, REPORTS  # noqa: E402
import harness as H  # noqa: E402
from dur_features import add_duration_features  # noqa: E402

# which removed signal each type is PHYSICALLY expected to need (written before running)
EXPECTED_DEPENDENT = {
    "meter_bias_current": "ref_meter_*", "meter_drift": "ref_meter_*", "falsified_under_report": "ref_meter_*",
    "meter_noise": "ref_meter_*", "meter_frozen": "ref_meter_*",
    "transformer_overload": "transformer_loading_percent",
    "battery_charge_failure": "inverter / battery channels", "battery_discharge_failure": "inverter / battery channels",
}


def main():
    proto, state = H.load_protocol(), H.load_state()
    feats, train, va, te = H.build_data(extra=add_duration_features if state["duration_features"] else None)
    del te
    drop = [f for f in feats if f.startswith("ref_meter_")] + ["inverter_status_code", "transformer_loading_percent",
                                                                "battery_I_consistency"]
    assert len(drop) == 10 and all(d in feats for d in drop)
    full = H.train_xgb(train, va, feats, params=state["params"], weights=state["weights"],
                       objective=state["objective"], gamma=state["gamma"] or 2.0, drop=state.get("drop", ()))
    abl = H.train_xgb(train, va, feats, params=state["params"], weights=state["weights"],
                      objective=state["objective"], gamma=state["gamma"] or 2.0, drop=list(state.get("drop", ())) + drop)
    mf, _ = H.evaluate(va, full["P_val"])
    ma, _ = H.evaluate(va, abl["P_val"])
    print(f"best version          : val macro F1 {mf['macro_f1']:.4f} | FA/house-day {mf['false_alarms_per_house_day']:.3f}")
    print(f"without the 10 columns: val macro F1 {ma['macro_f1']:.4f} | FA/house-day {ma['false_alarms_per_house_day']:.3f}")
    print(f"dropped: {drop}")
    eps = proto["macro_f1_noise_eps"]
    per = []
    print(f"\n{'type':28s} {'full':>6s} {'ablated':>8s} {'delta':>7s}  expected to depend on")
    for l in LABELS:
        d = ma["per_type_f1"][l] - mf["per_type_f1"][l]
        dep = EXPECTED_DEPENDENT.get(l, "-")
        flag = ""
        if d < -0.05 and l not in EXPECTED_DEPENDENT:
            flag = "  <- drop on a type with NO physical link to the removed columns"
        per.append({"type": l, "full": mf["per_type_f1"][l], "ablated": ma["per_type_f1"][l], "delta": d,
                    "expected_dependent_on": dep, "unexpected_drop": bool(flag)})
        print(f"{l:28s} {mf['per_type_f1'][l]:6.3f} {ma['per_type_f1'][l]:8.3f} {d:+7.3f}  {dep}{flag}")
    unexpected = [p["type"] for p in per if p["unexpected_drop"]]
    verdict = ("no unexpected drop: every type that lost more than 0.05 F1 is one whose physics depends on a removed "
               "signal" if not unexpected else f"possible shortcut: unexpected drop on {unexpected}")
    print("\nverdict:", verdict)
    H.log_rows([H.row(5, "control: without ref_meter_* + 3 named columns", ma, None, verdict)])
    (REPORTS / "step5_detail.json").write_text(json.dumps(
        {"dropped": drop, "full": mf, "ablated": ma, "per_type": per, "verdict": verdict, "noise_eps": eps},
        indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
