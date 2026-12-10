"""Step 23 - Score the six single-house models on the 11 anomaly types the platform reports.

meter_fault = meter_drift, meter_noise, meter_bias_current or voltage_sensor_fault: a step is a meter fault in the truth when any
of the four labels is set, and the model flags a meter fault when any of its four per-type flags is on (each type keeps the
model's own validation-tuned threshold). No model is retrained or changed; only the way the same outputs are scored.
Reads  models/single_house/<model>_P_val.npy, <model>_P_test.npy, <model>_results.json, data/02_injected/labels.parquet
Writes models/single_house/results_11_types.json and reports/benchmark_single_house_11_types.csv
Usage: python 23_score_11_types.py [--retune hist_gb,mlp]
  --retune: models whose probabilities come from a re-fit (23b) rather than the saved file: thresholds are tuned again on validation.
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

import ml_common as mc
from common import D_INJ, LABEL_INFO, LABELS, MODELS, REPORTS

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--retune", default="")
RETUNE = set(filter(None, ap.parse_args().retune.split(",")))
ALGOS = ["xgboost", "lightgbm", "random_forest", "hist_gb", "mlp", "extra_trees"]
MEM = ["meter_drift", "meter_noise", "meter_bias_current", "voltage_sensor_fault"]
L11 = [l for l in LABELS if l not in MEM]
L11.insert(L11.index("meter_dropout") + 1, "meter_fault")
MI = [LABELS.index(m) for m in MEM]


def merge(Y):
    out = np.zeros((len(Y), len(L11)), np.int8)
    for j, l in enumerate(L11):
        out[:, j] = Y[:, MI].max(1) if l == "meter_fault" else Y[:, LABELS.index(l)]
    return out


# the shared metric code reads these module globals: point it at the 11 types
mc.LABELS = L11
mc.LAB_CAT = np.array([mc.CATS.index("sensor_problem" if l == "meter_fault" else LABEL_INFO[l][2]) for l in L11])
mc._EVENT_LABEL.update({k: ("meter_fault" if v in MEM else v) for k, v in list(mc._EVENT_LABEL.items())})

lab = pd.read_parquet(D_INJ / "labels.parquet")
te, va = lab[lab.split == "test"].reset_index(drop=True), lab[lab.split == "val"].reset_index(drop=True)
Y14te, Y14va = te[LABELS].to_numpy(np.int8), va[LABELS].to_numpy(np.int8)
Y11te, Y11va = merge(Y14te), merge(Y14va)
ev = te[["house_id", "timestamp", "event_id_1", "event_id_2", "n_labels"]].copy()
for j, l in enumerate(L11):
    ev[l] = Y11te[:, j]

out = {"labels": L11, "meter_fault_covers": MEM}
rows = []
for name in ALGOS:
    d = MODELS / "single_house"
    R = json.loads((d / f"{name}_results.json").read_text())
    Pte, Pva = np.load(d / f"{name}_P_test.npy"), np.load(d / f"{name}_P_val.npy")
    th = np.array(R["thresholds"])
    if name in RETUNE:
        th = mc.tune_thresholds(Y14va, Pva)
        for j in range(len(LABELS)):
            if Y14va[:, j].sum() and average_precision_score(Y14va[:, j], Pva[:, j]) < 0.5:
                th[j] = 1.01
        off14 = [LABELS[j] for j in range(len(LABELS)) if th[j] > 1]
    else:
        off14 = R["disabled_labels"]
    Yh_te, Yh_va = merge(mc.decide(Pte, th)), merge(mc.decide(Pva, th))
    pm, per = mc.point_metrics(Y11te, Yh_te)
    em, _ = mc.event_metrics(ev, Yh_te)
    pm.update({k: v for k, v in em.items() if k != "per_label"})
    pm["val_macro_f1"] = float(f1_score(Y11va, Yh_va, average="macro", zero_division=0))
    pm["fit_seconds"] = R["overall"]["fit_seconds"]
    if name not in RETUNE:                                     # detection is unchanged by construction: check it
        for k in ("detect_precision", "detect_recall", "detect_f1", "false_alarms_per_house_day"):
            assert abs(pm[k] - R["overall"][k]) < 1e-6, (name, k)
    dis = [l for l in off14 if l not in MEM] + (["meter_fault"] if all(m in off14 for m in MEM) else [])
    out[name] = {"overall": pm, "per_label": per, "event_per_label": em["per_label"], "disabled_labels": dis,
                 "thresholds_retuned_on_validation": name in RETUNE}
    rows.append({"model": name, "val_macro_f1": pm["val_macro_f1"], "test_macro_f1": pm["macro_f1"], "detect_precision": pm["detect_precision"],
                 "detect_recall": pm["detect_recall"], "detect_f1": pm["detect_f1"], "event_recall": pm["event_recall_macro"],
                 "event_precision": pm["event_precision_macro"], "false_alarms_per_house_day": pm["false_alarms_per_house_day"],
                 "real_vs_sensor_acc": pm["event_vs_sensor_acc"], "two_label_exact": pm["subset_accuracy_2labels"],
                 "fit_seconds": pm["fit_seconds"], **{f"f1_{l}": per[l]["f1"] for l in L11}})
    print(f"{name}: macro F1 over 11 types {pm['macro_f1']:.4f} (val {pm['val_macro_f1']:.4f}); meter_fault F1 {per['meter_fault']['f1']:.3f}")
(MODELS / "single_house" / "results_11_types.json").write_text(json.dumps(out, indent=1, default=float))
pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).round(4).to_csv(REPORTS / "benchmark_single_house_11_types.csv", index=False)
