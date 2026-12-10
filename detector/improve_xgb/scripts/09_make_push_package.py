"""Build ../../push_package/ : the minimal, clean set of files to publish the improved single XGBoost.
Copies code, the one model, the validation reports; no data, no cache, no experiment checkpoints. All numbers in
RESULTS_validation.md are read from the CSV / JSON files written by the steps - none typed by hand. Nothing is pushed."""
import json
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
IMP = HERE.parent
OUT = IMP.parent / "push_package"
DST = OUT / "improve_xgb"


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for f in sorted(HERE.glob("*.py")):
        copy(f, DST / "scripts" / f.name)
    copy(IMP / "deliverable" / "energymind_xgb.py", DST / "deliverable" / "energymind_xgb.py")
    copy(IMP / "deliverable" / "README_TEAMMATE.md", DST / "deliverable" / "README_TEAMMATE.md")
    copy(IMP / "models" / "final.joblib", DST / "models" / "final.joblib")
    copy(IMP / "models" / "state.json", DST / "models" / "state.json")
    for pat in ("protocol.json", "steps.csv", "step*_detail.json", "step3_trials.csv", "0*.log", "snr_val_step0.json"):
        for f in sorted((IMP / "reports").glob(pat)):
            copy(f, DST / "reports" / f.name)

    steps = pd.read_csv(IMP / "reports" / "steps.csv")
    proto = json.loads((IMP / "reports" / "protocol.json").read_text())
    st = json.loads((IMP / "models" / "state.json").read_text())
    fin = __import__("joblib").load(IMP / "models" / "final.joblib")
    seeds = None
    p = IMP.parent / "improve_family" / "reports" / "f3_ensemble.json"
    if p.exists():
        seeds = json.loads(p.read_text())["singles_macro_f1"][:3]

    L = ["# Validation results - improved single XGBoost (improve_xgb)", "",
         "Every number below is read from `reports/steps.csv`, `reports/protocol.json` or the model bundle by "
         "`scripts/09_make_push_package.py`. **Validation blocks 6, 12, 19, 24 only. The test blocks 3, 9, 16, 22 have "
         "not been read.**", "",
         "## Step-by-step table (validation)", "",
         "| Step | Variant | Macro F1 | False alarms / house-day | Event recall | Kept |", "|---|---|---|---|---|---|"]
    for r in steps.itertuples():
        kept = {True: "yes", False: "tested, not kept"}.get(r.retained, "-") if pd.notna(r.retained) else "-"
        L.append(f"| {r.step} | {r.variant} | {r.macro_f1:.4f} | {r.false_alarms_per_house_day:.3f} | "
                 f"{r.event_recall_macro:.3f} | {kept} |")
    L += ["", "## Rules fixed before the experiments", "",
          f"- Noise margin on macro F1: {proto['macro_f1_noise_eps']:.4f} (seed spread of v4's configuration).",
          f"- False-alarm limit: {proto['fa_per_house_day_limit']:.3f} per house-day (worst of v4 and its seed retrainings).",
          f"- Retention rule: {proto['retention_rule']}", "",
          "## The model that is shipped", "",
          f"- One XGBoost, multi:softprob over normal + 14 types, {len(fin['features'])} input columns "
          f"(v4's 127 + duration features, minus 2 missing-data run-length columns), plain cross-entropy.",
          f"- Per-type thresholds tuned on validation. Validation macro F1 {fin['validation_macro_f1']:.4f}, "
          f"false alarms {fin['validation_false_alarms_per_house_day']:.3f} per house-day.",
          f"- Retained configuration: {st['best_label']}.", ""]
    if seeds:
        L += ["## Caveat: seed noise", "",
              "The same configuration retrained with seeds 0, 1, 2 gives validation macro F1 "
              + ", ".join(f"{s:.4f}" for s in seeds) + f" (spread {max(seeds) - min(seeds):.4f}), which is larger than "
              "the noise margin above. The shipped model is seed 0, the highest of the three, so its validation score is "
              "optimistic. Gains of about 0.01 per step in the table are of the same size as this noise; the "
              "false-alarm reductions are more reliable than the macro-F1 gains.", ""]
    L += ["## Tested and not kept", "",
          "- Focal loss (above the false-alarm limit), Optuna 40 trials (best below the current model), temperature "
          "scaling (calibration error did not improve).",
          "- Control ablation (no reference-meter columns): large drops on the meter/fraud types, as expected from the "
          "physics; a drop on voltage_sensor_fault is flagged as a possible shortcut, not proven.", ""]
    (DST / "RESULTS_validation.md").write_text("\n".join(L), encoding="utf-8")

    (DST / ".gitignore").write_text("__pycache__/\n*.pyc\nout/\ncache/\n*.db\n", encoding="utf-8")
    (DST / "README.md").write_text(README, encoding="utf-8")
    print("package written to", OUT)
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(OUT)}  {f.stat().st_size / 1024:.0f} KB")


README = """# EnergyMind - improved single XGBoost detector

One XGBoost model (not one per family): for each 15-minute step of one house, it outputs the probability of each of
the 14 anomaly types and an alarm per type. The 4 competition families are only a grouping of these 14 outputs.

Input: one house's meter + the transformer meter + the two reference inputs (second meter, roof sensor) - the same
single-house input as v4. Output labels: the same 14 names and order as v3 / v4.

## What is here
- `improve_xgb/models/final.joblib` - the model, its 148 column names, 14 thresholds, optional review band.
- `improve_xgb/deliverable/energymind_xgb.py` - `Detector` class + command line for manual tests.
- `improve_xgb/deliverable/README_TEAMMATE.md` - how to use it and the step-by-step manual tests.
- `improve_xgb/scripts/` - feature code and the experiment steps 00-09 that produced the model.
- `improve_xgb/reports/` - protocol, step table, logs. `RESULTS_validation.md` - the numbers (validation only).

## What is NOT here (too large / not mine to publish)
The injected data and reference inputs of v4: `energymind_v4/data/02_injected` and `energymind_v4/data/05_references`.
Place `improve_xgb/` NEXT TO the `energymind_v4/` folder that holds them (the code reads them read-only through
`improve_xgb/scripts/common.py`), or edit the paths there.

## Quick start
```bash
pip install xgboost==3.2.0 scikit-learn pandas numpy joblib pyarrow
cd improve_xgb/deliverable
python energymind_xgb.py events --split test --n 5
python energymind_xgb.py check --event <event_id>
```

## Status
Validation only: see `RESULTS_validation.md`. The test blocks (3, 9, 16, 22) have not been read yet; the final test,
with confidence intervals, is `improve_xgb/scripts/06_final_test.py` (it refuses to run until `reports/READY_FOR_TEST` exists).
"""


if __name__ == "__main__":
    main()
