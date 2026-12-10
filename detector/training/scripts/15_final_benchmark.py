"""Step 15 - Final model benchmark on the 11 anomaly types the platform reports.
Reads only results/detector/v4_test_merged.json (the platform's own streaming runtime on the test blocks); no model is run.
Output: docs/ml/EnergyMind_model_benchmark_final.pdf   Usage: python 15_final_benchmark.py
"""
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer

from report_style import LIGHT, MPL_FONT, box, footer_fn, s_b, s_bul, s_cap, s_h, s_sub, s_title, table

ROOT = Path(__file__).resolve().parents[3]
A = json.loads((ROOT / "results/detector/v4_test_merged.json").read_text())
OUT = ROOT / "docs/ml/EnergyMind_model_benchmark_final.pdf"
nm = lambda l: l.replace("_", " ")
assert len(A["per_type"]) == 11
mf = A["per_type"]["sensor_fault"]          # code name of the type shown as "meter fault"
h, d = A["hard_negatives"], A["detect"]

S = [Paragraph("Model benchmark: 11 anomaly types", s_title),
     Paragraph(f"Test blocks {', '.join(map(str, A['blocks']))} of dataset-v4 (never used for training or threshold tuning), "
               f"{A['houses']} houses, {A['steps']:,} steps. Scored by the platform's own streaming runtime, one step at a time, "
               "labels opened only after every step was scored.", s_sub)]
S.append(box(f"<b>Result.</b> Macro F1 <b>{A['macro_f1']:.3f}</b> over 11 anomaly types. Detecting that something is wrong: "
             f"precision {d['precision']:.3f}, recall {d['recall']:.3f}, F1 {d['f1']:.3f}. "
             f"{A['false_alarms_per_house_day']:.2f} false alarms per house-day. "
             f"Event recall {A['event_recall_macro']:.3f} (macro): most injected events are found, at the price of many alarms."))

S.append(Paragraph("1. The 11 types", s_h))
S.append(Paragraph("Grid events: localized grid outage, sustained undervoltage, transformer overload. Assets: battery charge failure, "
                   "battery discharge failure, PV partial shading. Data and meters: meter frozen, meter dropout, "
                   "<b>meter fault</b> (the meter's reading is off: drift, noise, current bias or a voltage-sensor fault), "
                   "falsified under-report, falsified replay.", s_b))

S.append(Paragraph("2. Per type", s_h))
rows = [["Anomaly type", "Precision", "Recall", "F1", "Events found"]]
for l, v in A["per_type"].items():
    rows.append([("<b>meter fault</b>" if l == "sensor_fault" else nm(l)), f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1']:.3f}", f"{v['events_found']}/{v['events']}"])
rows.append(["<b>Macro F1</b>", "", "", f"<b>{A['macro_f1']:.3f}</b>", ""])
n = len(rows) - 1
S.append(table(rows, [66 * mm, 24 * mm, 24 * mm, 24 * mm, 28 * mm], num_from=1, extra=[("BACKGROUND", (0, n), (-1, n), LIGHT)]))
S.append(Paragraph(f"Meter fault: {mf['steps_labelled']:,} steps labelled and {mf['steps_flagged']:,} flagged; {mf['alarm_runs']} alarm episodes, "
                   f"{mf['alarm_runs_on_an_event']} on a real event. Source: <font name='M'>results/detector/</font>.", s_cap))

plt.rcParams.update({"font.family": MPL_FONT, "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
items = sorted(A["per_type"].items(), key=lambda kv: -kv[1]["f1"])
f, ax = plt.subplots(figsize=(6.3, 3.4), dpi=200)
labs = ["meter fault" if k == "sensor_fault" else nm(k) for k, _ in items]
vals = [v["f1"] for _, v in items]
ax.barh(labs, vals, color=["#256abf" if k == "sensor_fault" else "#9ec5f4" for k, _ in items], height=0.62)
for y, v in enumerate(vals):
    ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=8, color="#52514e")
ax.set_xlim(0, 1.08); ax.invert_yaxis(); ax.set_xlabel("F1 on the test blocks"); ax.tick_params(axis="y", length=0)
f.tight_layout(); buf = io.BytesIO(); f.savefig(buf, format="png", facecolor="white"); plt.close(f); buf.seek(0)
S.append(KeepTogether([Image(buf, width=150 * mm, height=150 * mm * 3.4 / 6.3), Paragraph("Figure 1. F1 per anomaly type.", s_cap)]))

S.append(Paragraph("3. Detection and hard negatives", s_h))
rows = [["Measure", "Value"],
        ["Detection precision / recall / F1", f"{d['precision']:.3f} / {d['recall']:.3f} / {d['f1']:.3f}"],
        ["False alarms per house-day", f"{A['false_alarms_per_house_day']:.3f}"],
        ["Hard negatives alarmed", f"{h['alarmed']} of {h['windows']} ({h['alarmed_share']:.1%})"],
        ["Event recall (macro) / event precision (macro)", f"{A['event_recall_macro']:.3f} / {A['event_precision_macro']:.3f}"]]
S.append(table(rows, [90 * mm, 70 * mm], num_from=1))
S.append(Spacer(1, 3))
S.append(Paragraph(f"{h['alarmed']} of the {h['windows']} ordinary-but-unusual windows (holiday, cloud passage, voltage dip, heavy-load day, "
                   "meter exchange) still raise an alarm. This is the main weakness of the detector, and the reason the platform never acts on "
                   "a detector verdict alone: an agent tests it against the readings, the physics and the neighbours first.", s_b))
S.append(Paragraph("4. Limits", s_h))
for t in [f"Meter fault stays below the macro mean (F1 {mf['f1']:.3f} against {A['macro_f1']:.3f}, precision {mf['precision']:.3f}): "
          f"{mf['alarm_runs']} alarm episodes, {mf['alarm_runs_on_an_event']} on a real event.",
          "Simulated feeder, injected anomalies: not field performance. Between 4 and 52 events per type, only 4 to 7 for five of them: small samples, wide uncertainty.",
          "Battery discharge failure (F1 0.20) is weak and is reported as such."]:
    S.append(Paragraph(t, s_bul, bulletText="•"))
C6 = json.loads((ROOT / "detector/single_house_models/models/single_house/results_11_types.json").read_text())
fa = lambda k: C6[k]["overall"]["false_alarms_per_house_day"]
S.append(Paragraph("5. Why XGBoost", s_h))
S.append(Paragraph(
    "The platform runs XGBoost. We compared six supervised models on the same data and splits (dataset v3, 11 types; "
    "docs/report/why-xgboost.md). Their macro F1 lies within 0.03 of each other (0.79 to 0.82), so accuracy alone does not choose. "
    f"XGBoost raises {fa('xgboost'):.3f} false alarms per house-day (Random Forest {fa('random_forest'):.3f}, MLP {fa('mlp'):.3f}, "
    f"Extra Trees {fa('extra_trees'):.3f}) and its alarms are {C6['xgboost']['overall']['detect_precision'] * 100:.1f} % precise, the highest of the six. "
    "Its trees give exact SHAP values for every alarm, its weights load from a JSON file without a pickle, and missing readings need no imputation. "
    f"LightGBM is as accurate (macro F1 {C6['lightgbm']['overall']['macro_f1']:.3f} against {C6['xgboost']['overall']['macro_f1']:.3f}) and was an equally defensible "
    "choice; Random Forest has a slightly higher macro F1 at the price of more false alarms. The numbers of this report (dataset v4, with hard negatives) are not "
    "comparable with those of the six-model comparison.", s_b))
SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                  title="EnergyMind Tunisia: model benchmark, 11 anomaly types", author="EnergyMind").build(
    S, onFirstPage=footer_fn("EnergyMind Tunisia · Model benchmark"), onLaterPages=footer_fn("EnergyMind Tunisia · Model benchmark"))
print("ok", OUT)
