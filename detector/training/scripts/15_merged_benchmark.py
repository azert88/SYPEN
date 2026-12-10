"""Step 15 - Benchmark addendum: the four sensor types reported as ONE type, `sensor_fault` (14 -> 11 types).
Reads only results/detector/v4_test.json (before) and results/detector/v4_test_merged.json (after); no model is run.
Output: docs/ml/EnergyMind_model_benchmark_sensor_fault.pdf   Usage: python 15_merged_benchmark.py
"""
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer

from report_style import LIGHT, MPL_FONT, box, footer_fn, s_b, s_bul, s_cap, s_h, s_sub, s_title, table

ROOT = Path(__file__).resolve().parents[3]
B = json.loads((ROOT / "results/detector/v4_test.json").read_text())
A = json.loads((ROOT / "results/detector/v4_test_merged.json").read_text())
OUT = ROOT / "docs/ml/EnergyMind_model_benchmark_sensor_fault.pdf"
MEMBERS = A["merged"]["sensor_fault"]
sf, nm = A["per_type"]["sensor_fault"], lambda l: l.replace("_", " ")
assert abs(A["before"]["macro_f1"] - B["macro_f1"]) < 1e-12 and len(B["per_type"]) == 14 and len(A["per_type"]) == 11
assert A["hard_negatives"]["alarmed"] == B["hard_negatives"]["alarmed"] == 181

S = [Paragraph("Four meter faults, one type: <i>meter fault</i> (code name sensor_fault)", s_title),
     Paragraph("Addendum to the model benchmark. Test blocks of dataset-v4, 13 houses, 69,888 steps. Same model, same "
               "thresholds: only the way the output is reported changed.", s_sub)]
S.append(box(f"<b>Result.</b> Macro F1 goes from <b>{B['macro_f1']:.3f}</b> over 14 types to <b>{A['macro_f1']:.3f}</b> over 11. "
             f"<i>meter fault</i>: precision {sf['precision']:.3f}, recall {sf['recall']:.3f}, F1 {sf['f1']:.3f}; "
             f"<b>{sf['events_found']} of {sf['events']}</b> events found (before: "
             + ", ".join(f"{nm(m).replace('meter ', '').replace(' current', '')} {B['per_type'][m]['events_found']}/{B['per_type'][m]['events']}"
                         for m in MEMBERS) + "). Detection (anomaly or not) and false alarms are unchanged."))
S.append(Paragraph("1. Why merge", s_h))
S.append(Paragraph("The four types, <font name='M'>" + "</font>, <font name='M'>".join(MEMBERS) + "</font>, share one physical "
                   "symptom, the meter's reading is off, and one human action, recalibrate or replace the meter. Telling "
                   "a drift from a bias from noise changes nothing for the person sent to the pole, and the model tells them apart only weakly "
                   "(the reason given in <font name='M'>services/.../detector/merge.py</font>; their own F1 runs from 0.28 to 0.84, section 3). Reporting them as one type keeps the "
                   "information that matters and stops scoring a distinction no one acts on.", s_b))
S.append(Paragraph("2. How the merge is done", s_h))
S.append(Paragraph(A["merge_method"][0].upper() + A["merge_method"][1:].replace("`", "").replace("&", "&amp;") + " The model weights are untouched.", s_b))
d = A["or_of_thresholds_differs_steps"]["sensor_fault"]
S.append(Paragraph(f"Caveat: the detector's <font name='M'>anomalies</font> column lists at most two flags per step, so the OR of the "
                   f"four flags differs from the OR of the four thresholds on {d} of {A['steps']:,} steps. The figures here use the "
                   "listed flags.", s_b))

S.append(Paragraph("3. Per type, before and after", s_h))
rows = [["Anomaly type", "Precision", "Recall", "F1", "Events found", "State"]]
ext = []
for l, v in B["per_type"].items():
    if l in MEMBERS:
        rows.append([nm(l), f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1']:.3f}", f"{v['events_found']}/{v['events']}", "merged"])
    else:
        a = A["per_type"][l]
        assert a == v or abs(a["f1"] - v["f1"]) < 1e-9
        rows.append([nm(l), f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1']:.3f}", f"{v['events_found']}/{v['events']}", "unchanged"])
rows.append(["<b>meter fault</b> (the four above)", f"<b>{sf['precision']:.3f}</b>", f"<b>{sf['recall']:.3f}</b>", f"<b>{sf['f1']:.3f}</b>",
             f"<b>{sf['events_found']}/{sf['events']}</b>", "<b>new row</b>"])
rows.append(["<b>Macro F1</b>", "", "", f"<b>{B['macro_f1']:.3f} (14 types) / {A['macro_f1']:.3f} (11 types)</b>", "", ""])
n = len(rows) - 1
S.append(table(rows, [58 * mm, 20 * mm, 20 * mm, 30 * mm, 24 * mm, 18 * mm], num_from=1,
               extra=[("BACKGROUND", (0, n - 1), (-1, n), LIGHT), ("SPAN", (3, n), (4, n))]))
S.append(Paragraph("Steps labelled and flagged for meter fault: "
                   f"{sf['steps_labelled']:,} and {sf['steps_flagged']:,}. Alarm episodes: {sf['alarm_runs']}, of which "
                   f"{sf['alarm_runs_on_an_event']} sit on a real event. Source: <font name='M'>results/detector/v4_test.json</font> "
                   "and <font name='M'>v4_test_merged.json</font>.", s_cap))

plt.rcParams.update({"font.family": MPL_FONT, "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
f, ax = plt.subplots(figsize=(6.3, 2.2), dpi=200)
labs = [nm(m) for m in MEMBERS] + ["meter fault (merged)"]
vals = [B["per_type"][m]["f1"] for m in MEMBERS] + [sf["f1"]]
bars = ax.barh(labs, vals, color=["#9ec5f4"] * 4 + ["#256abf"], height=0.6)
for y, v in enumerate(vals):
    ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=8, color="#52514e")
ax.set_xlim(0, 1); ax.invert_yaxis(); ax.set_xlabel("F1 on the test blocks"); ax.tick_params(axis="y", length=0)
f.tight_layout(); buf = io.BytesIO(); f.savefig(buf, format="png", facecolor="white"); plt.close(f); buf.seek(0)
S.append(KeepTogether([Image(buf, width=150 * mm, height=150 * mm * 2.2 / 6.3),
                       Paragraph("Figure 1. F1 of each of the four types and of the merged type.", s_cap)]))

S.append(Paragraph("4. Detection and hard negatives: unchanged", s_h))
h, hb = A["hard_negatives"], B["hard_negatives"]
rows = [["Measure", "Before (14 types)", "After (11 types)"],
        ["Detection precision / recall / F1", f"{B['detect']['precision']:.3f} / {B['detect']['recall']:.3f} / {B['detect']['f1']:.3f}",
         f"{A['detect']['precision']:.3f} / {A['detect']['recall']:.3f} / {A['detect']['f1']:.3f}"],
        ["False alarms per house-day", f"{B['false_alarms_per_house_day']:.3f}", f"{A['false_alarms_per_house_day']:.3f}"],
        ["Hard negatives alarmed", f"{hb['alarmed']} of {hb['windows']} ({hb['alarmed_share']:.1%})", f"{h['alarmed']} of {h['windows']} ({h['alarmed_share']:.1%})"],
        ["Event recall (macro) / event precision (macro)", f"{B['event_recall_macro']:.3f} / {B['event_precision_macro']:.3f}",
         f"{A['event_recall_macro']:.3f} / {A['event_precision_macro']:.3f}"]]
S.append(table(rows, [70 * mm, 50 * mm, 50 * mm], num_from=1))
S.append(Spacer(1, 3))
S.append(Paragraph("A merged type only changes the name of an alarm, so detection and the hard negatives cannot move: 181 of the 404 "
                   "ordinary-but-unusual windows (holiday, cloud passage, voltage dip, heavy-load day, meter exchange) still raise an alarm. "
                   "The 44.8 % is the honest weakness of this model; the merge does not hide or fix it.", s_b))
S.append(Paragraph("5. Limits", s_h))
for t in ["Part of the gain comes from the arithmetic of merging, not from a better model: a confusion between two merged types "
          "is no longer an error. Macro F1 over 11 types and over 14 types are not the same scale.",
          f"meter fault stays below the macro mean (F1 {sf['f1']:.3f} against {A['macro_f1']:.3f}, precision {sf['precision']:.3f}): {sf['alarm_runs']} alarm episodes, {sf['alarm_runs_on_an_event']} on a real event.",
          "Simulated feeder, injected anomalies: not field performance. Six test events per original sensor type: small samples."]:
    S.append(Paragraph(t, s_bul, bulletText="•"))
SimpleDocTemplate(str(OUT), pagesize=__import__("reportlab.lib.pagesizes", fromlist=["A4"]).A4, leftMargin=20 * mm, rightMargin=20 * mm,
                  topMargin=16 * mm, bottomMargin=18 * mm, title="EnergyMind Tunisia: meter fault merge", author="EnergyMind").build(
    S, onFirstPage=footer_fn("EnergyMind Tunisia · Model benchmark addendum"), onLaterPages=footer_fn("EnergyMind Tunisia · Model benchmark addendum"))
print("ok", OUT)
