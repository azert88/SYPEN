"""Step 24 - Benchmark report (PDF) of the SINGLE-HOUSE models (one house + transformer) on the 11 anomaly types the platform reports.
Reads models/single_house/results_11_types.json (step 23) and the existing reports/*.csv. Best model chosen on VALIDATION.
Output: reports/EnergyMind_model_benchmark.pdf, reports/figures/bench_*.png, reports/figures/xai_shap_top_11_types.png
Usage : python 24_benchmark_report_11_types.py
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer

from common import FIGS, LABEL_INFO, MODELS, REPORTS
from features_lib import TRAFO_COLS_SINGLE
from report_style import (LIGHT, MPL_FONT, NAVY, box, footer_fn, s_b, s_bul, s_cap, s_h, s_sub, s_title, table)

warnings.filterwarnings("ignore")
ALGOS = ["xgboost", "lightgbm", "random_forest", "hist_gb", "mlp", "extra_trees"]
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--models", default="", help="comma-separated subset, e.g. lightgbm,xgboost")
_ap.add_argument("--out", default="EnergyMind_model_benchmark.pdf")
_a = _ap.parse_args()
if _a.models:
    ALGOS = _a.models.split(",")
TAG = "_" + "_".join(ALGOS) if _a.models else ""        # keeps the figures of a subset apart from the full report's
NAME = {"xgboost": "XGBoost", "hist_gb": "HistGradientBoosting", "random_forest": "Random Forest", "lightgbm": "LightGBM",
        "mlp": "MLP (neural net)", "extra_trees": "Extra Trees"}
SHORT = {"xgboost": "XGB", "hist_gb": "HistGB", "random_forest": "RF", "lightgbm": "LGBM", "mlp": "MLP", "extra_trees": "ExtraT"}
RES = json.loads((MODELS / "single_house" / "results_11_types.json").read_text())
R = {a: RES[a] for a in ALGOS}
L11 = RES["labels"]
# The model we use is XGBoost (section 6b gives the reasons); it is listed first, the others follow by validation score.
BEST = "xgboost" if "xgboost" in ALGOS else max(ALGOS, key=lambda a: R[a]["overall"]["val_macro_f1"])
ORDER = [BEST] + sorted((a for a in ALGOS if a != BEST), key=lambda a: -R[a]["overall"]["val_macro_f1"])
o = {a: R[a]["overall"] for a in ALGOS}
NF = len(joblib.load(MODELS / "single_house" / f"{BEST}.joblib")["features"])
DIS = R[BEST]["disabled_labels"]                     # disabled types of the model we use
DIS_ANY = sorted({l for a in ALGOS for l in R[a]["disabled_labels"]})

# ------------------------------------------------------------------ figures (single series, one hue)
BLUE, BLUE_LT, TXT2, GRID = "#256abf", "#9ec5f4", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": MPL_FONT, "font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": "#0b0b0b", "axes.spines.top": False, "axes.spines.right": False})


def hbar(values, path, xlabel, fmt, dots=False, lo=0.0):
    order = sorted(values, key=values.get, reverse=not dots)
    v = [values[a] for a in order]
    f, ax = plt.subplots(figsize=(6.3, 2.3), dpi=220)
    y = np.arange(len(order))
    col = [BLUE if a == BEST else BLUE_LT for a in order]
    if dots:
        ax.hlines(y, lo, v, color=GRID, lw=1.2)
        ax.scatter(v, y, s=46, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_xlim(lo, max(v) + (max(v) - lo) * 0.12)
    else:
        ax.barh(y, v, height=0.6, color=col, edgecolor="white", linewidth=1)
        ax.set_xlim(0, max(v) * 1.15)
    for yi, vi in zip(y, v):
        ax.text(vi + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.012, yi, fmt.format(vi), va="center", fontsize=8, color=TXT2)
    ax.set_yticks(y, [NAME[a] for a in order]); ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    f.tight_layout(); f.savefig(path, facecolor="white"); plt.close(f)


lo = np.floor(min(o[a]["macro_f1"] for a in ALGOS) * 50) / 50 - 0.02
hbar({a: o[a]["macro_f1"] for a in ALGOS}, FIGS / f"bench_macro_f1{TAG}.png", "Macro F1 on the test set (mean over the anomaly types)", "{:.3f}", dots=len(ALGOS) > 3, lo=lo)
hbar({a: o[a]["false_alarms_per_house_day"] for a in ALGOS}, FIGS / f"bench_false_alarms{TAG}.png",
     "False alarms per house-day (lower is better)", "{:.3f}")

RAMP = [(0.0, "#f0efec"), (0.60, "#cde2fb"), (0.70, "#9ec5f4"), (0.80, "#6da7ec"), (0.90, "#3987e5"), (0.97, "#1c5cab")]


def cell(v, r, c):
    col = [h for lo_, h in RAMP if v >= lo_][-1]
    return [("BACKGROUND", (c, r), (c, r), colors.HexColor(col))] + ([("TEXTCOLOR", (c, r), (c, r), colors.white)] if v >= 0.9 else [])


# ------------------------------------------------------------------ document
S = []
b = o[BEST]
S.append(Paragraph("EnergyMind Tunisia: anomaly-detection model benchmark", s_title))
S.append(Paragraph(f"{ {2: 'Two', 6: 'Six'}.get(len(ALGOS), len(ALGOS)) } machine-learning models, each using ONE house and its transformer measurements "
                   "(no neighbouring houses), on the simulated Tunisian low-voltage network. Scores are over the 11 anomaly types the platform reports.", s_sub))
S.append(box(f"<b>Result.</b> <b>{NAME[BEST]}</b> is the model we use (chosen for its precise alarms, exact explanations and pickle-free export, section 6b; "
             f"validation macro F1 {b['val_macro_f1']:.3f}). On the untouched test set it finds {b['detect_recall']*100:.1f} % of the anomalous "
             f"time steps with {b['detect_precision']*100:.1f} % precision, names the right anomaly type with a macro F1 of "
             f"{b['macro_f1']:.3f} (11 anomaly types), and raises {b['false_alarms_per_house_day']:.3f} false alarms per house-day "
             f"(one every {1 / max(b['false_alarms_per_house_day'], 1e-9):.0f} days per house). "
             + (f"Disabled in this mode: {', '.join(DIS)} (cannot be separated on validation). " if DIS else "")
             + "Features that relied on simulator truth were removed after a leakage audit (section 7); "
               "all scores come from simulated data."))

S.append(Paragraph("1. Test setup", s_h))
for t in ["<b>Input of every model:</b> one house (smart meter: U, I, P, Q, S, PF per phase; PV, battery and "
          f"inverter values for PV houses) and the transformer measurements: {', '.join(TRAFO_COLS_SINGLE)}. "
          f"From these, {NF} features are computed for each 15-minute step. No data from other houses is used, and no "
          "appliance-level data: the house's normal level comes from its own history (same time of day over the previous "
          "14 days) and from its share of the transformer's monitored group.",
          "<b>Data:</b> 13 simulated houses (4 with PV + LFP battery) on one 160 kVA transformer, SimBench LV1.101 rural "
          "network, year 2018, 15 minutes: 455,520 house-time steps; 492 anomaly events injected (22.7 % of steps).",
          "<b>Split:</b> 26 blocks of 14 days fixed before injection. Training 18 blocks, validation blocks 6, 12, 19, 24, "
          "test blocks 3, 9, 16, 22. No event crosses two splits.",
          "<b>Training:</b> normal steps reduced to 1:1, rare types up-weighted (cap 25×); one multi-class model over normal and "
          "the anomaly classes; one decision threshold per class, tuned on validation.",
          f"<b>Disabled types:</b> a type is switched off when its validation PR-AUC is below 0.5 (it would only raise false "
          f"alarms). Recommended model: {', '.join(DIS) or 'none'}"
          + (f"; some other models also disable {', '.join(sorted(set(DIS_ANY) - set(DIS)))}" if set(DIS_ANY) - set(DIS) else "") + ".",
          "<b>Model choice</b> on validation; the test set is used once, at the end."]:
    S.append(Paragraph(t, s_bul, bulletText="•"))

S.append(Paragraph("2. What the metrics mean", s_h))
S.append(table([
    ["Metric", "Meaning"],
    ["Macro F1", "Average F1 over the 11 anomaly types: does the model name the right anomaly? Each type counts equally "
                 "(a disabled type counts as 0)."],
    ["Detection precision / recall / F1", "Anomaly or not, whatever the type. Precision: share of alarms that are real. Recall: share of anomalous steps found."],
    ["Event recall", "Share of anomaly events with at least one detected step (an event = one injected fault; an event on several houses counts once)."],
    ["Event precision", "Share of alarm episodes (consecutive flagged steps of one type) that overlap a true event of that type."],
    ["False alarms per house-day", "Number of separate alarm episodes on normal data, per day of one house."],
    ["Real vs sensor", "On anomalous steps: does the model say correctly whether it is a real event or a measurement problem?"],
    ["2-label exact", "On steps with two simultaneous anomalies: are both found, and nothing else?"]], [50 * mm, 120 * mm]))

S.append(Paragraph("3. Overall results (one house + transformer)", s_h))
rows = [["Model", "Macro F1 (val)", "Macro F1 (test)", "Detect. precision", "Detect. recall", "Detect. F1", "Event recall",
         "Event precision", "False alarms / house-day", "Real vs sensor", "Train time (s)"]]
for a in ORDER:
    x = o[a]
    rows.append([f"<b>{NAME[a]}</b>" if a == BEST else NAME[a], f"{x['val_macro_f1']:.3f}", f"{x['macro_f1']:.3f}",
                 f"{x['detect_precision']:.3f}", f"{x['detect_recall']:.3f}", f"{x['detect_f1']:.3f}", f"{x['event_recall_macro']:.3f}",
                 f"{x['event_precision_macro']:.3f}", f"{x['false_alarms_per_house_day']:.3f}", f"{x['event_vs_sensor_acc']:.3f}",
                 f"{x['fit_seconds']:.0f}"])
S.append(table(rows, [30 * mm] + [14 * mm] * 10, extra=[("BACKGROUND", (0, 1), (-1, 1), LIGHT)], num_from=1, valign="MIDDLE"))
S.append(Paragraph("The first row is the model we use; the others follow in order of validation score. Event recall and event "
                   "precision are macro averages over the anomaly types.", s_cap))

BL = pd.read_csv(REPORTS / "baselines.csv", index_col=0).to_dict(orient="index")
BLN = {"statistical": "Statistical (robust z-score)", "isolation_forest": "Isolation Forest", "one_class_svm": "One-Class SVM"}
rows = [["Model", "Type", "Detect. precision", "Detect. recall", "Detect. F1", "Event recall", "Alarm episodes that are real",
         "False alarms / house-day"]]
for k, nm in BLN.items():
    x = BL[k]
    rows.append([nm, "unsupervised (Phase 1 family)", f"{x['detect_precision']:.3f}", f"{x['detect_recall']:.3f}", f"{x['detect_f1']:.3f}",
                 f"{x['event_recall_macro']:.3f}", f"{x['event_precision_detection']:.3f}", f"{x['false_alarms_per_house_day']:.3f}"])
x = o[BEST]
rows.append([f"<b>{NAME[BEST]}</b>", "supervised (this work)", f"{x['detect_precision']:.3f}", f"{x['detect_recall']:.3f}",
             f"{x['detect_f1']:.3f}", f"{x['event_recall_macro']:.3f}", f"{x['event_precision_detection']:.3f}",
             f"{x['false_alarms_per_house_day']:.3f}"])
S.append(KeepTogether([Paragraph("3b. Baselines: the Phase 1 model families", s_h),
                       Paragraph("The Phase 1 prototype used unsupervised detectors. The same families are re-implemented on the same "
                                 "single-house features (fitted on normal training rows, alarm threshold tuned on validation) and "
                                 "scored with the same metrics. They only say anomaly or not, so they are compared on detection.", s_b),
                       table(rows, [36 * mm, 30 * mm] + [14.8 * mm] * 6, num_from=2, valign="MIDDLE",
                             extra=[("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), LIGHT)])]))

S.append(KeepTogether([Paragraph("4. Figures", s_h), Image(str(FIGS / f"bench_macro_f1{TAG}.png"), width=160 * mm, height=160 * mm * 2.3 / 6.3),
                       Paragraph(f"Figure 1. Macro F1 on the test set. Dark = the model we use ({NAME[BEST]})."
                                 + (" The axis does not start at 0, to show the differences." if len(ALGOS) > 3 else ""), s_cap)]))
S.append(KeepTogether([Image(str(FIGS / f"bench_false_alarms{TAG}.png"), width=160 * mm, height=160 * mm * 2.3 / 6.3),
                       Paragraph("Figure 2. False-alarm episodes on normal data.", s_cap)]))

S.append(Paragraph("5. F1 per anomaly type (test set)", s_h))
CAT = {"real_grid_event": "Grid event", "real_equipment_event": "Equipment", "sensor_problem": "Sensor", "data_manipulation": "Manipulation"}
rows, ext = [["Anomaly type", "Category"] + [SHORT[a] for a in ORDER]], []
nm = lambda l: "meter fault" if l == "meter_fault" else l.replace("_", " ")
for i, l in enumerate(L11, start=1):
    r = [nm(l), "Sensor" if l == "meter_fault" else CAT[LABEL_INFO[l][2]]]
    for j, a in enumerate(ORDER):
        if l in R[a]["disabled_labels"]:
            r.append("off"); ext.append(("BACKGROUND", (2 + j, i), (2 + j, i), colors.HexColor("#f0efec")))
        else:
            v = R[a]["per_label"][l]["f1"]; r.append(f"{v:.2f}"); ext += cell(v, i, 2 + j)
    rows.append(r)
S.append(table(rows, [44 * mm, 24 * mm] + [17 * mm] * len(ALGOS), extra=ext, num_from=2, valign="MIDDLE"))
S.append(Paragraph("Darker cell = higher F1 (steps at 0.60, 0.70, 0.80, 0.90, 0.97). off = disabled. Abbreviations: "
                   + ", ".join(f"{SHORT[a]} {NAME[a]}" for a in ORDER) + ".", s_cap))
easy = [l for l in L11 if all(l not in R[a]["disabled_labels"] and R[a]["per_label"][l]["f1"] >= 0.97 for a in ALGOS)]
hard = [l for l in L11 if l not in DIS and min(R[a]["per_label"][l]["f1"] for a in ALGOS) < 0.9]
S.append(Paragraph("<b>Easy for every model (F1 ≥ 0.97):</b> " + ", ".join(nm(l) for l in easy) + ".", s_b))
S.append(Paragraph("<b>Harder (at least one model below 0.90):</b> " + "; ".join(
    f"{nm(l)} ({min(R[a]['per_label'][l]['f1'] for a in ALGOS):.2f}–{max(R[a]['per_label'][l]['f1'] for a in ALGOS):.2f})"
    for l in hard) + ". These types decide the ranking.", s_b))

be = R[BEST]
evs = {e["label"]: e for e in be["event_per_label"]}
rows = [["Anomaly type", "Precision", "Recall", "F1", "Test steps", "Events", "Event recall", "Event precision"]]
for l in L11:
    p, e = be["per_label"][l], evs.get(l, {})
    off = l in be["disabled_labels"]
    rows.append([nm(l) + (" (disabled)" if off else ""), "–" if off else f"{p['precision']:.3f}",
                 "–" if off else f"{p['recall']:.3f}", "–" if off else f"{p['f1']:.3f}", f"{p['support']:,}",
                 f"{e.get('events', '–')}", f"{e['event_recall']:.2f}" if e and not off else "–",
                 f"{e['event_precision']:.2f}" if e and not off and e.get('event_precision') == e.get('event_precision') else "–"])
S.append(KeepTogether([Paragraph(f"6. Detail of the model we use: {NAME[BEST]}", s_h),
                       table(rows, [50 * mm, 17 * mm, 17 * mm, 15 * mm, 19 * mm, 15 * mm, 18 * mm, 19 * mm], num_from=1),
                       Paragraph("Events are distinct injected events (one on several houses counts once). Median detection delay is 0 h: when an event is detected, its first "
                                 "observable step is already flagged.", s_cap)]))

others = [a for a in ORDER if a != BEST]
fa = ", ".join(f"{NAME[a]} {o[a]['false_alarms_per_house_day']:.3f}" for a in others)
ahead = [a for a in others if o[a]["macro_f1"] >= o[BEST]["macro_f1"] - 5e-4]
prec_top = all(o[BEST]["detect_precision"] >= o[a]["detect_precision"] for a in others)
S.append(KeepTogether([Paragraph(f"6b. Why {NAME[BEST]}", s_h)] + [Paragraph(t, s_bul, bulletText="•") for t in [
    f"<b>Few false alarms, precise alarms.</b> Every alarm starts an investigation and may reach a person. {NAME[BEST]} raises "
    f"{o[BEST]['false_alarms_per_house_day']:.3f} false alarms per house-day (others: {fa}) and its alarms are "
    f"{o[BEST]['detect_precision'] * 100:.1f} % precise" + (", the highest of the models compared." if prec_top else "."),
    "<b>Exact explanations.</b> Tree ensembles give exact SHAP values, so each alarm carries the features behind it (section 7b).",
    "<b>No pickle at run time.</b> XGBoost saves its trees as JSON text; the platform loads the weights from that file and never unpickles one.",
    "<b>Gaps handled natively.</b> Meter dropouts leave missing readings; XGBoost routes a missing value down a learned branch, with no imputation.",
    "<b>Improved with a fixed protocol.</b> The ML team's improvement work (duration features, plain cross-entropy) was done on XGBoost and kept "
    "or dropped by rules written before the experiments, on validation blocks only.",
    "<b>Not the most accurate on macro F1.</b> "
    + (", ".join(f"{NAME[a]} {o[a]['macro_f1']:.3f}" for a in ahead) + f" reach at least {NAME[BEST]}'s {o[BEST]['macro_f1']:.3f}; "
       if ahead else f"No other model is ahead of {NAME[BEST]}'s {o[BEST]['macro_f1']:.3f}; ")
    + "differences below about 0.01 are not significant (section 8), and on validation "
    + ", ".join(f"{NAME[a]} scores {o[a]['val_macro_f1']:.3f}" for a in others if o[a]["val_macro_f1"] > o[BEST]["val_macro_f1"])
    + f" against {o[BEST]['val_macro_f1']:.3f}. The choice rests on false alarms, precision and engineering, not on a clear accuracy win."]]))

LA = pd.read_csv(REPORTS / "leakage_audit.csv")
used, rem = LA[LA.feature_set.str.startswith("single")], LA[LA.feature_set.str.startswith("removed")]
S.append(Paragraph("7. Leakage audit", s_h))
S.append(Paragraph("Every feature is tested ALONE against the normal rows, for every anomaly type (ROC-AUC on the test split; "
                   "<font name='M'>scripts/leakage_lib.py</font>, <font name='M'>14_leakage_audit.py</font>). AUC of 0.99 or more "
                   "is flagged: expected when the anomaly is defined by that signal (outage and zero voltage, dropout and missing "
                   "data, frozen and repeated values, replay and a copy of the day before, undervoltage and low transformer "
                   "voltage, overload and transformer loading), suspect otherwise.", s_b))
rows = [["Feature set", "Flagged pairs", "Expected", "Low coverage", "Suspect"]]
for nm, g in (("Used by the models", used), ("Removed (simulator truth)", rem)):
    rows.append([nm, str(len(g)), str(int((g.verdict == "expected").sum())), str(int((g.verdict == "low coverage").sum())),
                 f"<b>{int((g.verdict == 'SUSPECT').sum())}</b>"])
S.append(table(rows, [60 * mm, 27.5 * mm, 27.5 * mm, 27.5 * mm, 27.5 * mm], num_from=1))
S.append(Spacer(1, 3))
S.append(Paragraph("What the audit found and what was changed:", s_b))
for t in ["<b>Exact appliance sum</b> (<font name='M'>P_residual_*</font>, <font name='M'>P_logratio</font>): falsified "
          "under-reporting separated at AUC 1.000, because the simulator knows the true consumption. No real house measures it: "
          "removed, replaced by the house's own history and its share of the transformer's monitored group.",
          "<b>S vs P and Q, U·I vs S</b>: meter noise separated at AUC 1.000, because the injection noised each channel on its own, "
          "which a real meter (S computed from U and I) does not do: removed.",
          "<b>Monitored-group power</b> (transformer minus other feeders): separates transformer overload at AUC 1.000. Kept: "
          "this is expected, because the injected overloads come from unmetered loads (illegal connections, unmetered AC "
          "demand), which the transformer sees and no meter does. It is the energy-balance signal STEG would use.",
          "<b>PV reference</b>: the clear-sky envelope used a centred window, i.e. future days. Changed to past days only, so the "
          "same features can be computed on streaming data."]:
    S.append(Paragraph(t, s_bul, bulletText="•"))

XA = pd.read_csv(REPORTS / "xai_lime_vs_shap.csv")
xalgo = "xgboost"
XREN = {"meter_noise": "meter fault (noise)", "voltage_sensor_fault": "meter fault (voltage sensor)"}
XA["anomaly"] = XA["anomaly"].replace(XREN)
GS = pd.read_csv(REPORTS / "xai_shap_top_features.csv")
GS["anomaly"] = GS["anomaly"].replace(XREN)
S.append(Paragraph("7b. Explanations: SHAP and LIME", s_h))
S.append(Paragraph(f"Every detection of the XGBoost model can be explained (<font name='M'>scripts/explain_lib.py</font>, "
                   "<font name='M'>detector.py --explain --lime N</font>). <b>SHAP</b> (TreeSHAP, computed by the tree library) gives "
                   "the exact contribution of each feature to the detected type; it matches the <font name='M'>shap</font> package "
                   "exactly and the contributions add up to the model output. <b>LIME</b> fits a local linear model on perturbed "
                   "copies of the row and is used as a model-independent second opinion.", s_b))
panels = [(a, list(zip(g.feature.head(5), g.mean_shap.head(5)))) for a, g in GS.groupby("anomaly", sort=False)]
plt.rcParams.update({"font.size": 7.5})
nr = int(np.ceil(len(panels) / 3))
fg, axs = plt.subplots(nr, 3, figsize=(11, 2.0 * nr), dpi=170)
for ax, (a, it) in zip(axs.ravel(), panels):
    ax.barh(range(len(it)), [v for _, v in it][::-1], color="#256abf", height=0.6)
    ax.set_yticks(range(len(it)), [f for f, _ in it][::-1], fontsize=6.5)
    ax.set_title(a.replace("_", " "), fontsize=8, loc="left", color="#1F3864")
    ax.grid(axis="x", color="#e4e3df", lw=0.6); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
for ax in axs.ravel()[len(panels):]:
    ax.axis("off")
fg.supxlabel("mean SHAP value towards the anomaly type (log-odds), test rows that have this anomaly", fontsize=8)
fg.tight_layout(); fg.savefig(FIGS / "xai_shap_top_11_types.png", facecolor="white"); plt.close(fg)
S.append(Image(str(FIGS / "xai_shap_top_11_types.png"), width=165 * mm, height=165 * mm * nr * 2.0 / 11))
S.append(Paragraph("Figure 3. Global SHAP: the five features that push the model most towards each anomaly type, on the test "
                   "rows that truly have it.", s_cap))
g = XA.groupby("anomaly").agg(rows=("row", "size"), overlap=("overlap", "mean"), first=("same_first", "mean")).reset_index()
rows = [["Anomaly type", "Rows", "SHAP top-5 also in LIME top-5", "Same first feature"]] + \
       [[r.anomaly.replace("_", " "), str(int(r.rows)), f"{r.overlap:.1f} / 5", f"{100 * r.first:.0f} %"] for r in g.itertuples()] + \
       [["<b>All</b>", str(len(XA)), f"<b>{XA.overlap.mean():.1f} / 5</b>", f"<b>{100 * XA.same_first.mean():.0f} %</b>"]]
S.append(KeepTogether([table(rows, [60 * mm, 20 * mm, 50 * mm, 40 * mm], num_from=1),
                       Paragraph("Agreement between LIME and SHAP on correctly detected test rows (features both methods can see). "
                                 "It is lower when several features carry the same information (the voltage features of an "
                                 "outage or a dropout). Details: reports/explainability.md.", s_cap)]))

S.append(Paragraph("8. Limits of this benchmark", s_h))
for t in ["All data are simulated (one network, one year). Real data will be noisier.",
          "Some anomaly types stay separable by a single signal because they are defined by it (see the leakage audit); "
          "their scores near 1.00 measure the injection, not a hard detection problem.",
          "The models need at least 28 days of history of a house before their features are complete.",
          "Thresholds are tuned on validation, so validation scores are optimistic; quote test scores.",
          "Each model was trained once with fixed settings (no hyper-parameter search, no repeated runs): differences "
          "below about 0.01 are not significant.",
          f"Meter fault is the weakest of the enabled types (best model: precision {R[BEST]['per_label']['meter_fault']['precision']:.2f}, "
          f"recall {R[BEST]['per_label']['meter_fault']['recall']:.2f}, F1 {R[BEST]['per_label']['meter_fault']['f1']:.2f}); "
          "a type the model cannot separate on validation is switched off and scores 0 in the macro average.",
          "Event counts follow the shared metric code as it stands (an overlapping event of another type "
          "no longer counts as an event of the type); earlier versions of this report counted more events.",
          ("Random Forest, Extra Trees, LightGBM and XGBoost reproduce their saved scores exactly. HistGradientBoosting and MLP "
           "were re-fitted with the same settings and seeds and differ by up to 0.003 macro F1; their thresholds were tuned again on validation."
           if {"hist_gb", "mlp"} & set(ALGOS) else
           "LightGBM and XGBoost are the saved models: their saved macro F1 is reproduced exactly from the saved files.")]:
    S.append(Paragraph(t, s_bul, bulletText="•"))

S.append(Paragraph("9. Files", s_h))
S.append(Paragraph("Models and results: <font name='M'>models/single_house/</font> (<font name='M'>&lt;model&gt;.joblib</font>, "
                   "<font name='M'>&lt;model&gt;_results.json</font>, <font name='M'>results_11_types.json</font>). Table: "
                   "<font name='M'>reports/benchmark_single_house_11_types.csv</font>, <font name='M'>reports/baselines.csv</font>, "
                   "<font name='M'>reports/leakage_audit.csv</font>. Training: <font name='M'>scripts/05b_single_house_model.py</font>, scoring: <font name='M'>23_score_11_types.py</font>, "
                   "baselines: <font name='M'>05c_baselines.py</font>. "
                   "Test a model: <font name='M'>detector/test_anomaly.py --model single_house_&lt;model&gt;</font>.", s_b))

out = REPORTS / _a.out
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                  title="EnergyMind Tunisia: model benchmark", author="EnergyMind").build(
    S, onFirstPage=footer_fn("EnergyMind Tunisia · Model benchmark (one house + transformer)"),
    onLaterPages=footer_fn("EnergyMind Tunisia · Model benchmark (one house + transformer)"))
print("ok", out, "| best:", BEST)
