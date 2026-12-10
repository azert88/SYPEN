"""Figures for the paper, drawn from the result files. Run from the repository root:
    python paper/make_figures.py
Print-safe: two series only, colour plus hatch, no dual axis, single-column width (3.5 in).
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
J = lambda f: json.loads((ROOT / f).read_text(encoding="utf-8"))

BLUE, ORANGE, GREY, INK = "#0072B2", "#D55E00", "#8c8c8c", "#222222"
plt.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "figure.dpi": 150,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_benchmark():
    """The nine models of the v3 benchmark: alarm F1 and false alarms per house-day."""
    with open(ROOT / "docs/ml/baselines.csv", newline="", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    names = {"statistical": "Statistical", "isolation_forest": "Isolation Forest", "one_class_svm": "One-class SVM",
             "supervised_xgboost": "XGBoost", "supervised_lightgbm": "LightGBM", "supervised_random_forest": "Random forest",
             "supervised_hist_gb": "Hist. grad. boost.", "supervised_mlp": "MLP", "supervised_extra_trees": "Extra trees"}
    rows = sorted(rows, key=lambda r: float(r["false_alarms_per_house_day"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 2.3), sharey=True, gridspec_kw={"wspace": 0.08})
    y = range(len(rows))
    unsup = {"statistical", "isolation_forest", "one_class_svm"}
    col = [ORANGE if r[""] in unsup else BLUE for r in rows]
    hat = ["//" if r[""] in unsup else "" for r in rows]
    for ax, key, title in ((a, "false_alarms_per_house_day", "False alarms/house-day"), (b, "detect_f1", "Alarm F1")):
        ax.barh(list(y), [float(r[key]) for r in rows], color=col, hatch=None, height=0.62, edgecolor="white", linewidth=0.4)
        for i, (r, hh) in enumerate(zip(rows, hat)):
            if hh:
                ax.barh(i, float(r[key]), height=0.62, fill=False, hatch=hh, edgecolor="white", linewidth=0)
            ax.text(float(r[key]) + (0.06 if key.startswith("false") else 0.015), i, f"{float(r[key]):.2f}", va="center", fontsize=6.5, color=INK)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_xlim(0, 4.6 if key.startswith("false") else 0.95)
    a.set_yticks(list(y))
    a.set_yticklabels([names[r[""]] for r in rows])
    a.invert_yaxis()
    save(fig, "fig_benchmark")


def fig_v3_v4():
    """Same four test blocks: what changed from the v3 to the v4 dataset."""
    v3, v4 = J("results/detector/v3_test.json"), J("results/detector/v4_test.json")
    labels = ["Alarm\nprecision", "Alarm\nrecall", "Event\nprecision", "Event\nrecall", "Macro F1\n(14 types)"]
    a3 = [v3["detect"]["precision"], v3["detect"]["recall"], v3["event_precision_macro"], v3["event_recall_macro"], v3["macro_f1_all_types"]]
    a4 = [v4["detect"]["precision"], v4["detect"]["recall"], v4["event_precision_macro"], v4["event_recall_macro"], v4["macro_f1"]]
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    w = 0.38
    x = range(len(labels))
    ax.bar([i - w / 2 for i in x], a3, w, color=BLUE, label="v3 (no hard negatives)", edgecolor="white", linewidth=0.4)
    ax.bar([i + w / 2 for i in x], a4, w, color=ORANGE, label="v4 (hard negatives, second meter)", edgecolor="white", linewidth=0.4, hatch="//")
    for i, (p, q) in enumerate(zip(a3, a4)):
        ax.text(i - w / 2, p + 0.015, f"{p:.2f}", ha="center", fontsize=6)
        ax.text(i + w / 2, q + 0.015, f"{q:.2f}", ha="center", fontsize=6)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Score")
    ax.legend(loc="upper center", ncol=1, frameon=False, bbox_to_anchor=(0.5, 1.22), fontsize=6.5)
    save(fig, "fig_v3_v4")


def fig_pertype():
    """v4 test: F1 per anomaly type, with precision and recall as markers."""
    v4 = J("results/detector/v4_test_merged.json")["per_type"]
    items = sorted(v4.items(), key=lambda kv: kv[1]["f1"])
    short = {"localized_grid_outage": "grid outage", "sustained_undervoltage": "undervoltage", "transformer_overload": "overload",
             "battery_charge_failure": "batt. charge", "battery_discharge_failure": "batt. discharge", "pv_partial_shading": "PV shading",
             "meter_frozen": "meter frozen", "meter_dropout": "meter dropout", "meter_drift": "meter drift", "meter_noise": "meter noise",
             "meter_bias_current": "current bias", "voltage_sensor_fault": "voltage sensor", "sensor_fault": "meter fault", "falsified_under_report": "under-report",
             "falsified_replay": "replay"}
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    y = list(range(len(items)))
    ax.barh(y, [v["f1"] for _, v in items], color=BLUE, height=0.55, edgecolor="white", linewidth=0.4)
    ax.plot([v["precision"] for _, v in items], y, "o", ms=3, color=ORANGE, label="precision")
    ax.plot([v["recall"] for _, v in items], y, "D", ms=3, color=INK, label="recall")
    for i, (_, v) in enumerate(items):
        ax.text(1.08, i, f"{v['f1']:.2f}", va="center", fontsize=6.5)
    ax.set_yticks(y)
    ax.set_yticklabels([short[k] for k, _ in items])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 (bars), precision and recall (markers)")
    ax.text(1.08, len(items) - 0.2, "F1", fontsize=6.5, va="bottom")
    ax.legend(loc="lower right", frameon=False, fontsize=6.5)
    save(fig, "fig_pertype")


def fig_calibration():
    """RQ3: automatic closures that the weighing would make on held-out v4 events, and how many are wrong."""
    bc = J("results/agent/belief_calibration.json")["by_threshold"]
    ts = sorted(bc, key=float)
    ok = [bc[t]["closed"] - bc[t]["wrong"] for t in ts]
    bad = [bc[t]["wrong"] for t in ts]
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    x = list(range(len(ts)))
    ax.bar(x, ok, 0.6, color=BLUE, label="closed correctly", edgecolor="white", linewidth=0.4)
    ax.bar(x, bad, 0.6, bottom=ok, color=ORANGE, label="closed wrongly", edgecolor="white", linewidth=0.4, hatch="//")
    for i, t in enumerate(ts):
        ax.text(i, ok[i] + bad[i] + 0.4, f"{bc[t]['wrong']}/{bc[t]['closed']}", ha="center", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels(ts)
    ax.set_xlabel("Confidence needed to close a case without a person")
    ax.set_ylabel("Held-out events")
    ax.set_ylim(0, max(o + b for o, b in zip(ok, bad)) + 5)
    ax.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.2), fontsize=6.5)
    save(fig, "fig_calibration")


def fig_architecture():
    """The five stages, the audit log, and where a person decides (full column width, 7.2 in)."""
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 26)
    ax.axis("off")
    stages = [("1 Stream", "feeder clock,\n15-min steps,\none case per event"),
              ("2 Detect", "XGBoost on 148\ncausal features,\nSHAP per alarm"),
              ("3 Investigate", "LLM agent, typed\ntools, 10 checks,\n18 laws, weighing"),
              ("4 Decide", "deny-by-default\npolicy; a person\ndecides the rest"),
              ("5 Share", "approved cases as\nsealed cards: hints,\nnever proof")]
    w, gap, x0 = 17.0, 3.2, 0.5
    for i, (t, d) in enumerate(stages):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 8), w, 15, boxstyle="round,pad=0.02,rounding_size=1.2", fc="#eef3f8" if i != 3 else "#fbeee6",
                                    ec=BLUE if i != 3 else ORANGE, lw=0.9))
        ax.text(x + w / 2, 20.2, t, ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
        ax.text(x + w / 2, 13.2, d, ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.25)
        if i < 4:
            ax.add_patch(FancyArrowPatch((x + w + 0.2, 15.5), (x + w + gap - 0.2, 15.5), arrowstyle="-|>", mutation_scale=7, color=INK, lw=0.8))
    ax.add_patch(FancyBboxPatch((0.5, 0.8), 99, 4.6, boxstyle="round,pad=0.02,rounding_size=1", fc="#f3f3f3", ec=GREY, lw=0.7))
    ax.text(50, 3.1, "hash-chained audit log: every turn, tool call, rule applied and decision", ha="center", va="center", fontsize=6.8, color=INK)
    save(fig, "fig_architecture")


if __name__ == "__main__":
    for f in (fig_benchmark, fig_v3_v4, fig_pertype, fig_calibration, fig_architecture):
        f()
        print("wrote", f.__name__)
