"""The detector measured by OUR code on the dataset's test blocks (v3 spec 5.5, G4; v4 plan Task 4).

    set EMS_DATASET_CONFIG=configs\\dataset_v4.yaml
    python -m energymind_services.benchmark.detector_eval        # -> results/detector/v4_test.json
    (v3: dataset_v3.yaml with EMS_DETECTOR_RUNTIME=detector_runtime_v3.yaml -> v3_test.json)

1. Predict: the runtime's own raw_stream source scores every step of the test blocks for every house (28 days of
   history before each block), exactly what the live platform runs. No label is open yet.
2. Score: only then the test labels decide. Per type: step precision / recall / F1 and events found (an event is
   found when one of its steps on its house has its type active). Detection: any anomaly per step. A false alarm is a
   run of consecutive alarm steps on a house with no labelled step in it, per house-day. Types the model disables are
   named, never scored as 0. The scores reported at training are shown beside ours (v4 reports validation scores).
3. Hard negatives (v4): normal events made to look like faults (2_labels/hard_negatives.csv). One raised an alarm
   when any step of its window on its house was flagged.

    python -m energymind_services.benchmark.detector_eval --merge   # -> results/detector/v4_test_merged.json
   The platform reports four types as one (`merge:` in detector_runtime.yaml; detector/merge.py). The same predictions
   are re-scored with no retuning and no new threshold: a merged type is active at a step iff ANY of its members' own
   flags (each member's validation-tuned threshold) is active, and the truth is relabelled the same way. The file
   carries `merged` and a `before` block with the members' rows, so a report can show before and after.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ..detector.runtime.open import bundle_folder, runtime_config
from ..settings import ROOT, load_dataset_config

RESULTS = ROOT.parent / "results" / "detector"
MERGED_SUFFIX = "_merged"


def out_path(cfg: dict) -> Path:
    """results/detector/<v3|v4>_test.json, from the dataset's name (dataset-v4 -> v4_test.json)."""
    return RESULTS / f"{cfg['name'].removeprefix('dataset-')}_test.json"


def out_path_merged(cfg: dict) -> Path:
    """results/detector/<v3|v4>_test_merged.json next to the per-type file (which a merged run never touches)."""
    p = out_path(cfg)
    return p.with_name(p.stem + MERGED_SUFFIX + p.suffix)


def merge_predictions(pred: pd.DataFrame, merge: dict) -> pd.DataFrame:
    """The predictions with each step's active types merged: a merged type is active iff any member is."""
    from ..detector.merge import merge_active
    cache = {a: "|".join(merge_active([t for t in a.split("|") if t != "normal"], merge)) or "normal"
             for a in pred["anomalies"].unique()}
    return pred.assign(anomalies=pred["anomalies"].map(cache))


def merge_truth(truth: pd.DataFrame, merge: dict) -> pd.DataFrame:
    """The truth with each member's label renamed to the merged type (a step that carries two members is one step of
    the merged type: scoring compares sets of (step, house, type))."""
    from ..detector.merge import merge_label
    return truth.assign(anomaly_type=truth["anomaly_type"].map(lambda t: merge_label(t, merge)))


def merged_types(types: list[str], disabled: list[str], merge: dict) -> tuple[list[str], list[str]]:
    """The model's types as reported after the merge, and the disabled ones among them: a merged type is disabled only
    when every one of its members is (a disabled member simply never fires)."""
    from ..detector.merge import merge_label
    names = list(dict.fromkeys(merge_label(t, merge) for t in types))
    off = [n for n in names if all(t in disabled for t in types if merge_label(t, merge) == n)]
    return names, off


def score_merged(pred: pd.DataFrame, truth: pd.DataFrame, *, types: list[str], disabled: list[str], merge: dict) -> dict:
    """score_steps over the merged predictions and the relabelled truth."""
    names, off = merged_types(types, disabled, merge)
    return score_steps(merge_predictions(pred, merge), merge_truth(truth, merge), types=names, disabled=off)


def or_of_thresholds_differs(pred: pd.DataFrame, labels: list[str], th: list[float], members: list[str]) -> int:
    """Steps where 'any member's p >= its threshold' disagrees with the merged flag taken from the `anomalies` column.
    They can differ only because the detector lists at most its two strongest flags per step (v4_predict.combine).
    Needs the p_<type> columns of the predictions."""
    flag = None
    for t in members:
        on = pred[f"p_{t}"].to_numpy() >= float(th[labels.index(t)])
        flag = on if flag is None else (flag | on)
    listed = pred["anomalies"].map(lambda a: any(x in members for x in a.split("|"))).to_numpy()
    return int((flag != listed).sum())


def score_hard_negatives(pred: pd.DataFrame, hn: pd.DataFrame) -> dict:
    """pred: timestamp, house_id, anomalies; hn: label, houses, start, end (exclusive), naive times. Per kind: the
    windows, how many raised an alarm on their house, and the types raised."""
    alarm = pred[pred["anomalies"] != "normal"]
    per: dict = {}
    for r in hn.itertuples():
        a, b = pd.Timestamp(r.start), pd.Timestamp(r.end)
        for h in str(r.houses).split(";"):
            on = alarm[(alarm["house_id"] == h) & (alarm["timestamp"] >= a) & (alarm["timestamp"] < b)]
            k = per.setdefault(r.label, {"windows": 0, "alarmed": 0, "types": {}})
            k["windows"] += 1
            if len(on):
                k["alarmed"] += 1
                for t in set("|".join(on["anomalies"]).split("|")):
                    k["types"][t] = k["types"].get(t, 0) + 1
    n, al = sum(v["windows"] for v in per.values()), sum(v["alarmed"] for v in per.values())
    return {"windows": n, "alarmed": al, "alarmed_share": al / n if n else None, "per_kind": per}
STEP = pd.Timedelta(minutes=15)


def _f1(p, r):
    return None if p is None or r is None or p + r == 0 else 2 * p * r / (p + r)


def _runs(keys: pd.DataFrame) -> list[pd.DataFrame]:
    """Maximal runs of consecutive steps per house (keys: timestamp, house_id)."""
    out = []
    for _, g in keys.sort_values(["house_id", "timestamp"]).groupby("house_id"):
        gap = g["timestamp"].diff() != STEP
        out += [part for _, part in g.groupby(gap.cumsum())]
    return out


def score_steps(pred: pd.DataFrame, truth: pd.DataFrame, *, types: list[str], disabled: list[str]) -> dict:
    """pred: timestamp, house_id, anomalies ('normal' or 'a|b'); truth: timestamp, house_id, anomaly_type, event_id."""
    p = pred.assign(t=pred["anomalies"].str.split("|")).explode("t")
    p = p[p["t"] != "normal"]
    P = set(zip(p["timestamp"], p["house_id"], p["t"]))
    T = set(zip(truth["timestamp"], truth["house_id"], truth["anomaly_type"]))
    per, f1s, ev_rec, ev_prec = {}, [], [], []
    for t in types:
        if t in disabled:
            per[t] = "disabled by the model"
            continue
        pt, tt = {x for x in P if x[2] == t}, {x for x in T if x[2] == t}
        tp = len(pt & tt)
        prec = tp / len(pt) if pt else None
        rec = tp / len(tt) if tt else None
        g = truth[truth["anomaly_type"] == t].groupby(["event_id", "house_id"])
        events = g.ngroups
        found = sum(1 for (_, h), part in g if any((ts, h, t) in pt for ts in part["timestamp"]))
        runs = _runs(p[p["t"] == t][["timestamp", "house_id"]])
        hit = sum(1 for r in runs if any((ts, h, t) in tt for ts, h in zip(r["timestamp"], r["house_id"])))
        f1 = _f1(prec, rec)
        per[t] = {"precision": prec, "recall": rec, "f1": f1, "steps_labelled": len(tt), "steps_flagged": len(pt),
                  "events": events, "events_found": found, "alarm_runs": len(runs), "alarm_runs_on_an_event": hit}
        if tt:
            f1s.append(f1 or 0.0)
            ev_rec.append(found / events if events else 0.0)
        if runs:
            ev_prec.append(hit / len(runs))
    alarm = pred[pred["anomalies"] != "normal"][["timestamp", "house_id"]]
    A, L = set(zip(alarm["timestamp"], alarm["house_id"])), set(zip(truth["timestamp"], truth["house_id"]))
    dp = len(A & L) / len(A) if A else None
    dr = len(A & L) / len(L) if L else None
    false_runs = sum(1 for r in _runs(alarm) if not any(k in L for k in zip(r["timestamp"], r["house_id"])))
    house_days = pred.assign(d=pred["timestamp"].dt.normalize())[["house_id", "d"]].drop_duplicates().shape[0]
    mean = lambda xs: sum(xs) / len(xs) if xs else None      # noqa: E731
    # the teammate's convention, for a like-for-like comparison: every type of the model, a disabled one counting 0
    all_types = [0.0 if isinstance(v, str) else (v["f1"] or 0.0) for v in per.values()]
    return {"per_type": per, "macro_f1": mean(f1s), "macro_f1_all_types": mean(all_types), "detect": {"precision": dp, "recall": dr, "f1": _f1(dp, dr)},
            "event_recall_macro": mean(ev_rec), "event_precision_macro": mean(ev_prec),
            "false_alarms_per_house_day": false_runs / house_days if house_days else None,
            "steps": len(pred), "house_days": house_days}


def test_blocks(cfg: dict) -> list[tuple[int, pd.Timestamp, pd.Timestamp]]:
    """The test blocks of v3's split calendar (block, start, end exclusive): dates only, no anomaly in it."""
    cal = pd.read_csv(Path(cfg["layout"]["root_abs"]) / "2_labels" / "split_calendar.csv")
    cal = cal[cal["split"] == "test"]
    return [(int(r.block), pd.Timestamp(r.start), pd.Timestamp(r.end) + STEP) for r in cal.itertuples()]


def predict(cfg: dict, rt: dict, blocks) -> pd.DataFrame:
    from ..detector.runtime.open import open_runtime
    _, source = open_runtime(rt, cfg)
    parts = []
    for _, a, b in blocks:
        for day in pd.date_range(a, b, freq="1D", inclusive="left"):        # the runtime's own 1-day chunk
            rows = source.rows(day, min(day + pd.Timedelta(days=1), b))
            parts.append(rows[["timestamp", "house_id", "anomalies", *[c for c in rows.columns if c.startswith("p_")]]])
    return pd.concat(parts, ignore_index=True)


def write_merged(cfg: dict, rt: dict, mcfg: dict, pred: pd.DataFrame, truth: pd.DataFrame, blocks, before: dict) -> None:
    """The merged re-score of the predictions `main` made (`before` is their per-type score), written beside, not over,
    the per-type file."""
    from ..detector.merge import configured_merge
    merge = {k: list(v) for k, v in configured_merge(rt).items()}
    if not merge:
        raise SystemExit("--merge: the runtime config declares no `merge` (detector_runtime.yaml)")
    types, disabled = list(mcfg["labels"]), list(mcfg.get("disabled_labels") or [])
    s = score_merged(pred, truth, types=types, disabled=disabled, merge=merge)
    members = sorted({t for v in merge.values() for t in v}, key=types.index)
    hn_file = Path(cfg["layout"]["root_abs"]) / "2_labels" / "hard_negatives.csv"
    if hn_file.exists():
        hn = pd.read_csv(hn_file)
        s["hard_negatives"] = score_hard_negatives(merge_predictions(pred, merge), hn[hn["split"] == "test"])
    reference = out_path(cfg)
    same = None
    if reference.exists():                 # the unmerged scores of this run are the ones in v4_test.json
        ref = json.loads(reference.read_text(encoding="utf-8"))
        same = all(abs((before["per_type"][t]["f1"] or 0) - (ref["per_type"][t]["f1"] or 0)) < 1e-9 for t in members)
    th = list(mcfg["thresholds"])
    reported = mcfg.get("test_scores") or {"macro_f1": mcfg.get("validation_macro_f1"),
                                           "false_alarms_per_house_day": mcfg.get("validation_false_alarms_per_house_day"),
                                           "on": "validation blocks (the teammate has not read the test blocks)"}
    report = {"dataset": cfg["name"], "model": mcfg["model"], "blocks": [b for b, _, _ in blocks],
              "houses": int(pred["house_id"].nunique()), **s, "training_report": reported,
              "merged": merge,
              "before": {"per_type": {t: before["per_type"][t] for t in members}, "macro_f1": before["macro_f1"],
                         "types": len(types), "matches_per_type_file": same},
              "merge_method": "a merged type is active at a step iff any member's own flag is active (each member's "
                              "validation-tuned threshold, the detector's `anomalies`); the truth is relabelled the same "
                              "way; no threshold or model changed. Macro F1 is over the merged types.",
              "or_of_thresholds_differs_steps": {k: or_of_thresholds_differs(pred, types, th, v)
                                                 for k, v in merge.items()},
              "note": "computed by our scripts from the platform's own streaming runtime on the test blocks; labels "
                      "opened only after every step was scored. Simulated feeder, injected anomalies: not field "
                      "performance."}
    out = out_path_merged(cfg)
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8", newline="\n")
    for k in merge:
        r = s["per_type"][k]
        print(f"{k}: P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f}, events found {r['events_found']}/"
              f"{r['events']}")
    print(f"macro F1 {before['macro_f1']:.3f} ({len(types)} types) -> {s['macro_f1']:.3f} ({len(s['per_type'])} types)"
          f", false alarms {s['false_alarms_per_house_day']:.3f}/house-day -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--merge", action="store_true",
                    help="re-score with the runtime config's merged types (-> <dataset>_test_merged.json)")
    args = ap.parse_args()
    from .v3_labels import read_v3_labels
    cfg, rt = load_dataset_config(), runtime_config()
    mcfg = json.loads((bundle_folder(rt["plugin"]) / "model" / "model_config.json").read_text(encoding="utf-8"))
    blocks = test_blocks(cfg)
    pred = predict(cfg, rt, blocks)                                        # 1. predictions, no label open
    truth = read_v3_labels(cfg, splits=("labels_test.csv",))               # 2. only now the labels
    types, disabled = list(mcfg["labels"]), list(mcfg.get("disabled_labels") or [])
    s = score_steps(pred, truth, types=types, disabled=disabled)
    if args.merge:
        return write_merged(cfg, rt, mcfg, pred, truth, blocks, s)
    hn_file = Path(cfg["layout"]["root_abs"]) / "2_labels" / "hard_negatives.csv"
    if hn_file.exists():                                                   # 3. v4's hard negatives
        hn = pd.read_csv(hn_file)
        s["hard_negatives"] = score_hard_negatives(pred, hn[hn["split"] == "test"])
    reported = mcfg.get("test_scores") or {"macro_f1": mcfg.get("validation_macro_f1"),
                                           "false_alarms_per_house_day": mcfg.get("validation_false_alarms_per_house_day"),
                                           "on": "validation blocks (the teammate has not read the test blocks)"}
    report = {"dataset": cfg["name"], "model": mcfg["model"], "blocks": [b for b, _, _ in blocks],
              "houses": int(pred["house_id"].nunique()), **s, "training_report": reported,
              "note": "computed by our scripts from the platform's own streaming runtime on the test blocks; labels "
                      "opened only after every step was scored. Simulated feeder, injected anomalies: not field "
                      "performance."}
    out = out_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8", newline="\n")
    hn = s.get("hard_negatives")
    print(f"macro F1 {s['macro_f1']:.3f} (reported {reported['macro_f1']}), detect P {s['detect']['precision']:.3f}"
          f" R {s['detect']['recall']:.3f}, false alarms {s['false_alarms_per_house_day']:.3f}/house-day"
          + (f", hard negatives alarmed {hn['alarmed']}/{hn['windows']}" if hn else "") + f" -> {out}")


if __name__ == "__main__":
    main()
