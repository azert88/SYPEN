"""How well each real check answers, per incident type and severity, on the TEST part of the year (FINISH_PLAN Task 5).

A definite outcome that rules out the true cause ("false normal") is the dangerous error: it is counted separately.
Weak checks are a result to report, not to hide.

    python -m energymind_services.benchmark.check_power --per-cell 6
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import timedelta

import numpy as np
import pandas as pd

from ..data.feeder_data import FeederData
from ..feeder.calibrate import build_topology, load_current
from ..feeder.checks import Ctx, run_check
from ..settings import RESULTS_DIR, load_dataset_config, load_yaml
from .scenarios import KIND, Generator, Incident

# What a correct check answers for each incident type (only the cells where the check is meaningful).
EXPECTED = {
    "neighbour_voltage_consistency": {"voltage_sag": "neighbours_moved", "outage": "neighbours_moved",
                                      "bias:v": "neighbours_normal", "drift:v": "neighbours_normal",
                                      "scale:v": "neighbours_normal",
                                      "service_connection_fault": "neighbours_normal"},
    "upstream_voltage_consistency": {"voltage_sag": "upstream_moved", "bias:v": "upstream_normal",
                                     "scale:v": "upstream_normal",
                                     "service_connection_fault": "upstream_normal"},
    "feeder_power_balance": {"bias:p": "balance_broken", "scale:p": "balance_broken", "falsified": "balance_broken",
                             "drift:p": "balance_broken", "demand_step": "balance_ok", "benign_new_load": "balance_ok"},
    "neighbour_pv_consistency": {"benign_pv_ramp": "pv_ramp_shared", "demand_step": "pv_not_shared",
                                 "benign_new_load": "pv_not_shared"},
    "load_context": {"benign_new_load": "within_known_pattern", "demand_step": "outside_known_pattern"},
    "phase_balance": {"phase_imbalance": "phase_unbalanced", "demand_step": "phase_balanced"},
    "frozen_run": {"frozen": "frozen_confirmed", "dropout": "frozen_confirmed", "bias:p": "not_frozen",
                   "demand_step": "not_frozen"},
    "replay_match": {"replay": "replay_confirmed", "delay": "replay_confirmed", "bias:p": "no_replay",
                     "demand_step": "no_replay"},
    "noise_level": {"noise": "noise_high", "bias:p": "noise_normal", "demand_step": "noise_normal"},
    # v4's second meter: a fault of the main meter moves it alone, a real event moves both
    "check_meter_agreement": {"frozen": "meters_disagree", "dropout": "meters_disagree", "falsified": "meters_disagree",
                              "replay": "meters_disagree", "drift:p": "meters_disagree", "bias:p": "meters_disagree",
                              "outage": "meters_agree", "voltage_sag": "meters_agree", "bias:v": "meters_agree",
                              "demand_step": "meters_agree"},
}
# the planned-work calendar: no fault cell is planned work. Hard negatives (comms maintenance) are measured, not expected
EXPECTED["maintenance_window"] = {cell: "no_planned_maintenance" for exp in list(EXPECTED.values()) for cell in exp
                                  if cell not in ("demand_step", "benign_new_load", "benign_pv_ramp")}


def _cells():
    out = set()
    for exp in EXPECTED.values():
        out |= set(exp)
    return sorted(out)


def run(per_cell: int, seed: int, clean_windows: int = 200) -> dict:
    cfg = load_dataset_config()
    data = FeederData.load(cfg)
    topo = build_topology(data)
    calib = load_current()
    gen = Generator(data, load_yaml("scenarios.yaml"))
    rng = np.random.default_rng(seed)
    index = data.frame(data.nodes[0]).index
    test_from = int(len(index) * 0.75) + 8                 # report 6.2 split: the last 25 % is the test part
    stats = defaultdict(lambda: {"n": 0, "definite": 0, "correct": 0, "false_normal": 0, "outcomes": defaultdict(int)})
    for cell in _cells():
        subtype, _, channel = cell.partition(":")
        for sev in (0.3, 0.6, 1.0):
            for k in range(per_cell):
                if subtype == "benign_pv_ramp":            # a solar ramp needs the sun: pick a midday slot
                    a = int(rng.integers(test_from, len(index) - 40))
                    a = a - (a % 96) + 44
                else:
                    a = int(rng.integers(test_from, len(index) - 40))
                steps = int(rng.integers(4, 9))
                node = str(rng.choice(data.nodes))
                if subtype == "benign_pv_ramp":
                    node = str(rng.choice([n for n in data.nodes if bool(data.house(n)["has_pv"])]))
                inc = Incident(incident_id=f"P-{cell}-{sev}-{k}", subtype=subtype, node=node,
                               start=index[a].isoformat(), end=(index[a] + steps * gen.step).isoformat(),
                               severity=sev, seed=int(rng.integers(2**31)), params={"channel": channel} if channel else {})
                ap = gen.apply(inc)
                if inc.dropped:
                    continue
                view = data.with_frames(ap.frames, ap.upstream)
                # every check on every cell: the planner's rates use the cells where a check is meaningful, but an
                # elimination must never contradict what a check answered under ANY cause (ADR-6)
                for check, exp in EXPECTED.items():
                    ctx = Ctx(view, topo, node, pd.Timestamp(inc.start), pd.Timestamp(inc.end), inc.channels or ["v"])
                    o = run_check(check, ctx, calib)
                    s = stats[(check, cell, sev)]
                    s["n"] += 1
                    s["outcomes"][o.outcome] += 1
                    if o.supported and cell in exp:
                        s["definite"] += 1
                        s["correct"] += int(o.outcome == exp[cell])
                        # a "normal" that contradicts the truth would rule the true cause out
                        s["false_normal"] += int(o.outcome != exp[cell] and o.outcome.endswith(
                            ("normal", "_ok", "not_shared", "balanced", "not_frozen", "no_replay")))
    # clean windows (no fault injected: what a false alarm looks like): every check, on voltage and on power. An outcome
    # seen here may never rule out the causes that explain normal behaviour (agent reasoning.yaml `clean_data_is`)
    for k in range(clean_windows):          # the same clean sample size as the law study (batch 2, C1)
        a = int(rng.integers(test_from, len(index) - 40))
        node = str(rng.choice(data.nodes))
        start, end = index[a], index[a] + int(rng.integers(4, 9)) * gen.step
        for ch in ("v", "p"):
            cell = f"none:{ch}"
            for check in EXPECTED:
                o = run_check(check, Ctx(data, topo, node, pd.Timestamp(start), pd.Timestamp(end), [ch]), calib)
                s = stats[(check, cell, 0.0)]
                s["n"] += 1
                s["outcomes"][o.outcome] += 1
    rows = []
    for (check, cell, sev), s in sorted(stats.items()):
        sub, _, ch = cell.partition(":")
        meaningful = cell in EXPECTED[check]
        rows.append({"check": check, "incident": cell, "kind": "none" if sub == "none" else KIND[sub],
                     "channel": ch or None,
                     "meaningful": meaningful, "severity": sev, "n": s["n"],
                     "definite_rate": round(s["definite"] / s["n"], 3) if s["n"] and meaningful else None,
                     "accuracy_when_definite": round(s["correct"] / s["definite"], 3) if s["definite"] else None,
                     "false_normal": s["false_normal"], "outcomes": dict(s["outcomes"])})
    return {"calibration": calib["version"], "per_cell": per_cell, "seed": seed, "clean_windows": clean_windows,
            "note": "real checks on the measured view of the published dataset with physically consistent injected "
                    "incidents (test part of the year). Measures our generators, not field performance.",
            "rows": rows}


FALSE_NORMAL = ("normal", "_ok", "not_shared", "balanced", "not_frozen", "no_replay")


def run_labelled(clean_windows: int, seed: int, window_steps: int = 8, limit: int | None = None) -> dict:
    """Every check on the ML teammate's LABELLED events of the v3 dataset (no generator: their injected readings as
    measured), after the slice the thresholds were learned on, one window per event and house; plus clean windows
    with no labelled row. Labels are opened here only (benchmark package)."""
    from energymind_physics import load_law_params

    from ..detector.v3_verdict import DERIVED, TYPES
    from .injected_study import CELLS
    from .v3_labels import V3_SUBTYPE, hard_negative_windows, read_v3_labels, v3_events
    cfg = load_dataset_config()
    data = FeederData.load(cfg)
    topo = build_topology(data)
    calib = load_current()
    tz = cfg["grid"]["timezone"]
    step = pd.Timedelta(minutes=int(cfg["grid"]["step_minutes"]))
    index = data.frame(data.nodes[0]).index
    after = index[int(len(index) * load_law_params()["train_fraction"]) + 8]
    evs = [e for e in v3_events(cfg, after) if e["type"] in CELLS][:limit]
    stats = defaultdict(lambda: {"n": 0, "definite": 0, "correct": 0, "false_normal": 0, "outcomes": defaultdict(int)})
    for e in evs:
        kind, ch = CELLS[e["type"]]
        cell = f"{kind}:{ch}" if ch else kind
        sub = V3_SUBTYPE[e["type"]]
        chans = [c for c in (x.rstrip("*") for x in TYPES[e["type"]][2]) if c in ("v", "p", "i")] or ["p"]
        end = min(e["end"] + step, e["start"] + window_steps * step)
        for check, exp in EXPECTED.items():
            o = run_check(check, Ctx(data, topo, e["house_id"], e["start"], end, chans), calib)
            s = stats[(check, cell)]
            s["n"] += 1
            s["outcomes"][o.outcome] += 1
            if o.supported and sub in exp:
                s["definite"] += 1
                s["correct"] += int(o.outcome == exp[sub])
                s["false_normal"] += int(o.outcome != exp[sub] and o.outcome.endswith(FALSE_NORMAL))
    # v4's hard negatives: normal events made to look like faults, what a flagged window with no fault looks like.
    # They count in the clean cells beside the random windows (the agent must answer them as no fault).
    hard = hard_negative_windows(cfg, after)[:limit]
    by_kind: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int))))   # check -> hn kind
    # -> none:<channel> -> outcome -> runs
    for h in hard:
        end = min(h["end"] + step, h["start"] + window_steps * step)
        for ch in ("v", "p"):
            for check in EXPECTED:
                o = run_check(check, Ctx(data, topo, h["house_id"], h["start"], end, [ch]), calib)
                s = stats[(check, f"none:{ch}")]
                s["n"] += 1
                s["outcomes"][o.outcome] += 1
                by_kind[check][h["kind"]][f"none:{ch}"][o.outcome] += 1
    labels = read_v3_labels(cfg)
    flagged = set(zip(labels["house_id"], pd.to_datetime(labels["timestamp"]).dt.tz_localize(tz)))
    rng = np.random.default_rng(seed)
    start_pos = index.get_indexer([after])[0]
    done = 0
    while done < clean_windows:
        a = int(rng.integers(start_pos, len(index) - window_steps - 1))
        node = str(rng.choice(data.nodes))
        if any((node, t) in flagged for t in index[a - 96: a + window_steps]):
            continue
        for ch in ("v", "p"):
            for check in EXPECTED:
                o = run_check(check, Ctx(data, topo, node, index[a], index[a] + window_steps * step, [ch]), calib)
                s = stats[(check, f"none:{ch}")]
                s["n"] += 1
                s["outcomes"][o.outcome] += 1
        done += 1
    subs = {(f"{CELLS[t][0]}:{CELLS[t][1]}" if CELLS[t][1] else CELLS[t][0]): V3_SUBTYPE[t] for t in TYPES if t not in DERIVED}
    rows = []
    for (check, cell), s in sorted(stats.items()):
        kind, _, ch = cell.partition(":")
        meaningful = subs.get(cell) in EXPECTED[check]
        rows.append({"check": check, "incident": cell, "kind": kind, "channel": ch or None, "meaningful": meaningful,
                     "severity": None, "n": s["n"],
                     "definite_rate": round(s["definite"] / s["n"], 3) if s["n"] and meaningful else None,
                     "accuracy_when_definite": round(s["correct"] / s["definite"], 3) if s["definite"] else None,
                     "false_normal": s["false_normal"], "outcomes": dict(s["outcomes"])})
    return {"source": "v3", "dataset": cfg["name"], "calibration": calib["version"], "per_cell": "events",
            "events": len(evs), "seed": seed, "clean_windows": clean_windows, "hard_negative_windows": len(hard),
            "after": after.isoformat(),
            "note": f"real checks on the labelled events of {cfg['name']} (the teammate's injected readings as "
                    "measured), after the threshold-learning slice; clean windows have no labelled row; the clean "
                    "cells also hold the dataset's hard negatives (normal events made to look like faults), if any",
            # the causes each hard-negative kind mimics (its `mimics` field, v3 types mapped as the fault cells are)
            "hard_negative_mimics": {k: sorted({CELLS[t][0] for m in mimics for t in [m.strip().split(" ")[0]]
                                                if t in CELLS})
                                     for k, mimics in sorted({h["kind"]: h["mimics"].split("/") for h in hard}.items())},
            "hard_negatives": {chk: {k: {cell: dict(o) for cell, o in cells.items()} for k, cells in kinds.items()}
                               for chk, kinds in sorted(by_kind.items())},
            "rows": rows}


def study_file(prefix: str, cfg: dict) -> str:
    """<prefix>_v3.json / <prefix>_v4.json, after the dataset's name: each source keeps its own study."""
    return f"{prefix}_{cfg['name'].removeprefix('dataset-')}.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=6)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--clean-windows", type=int, default=200)
    ap.add_argument("--labels", choices=("generator", "v3"), default="generator",
                    help="v3: the teammate's labelled events instead of our generator")
    a = ap.parse_args()
    report = run_labelled(a.clean_windows, a.seed) if a.labels == "v3" else run(a.per_cell, a.seed, a.clean_windows)
    out = RESULTS_DIR / (study_file("check_power", load_dataset_config()) if a.labels == "v3" else "check_power.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for r in report["rows"]:
        print(f"{r['check']:<31} {r['incident']:<25} sev {r['severity']}: definite {r['definite_rate']}, "
              f"accuracy {r['accuracy_when_definite']}, false normal {r['false_normal']}  {r['outcomes']}")
    print("written to", out)


if __name__ == "__main__":
    main()
