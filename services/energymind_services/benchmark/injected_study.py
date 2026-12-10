"""How each physical law answers on the ML owner's injected dataset (sub-project 4): their own labelled events, replayed
through our law engine on the declared injected source, after the part of the year the tolerances were learned on.
The agent may let a law outcome RULE A CAUSE OUT only where a study saw that cause often enough and never saw the outcome
under it (ADR-6); this study adds the causes our own generator never produced (transformer overload, PV shading,
battery failures) and real measurement faults on a second data source.

Labels are read HERE ONLY (the benchmark package): never by the feeder, the laws or the agent (rule R10). Rows have the
law_power.json format, so scripts/import_law_power.py merges both studies into the agent's audited configuration.

    set EMS_DATASET_CONFIG=configs\\dataset_injected.yaml
    python -m energymind_services.benchmark.injected_study --clean-windows 200
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd

import energymind_contracts as c
from energymind_physics import load_law_params
from energymind_physics.engine import evaluate

from ..data.feeder_data import FeederData
from ..lawdata.adapters import DatasetSeriesSource, SimbenchContextSource
from ..lawdata.calibrate import load_tolerances
from ..settings import RESULTS_DIR, calibration_dir, load_dataset_config, measured_path

# their anomaly type -> the agent's cause and, for meter faults, the channel family it affects (study cell)
CELLS = {
    "meter_bias": ("sensor_bias", "p"), "meter_drift": ("sensor_drift", "p"),
    "meter_frozen": ("frozen_or_dropout", None), "meter_dropout": ("frozen_or_dropout", None),
    "sustained_undervoltage": ("grid_voltage_event", None), "localized_grid_outage": ("outage", None),
    "transformer_overload": ("transformer_overload", None), "pv_partial_shading": ("pv_underperformance", None),
    "battery_charge_failure": ("battery_charge_failure", None),
    "battery_discharge_failure": ("battery_discharge_failure", None),
    # v3 names (the teammate's v3 dataset)
    "meter_noise": ("sensor_noise", "p"), "meter_bias_current": ("sensor_bias", "i"),
    "voltage_sensor_fault": ("sensor_bias", "v"), "falsified_under_report": ("falsified_reporting", None),
    "falsified_replay": ("delay_or_replay", None),
}


def labels_path(cfg: dict):
    return measured_path(cfg).with_name("labels_all_houses.parquet")


def events(labels: pd.DataFrame, tz: str, after: pd.Timestamp) -> list[dict]:
    """One row per (event, house): its type, start and end (data time, tz-aware), for events starting after `after`."""
    a = labels[labels["is_anomaly"] == 1].copy()
    a["timestamp"] = pd.to_datetime(a["timestamp"]).dt.tz_localize(tz)
    g = a.groupby(["event_id", "house_id"]).agg(type=("anomaly_type", "first"), start=("timestamp", "min"),
                                                end=("timestamp", "max")).reset_index()
    return [r for r in g.to_dict("records") if r["start"] >= after and r["type"] in CELLS]


def _statuses(data, cfg, ctx, start, end, tol, params) -> tuple[dict[str, str], list[str]]:
    req = c.LawRequest(asset_id=ctx.asset.asset_id, window_id="W-study", start=start.to_pydatetime(),
                       end=end.to_pydatetime(), context=ctx, scope_token="study", idempotency_key="study")
    rep = evaluate(req, DatasetSeriesSource(data, cfg), tol, params)
    # a law evaluated through a fallback is recorded under its own key: the agent lets it support only, so it must not
    # be audited as the full law (found 2026-11-14: L7's neighbour form reads 'violated' under real undervoltages)
    return ({(f"{r.law_id}:{r.fallback}" if r.fallback else r.law_id): r.status for r in rep.results},
            [f"{s.finding}:{s.channel}" for s in rep.symptoms])


def run(clean_windows: int, seed: int, window_steps: int = 3, limit: int | None = None,
        labels_kind: str = "injected") -> dict:
    """labels_kind: `injected` (the ML owner's labels_all_houses.parquet beside the injected table) or `v3` (the
    teammate's v3 dataset, 2_labels/)."""
    cfg = load_dataset_config()
    if labels_kind == "injected" and cfg["measured"]["format"] == "csv_per_node":
        raise SystemExit("set EMS_DATASET_CONFIG to the injected source's config (configs/dataset_injected.yaml)")
    data = FeederData.load(cfg)
    ctxs = SimbenchContextSource(data, cfg)
    tol = load_tolerances(calibration_dir(cfg) / "laws.json")
    if tol is None:
        raise SystemExit("no law tolerances for this source: run lawdata.calibrate with --guard-against first")
    params = load_law_params()
    tz = cfg["grid"]["timezone"]
    step = pd.Timedelta(minutes=int(cfg["grid"]["step_minutes"]))
    index = data.frame(data.nodes[0]).index
    after = index[int(len(index) * params["train_fraction"]) + 8]          # never on the slice tolerances learned on
    hard: list[dict] = []
    if labels_kind == "v3":
        from .v3_labels import hard_negative_windows, read_v3_labels, v3_events
        labels = read_v3_labels(cfg)
        evs = [e for e in v3_events(cfg, after) if e["type"] in CELLS][:limit]
        hard = hard_negative_windows(cfg, after)[:limit]      # v4: normal events made to look like faults
    else:
        labels = pd.read_parquet(labels_path(cfg), columns=["timestamp", "house_id", "is_anomaly", "anomaly_type",
                                                             "event_id"])
        evs = events(labels, tz, after)[:limit]
    counts: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    symptoms: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for h in hard:                       # they count as clean: what a flagged window with no fault looks like
        end = min(h["end"] + step, h["start"] + window_steps * step)
        st, sy = _statuses(data, cfg, ctxs.context(h["house_id"]), h["start"], end, tol, params)
        for law, status in st.items():
            counts[(law, "clean")][status] += 1
        for s in sy:
            symptoms["clean"][s] += 1
    for e in evs:
        kind, ch = CELLS[e["type"]]
        cell = f"{kind}:{ch}" if ch else kind
        end = min(e["end"] + step, e["start"] + window_steps * step)
        st, sy = _statuses(data, cfg, ctxs.context(e["house_id"]), e["start"], end, tol, params)
        for law, status in st.items():
            counts[(law, cell)][status] += 1
        for s in sy:
            symptoms[cell][s] += 1
    # clean windows: no labelled row of that house in the window or its baseline
    bad = labels[labels["is_anomaly"] == 1]
    flagged = set(zip(bad["house_id"], pd.to_datetime(bad["timestamp"]).dt.tz_localize(tz)))
    rng = np.random.default_rng(seed)
    start_pos = index.get_indexer([after])[0]
    done = 0
    while done < clean_windows:
        a = int(rng.integers(start_pos, len(index) - window_steps - 1))
        node = str(rng.choice(data.nodes))
        span = index[a - params["baseline_steps"]: a + window_steps]
        if any((node, t) in flagged for t in span):
            continue
        st, sy = _statuses(data, cfg, ctxs.context(node), index[a], index[a] + window_steps * step, tol, params)
        for law, status in st.items():
            counts[(law, "clean")][status] += 1
        for s in sy:
            symptoms["clean"][s] += 1
        done += 1
    rows = []
    for (law, cell), stt in sorted(counts.items()):
        kind, _, ch = cell.partition(":")
        rows.append({"law": law, "incident": cell, "kind": "none" if cell == "clean" else kind, "channel": ch or None,
                     "severity": 0.0, **dict(stt), "n": sum(stt.values())})
    return {"source": labels_kind, "dataset": cfg["name"], "tolerances": tol.get("snapshot_id"), "per_cell": "events",
            "events": len(evs), "clean_windows": clean_windows, "hard_negative_windows": len(hard), "seed": seed,
            "window_steps": window_steps,
            "after": after.isoformat(),
            "note": f"the ML owner's labelled events of {cfg['name']} after the tolerance-learning slice, one "
                    "window per event and house; clean windows have no labelled row in them or their baseline",
            "symptoms": {k: dict(v) for k, v in symptoms.items()}, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-windows", type=int, default=200)
    ap.add_argument("--seed", type=int, default=29)
    ap.add_argument("--window-steps", type=int, default=3)
    ap.add_argument("--labels", choices=("injected", "v3"), default="injected")
    a = ap.parse_args()
    report = run(a.clean_windows, a.seed, a.window_steps, labels_kind=a.labels)
    from .check_power import study_file
    out = RESULTS_DIR / (study_file("law_power", load_dataset_config()) if a.labels == "v3" else "law_power_injected.json")
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    for r in report["rows"]:
        if r.get("violated") or r.get("verified"):
            print(f"{r['law']:<28} {r['incident']:<26} verified {r.get('verified', 0):>4}  violated "
                  f"{r.get('violated', 0):>4}  n/a {r.get('not_applicable', 0):>4}")
    print(f"{report['events']} event windows, {report['clean_windows']} clean windows -> {out}")


if __name__ == "__main__":
    main()
