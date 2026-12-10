"""The weighing threshold, measured on held-out labelled events (design 2026-11-28, 5.6). BENCHMARK ONLY: labels are
opened here (rule R10), offline; nothing at run time reads them.

For every labelled event of the source's study (after the threshold-learning slice) every check is run once, as the
check study does; on v4 also on every hard negative (a normal event made to look like a fault: truth NO_FAULT, so
closing one on any cause is a wrong closure). On the events of the detector's val and test blocks only (it never trained on them), the agent's weighing
is replayed: the detector re-scores the event window for its per-cause probabilities, the agent's cause list is built
as the engine builds it, the two checks ranked best by value of information are applied, with likelihood tables
re-counted leaving the event's own block out (an event never weighs itself). For each threshold: how many events
would close alone and how many of those name the wrong cause. close_min is the highest of the thresholds that close the
most events within the limit (at least min_closures); else 1.0, and the reason. Only the causes that closed rightly are
validated: the live triage closes on no other cause (final review 2026-11-28).

    python -m energymind_services.benchmark.belief_calibration --limit 0.10 --out ../results/agent/belief_calibration.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

THRESHOLDS = [0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.99]


def calibrate(events: list[dict], *, limit: float, thresholds: list[float], min_closures: int) -> dict:
    """events: {"lead", "p", "truth", "eligible"}. Pure: no data, no model."""
    by = {}
    for t in thresholds:
        closed = [e for e in events if e["eligible"] and e["p"] >= t]
        wrong = sum(1 for e in closed if e["lead"] != e["truth"])
        by[str(t)] = {"closed": len(closed), "wrong": wrong,
                      "wrong_share": round(wrong / len(closed), 4) if closed else None}
    ok = [t for t in thresholds if by[str(t)]["closed"] >= min_closures and by[str(t)]["wrong_share"] <= limit]
    if ok:
        # among the thresholds within the limit, the ones closing the most events tie on what was measured: take the
        # highest of them, the safest live (where the evidence differs from this replay)
        most = max(by[str(t)]["closed"] for t in ok)
        pick = max(t for t in ok if by[str(t)]["closed"] == most)
        validated = sorted({e["lead"] for e in events if e["eligible"] and e["p"] >= pick and e["lead"] == e["truth"]})
        return {"close_min": pick, "validated_causes": validated, "reason": f"highest threshold among those closing the most held-out events with "
                                             f"wrong closures <= {limit:.0%} (at least {min_closures} closures)",
                "by_threshold": by}
    enough = [t for t in thresholds if by[str(t)]["closed"] >= min_closures]
    reason = (f"no threshold keeps wrong closures within the limit of {limit:.0%}" if enough
              else f"too few closures on held-out events (fewer than {min_closures} at every threshold)")
    return {"close_min": 1.0, "validated_causes": [], "reason": reason, "by_threshold": by}


def calibrate_by_cause(events: list[dict], *, limit: float, thresholds: list[float], min_closures: int) -> dict[str, dict]:
    """The same study per cause (the event's lead): each cause earns its own threshold, or stays at 1.0."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        groups[e["lead"]].append(e)
    return {c: calibrate(g, limit=limit, thresholds=thresholds, min_closures=min_closures) for c, g in groups.items()}


def _records(cfg, data, topo, calib, evs, step, window_steps):
    from ..detector.v3_verdict import TYPES
    from ..feeder.checks import Ctx, run_check
    from .check_power import EXPECTED
    from .injected_study import CELLS
    out = []
    for e in evs:
        kind, ch = CELLS[e["type"]]
        chans = [c for c in (x.rstrip("*") for x in TYPES[e["type"]][2]) if c in ("v", "p", "i")] or ["p"]
        end = min(e["end"] + step, e["start"] + window_steps * step)
        outcomes = {chk: run_check(chk, Ctx(data, topo, e["house_id"], e["start"], end, chans), calib).outcome
                    for chk in EXPECTED}
        out.append({**e, "cell": f"{kind}:{ch}" if ch else kind, "kind": kind, "outcomes": outcomes, "end_w": end})
    return out


def _hard_records(cfg, data, topo, calib, hard, step, window_steps):
    """v4's hard negatives (no fault, made to look like one), every check on both channels the check study ran them
    on: their truth is NO_FAULT, so any closure on one is wrong."""
    from energymind_agent.case.belief import NO_FAULT

    from ..feeder.checks import Ctx, run_check
    from .check_power import EXPECTED
    out = []
    for h in hard:
        end = min(h["end"] + step, h["start"] + window_steps * step)
        by_ch = {ch: {chk: run_check(chk, Ctx(data, topo, h["house_id"], h["start"], end, [ch]), calib).outcome
                      for chk in EXPECTED} for ch in ("v", "p")}
        out.append({**h, "type": h["kind"], "kind": NO_FAULT, "cell": None, "by_channel": by_ch, "end_w": end})
    return out


def _tables_without(records, block, base):
    """The checks' observed tables re-counted from the events of other blocks; clean-window ('none:*') cells and the
    laws' tables are kept from the published study, less the held-out block's hard negatives (which the study counts
    in the clean cells): an event never weighs itself."""
    t: dict = {k: {o: {cell: n for cell, n in cells.items() if cell.startswith("none:")} for o, cells in v.items()}
               for k, v in base.items()}
    for r in records:
        if r.get("by_channel") is not None:                       # a hard negative
            if r["block"] == block:
                for ch, outcomes in r["by_channel"].items():
                    for chk, o in outcomes.items():
                        cells = t.get(chk, {}).get(o, {})
                        if cells.get(f"none:{ch}", 0) > 0:
                            cells[f"none:{ch}"] -= 1
            continue
        if r["block"] == block:
            continue
        for chk, o in r["outcomes"].items():
            cells = t.setdefault(chk, {}).setdefault(o, {})
            cells[r["cell"]] = cells.get(r["cell"], 0) + 1
    return t


def main() -> None:
    import numpy as np  # noqa: F401 - loaded with the study's stack
    import pandas as pd
    import yaml

    from energymind_agent.case.belief import NO_FAULT, best_checks, load_tables, prior, tabled, update
    from energymind_agent.case.catalog import REASONING, base_channel
    from energymind_agent.case.hypotheses import ensure_rival_families, from_strings
    from energymind_agent.infra.runtime_config import default_config
    from energymind_contracts import HYPOTHESIS_FAMILY
    from energymind_physics import load_law_params

    from ..data.feeder_data import FeederData
    from ..detector.runtime.open import open_runtime, runtime_config
    from ..feeder.calibrate import build_topology
    from ..feeder.calibrate import load_current
    from ..settings import CONFIGS, load_dataset_config
    from .check_power import EXPECTED
    from .injected_study import CELLS
    from .v3_labels import hard_negative_windows, v3_events

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--limit", type=float, default=0.10)
    ap.add_argument("--min-closures", type=int, default=5)
    ap.add_argument("--window-steps", type=int, default=8)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "results" / "agent" /
                                         "belief_calibration.json"))
    a = ap.parse_args()

    cfg = load_dataset_config()                 # EMS_DATASET_CONFIG: the platform's source (v4), or v3 for the record
    data, calib = FeederData.load(cfg), load_current()
    topo = build_topology(data)
    step = pd.Timedelta(minutes=int(cfg["grid"]["step_minutes"]))
    index = data.frame(data.nodes[0]).index
    after = index[int(len(index) * load_law_params()["train_fraction"]) + 8]
    evs = [e for e in v3_events(cfg, after) if e["type"] in CELLS]
    records = _records(cfg, data, topo, calib, evs, step, a.window_steps) \
        + _hard_records(cfg, data, topo, calib, hard_negative_windows(cfg, after), step, a.window_steps)

    agent_cfg = default_config().investigation
    policy = yaml.safe_load((Path(__file__).resolve().parents[3] / "agent" / "configs" / "policy.yaml")
                            .read_text(encoding="utf-8"))["belief"]
    plugin, source = open_runtime(runtime_config(), cfg)
    base = load_tables()
    replayed, skipped = [], defaultdict(int)
    for r in records:
        if r["split"] not in ("val", "test"):
            continue
        tz = r["start"].tz
        rows = source.rows(r["start"].tz_localize(None) if tz else r["start"],
                           r["end_w"].tz_localize(None) if tz else r["end_w"], [r["house_id"]])
        flagged = [v for v in plugin.score(rows) if v["label"] != "normal"]
        if not flagged:
            skipped["detector did not flag it"] += 1
            continue
        v = max(flagged, key=lambda x: x.get("confidence", 0))
        hyps = from_strings(ensure_rival_families(list(v["hypotheses"]), v["channels"], per_phase=False))
        chan = base_channel((v["channels"] or ["p"])[0])
        tables = _tables_without(records, r["block"], {**base, **{k: base[k] for k in EXPECTED if k in base}})
        b = prior(hyps, (v.get("window") or {}).get("cause_probs"), floor=agent_cfg.belief_prior_floor)
        start = dict(b)
        answers = 0
        outcomes = r["outcomes"] if r.get("by_channel") is None else r["by_channel"].get(chan, r["by_channel"]["p"])
        applied = []
        for chk, _ in best_checks(b, list(EXPECTED), chan, alpha=agent_cfg.belief_alpha, tables=tables)[:2]:
            o = outcomes[chk]
            applied.append([chk, o])
            b = update(b, chk, o, chan, alpha=agent_cfg.belief_alpha, tables=tables)
            answers += int(o != "unsupported")
        lead = max(b, key=b.get)
        eligible = (v["label"] == "measurement_problem" and lead != NO_FAULT
                    and HYPOTHESIS_FAMILY.get(lead) == "measurement" and lead != "falsified_reporting"
                    and tabled(lead) and lead not in REASONING.calibration_kinds
                    and answers >= int(policy["min_supported_answers"])
                    and b.get("falsified_reporting", 0.0) < float(policy["falsified_alert"])
                    and b[lead] > start.get(lead, 0.0))            # the answers raised it (never on the model alone)
        replayed.append({"lead": lead, "p": round(float(b[lead]), 4), "prior_p": round(float(start.get(lead, 0.0)), 4),
                         "truth": r["kind"], "eligible": eligible,
                         "block": r["block"], "split": r["split"], "type": r["type"], "applied": applied,
                         "house_id": r["house_id"], "hard_negative": r["type"] if r["kind"] == NO_FAULT else None})
    out = calibrate(replayed, limit=a.limit, thresholds=THRESHOLDS, min_closures=a.min_closures)
    out["by_cause"] = calibrate_by_cause(replayed, limit=a.limit, thresholds=THRESHOLDS, min_closures=a.min_closures)
    out.update({"limit": a.limit, "min_closures": a.min_closures, "held_out_events": len(replayed),
                "skipped": dict(skipped), "study_events": len(records), "events": replayed,
                "note": "held-out = the detector's val and test blocks; likelihoods re-counted leaving the event's "
                        "block out; evidence = the two checks ranked best by value of information (laws and hard "
                        "rules not replayed: see the design's ruling)"})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"{a.out}: close_min {out['close_min']} ({out['reason']}); held-out events {len(replayed)}")


if __name__ == "__main__":
    main()
