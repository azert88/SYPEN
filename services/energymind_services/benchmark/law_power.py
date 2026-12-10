"""How each physical law answers, per injected incident type and severity, on the TEST part of the year (plan 2026-11-10
step 4; physics_laws.md). The agent may let a law outcome RULE A CAUSE OUT only where this study shows the outcome never
occurred while that cause was the truth (ADR-6). Clean windows measure the false-violation rate.

    python -m energymind_services.benchmark.law_power --per-cell 6
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import timedelta

import numpy as np
import pandas as pd

import energymind_contracts as c
from energymind_physics import load_law_params
from energymind_physics.engine import evaluate

from ..data.feeder_data import FeederData
from ..lawdata.adapters import DatasetSeriesSource, SimbenchContextSource
from ..lawdata.calibrate import load_tolerances
from ..settings import RESULTS_DIR, load_dataset_config, load_yaml
from .scenarios import KIND, SUBTYPES, Generator, Incident

BOTH_CHANNELS = ("bias", "drift", "scale", "noise")      # sensor faults studied on voltage AND power (cell "bias:v")


def _report(view, cfg, ctx, start, end, tol, params) -> dict[str, str]:
    req = c.LawRequest(asset_id=ctx.asset.asset_id, window_id="W-study", start=start.to_pydatetime(),
                       end=end.to_pydatetime(), context=ctx, scope_token="study", idempotency_key="study")
    return {r.law_id: r.status for r in evaluate(req, DatasetSeriesSource(view, cfg), tol, params).results}


def run(per_cell: int, seed: int, clean_windows: int) -> dict:
    cfg = load_dataset_config()
    data = FeederData.load(cfg)
    ctxs = SimbenchContextSource(data, cfg)
    tol, params = load_tolerances(), load_law_params()
    if tol is None:
        raise SystemExit("no law tolerances: run python -m energymind_services.lawdata.calibrate first")
    gen = Generator(data, load_yaml("scenarios.yaml"))
    rng = np.random.default_rng(seed)
    index = data.frame(data.nodes[0]).index
    test_from = int(len(index) * 0.75) + 8
    counts: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    subtypes = [*SUBTYPES, "service_connection_fault"] if "service_connection_fault" not in SUBTYPES else list(SUBTYPES)
    cells = [f"{s}:{ch}" for s in subtypes if s in BOTH_CHANNELS for ch in ("v", "p")] +             [s for s in subtypes if s not in BOTH_CHANNELS]
    for cell in cells:
        subtype, _, ch = cell.partition(":")
        for sev in (0.3, 0.6, 1.0):
            for k in range(per_cell):
                a = int(rng.integers(test_from, len(index) - 40))
                if subtype == "benign_pv_ramp":
                    a = a - (a % 96) + 44
                    node = str(rng.choice([n for n in data.nodes if bool(data.house(n)["has_pv"])]))
                else:
                    node = str(rng.choice(data.nodes))
                steps = int(rng.integers(3, 7))
                inc = Incident(incident_id=f"L-{cell}-{sev}-{k}", subtype=subtype, node=node,
                               start=index[a].isoformat(), end=(index[a] + steps * gen.step).isoformat(),
                               severity=sev, seed=int(rng.integers(2**31)), params={"channel": ch} if ch else {})
                ap = gen.apply(inc)
                if inc.dropped:
                    continue
                view = data.with_frames(ap.frames, ap.upstream)
                for law, status in _report(view, cfg, ctxs.context(node), pd.Timestamp(inc.start),
                                           pd.Timestamp(inc.end), tol, params).items():
                    counts[(law, cell, sev)][status] += 1
    for k in range(clean_windows):
        a = int(rng.integers(test_from, len(index) - 40))
        node = str(rng.choice(data.nodes))
        s = pd.Timestamp(index[a])
        for law, status in _report(data, cfg, ctxs.context(node), s, s + 3 * gen.step, tol, params).items():
            counts[(law, "clean", 0.0)][status] += 1
    rows = [{"law": law, "incident": cell, "kind": KIND.get(cell.partition(":")[0], "none"),
             "channel": cell.partition(":")[2] or None, "severity": sev, **dict(st), "n": sum(st.values())}
            for (law, cell, sev), st in sorted(counts.items())]
    # outcome -> causes under which it was OBSERVED (an elimination of such a cause by that outcome would be wrong)
    seen: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["incident"] == "clean":
            continue
        for status in ("verified", "violated"):
            if r.get(status):
                kinds = seen[r["law"]][status]
                if r["kind"] not in kinds:
                    kinds.append(r["kind"])
    return {"tolerances": tol.get("snapshot_id"), "per_cell": per_cell, "seed": seed, "clean_windows": clean_windows,
            "note": "physical laws on the measured view of the published dataset with physically consistent injected "
                    "incidents (test part of the year). Measures our generators, not field performance.",
            "observed_under": {law: {s: sorted(k) for s, k in v.items()} for law, v in seen.items()}, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=6)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--clean-windows", type=int, default=200)
    a = ap.parse_args()
    report = run(a.per_cell, a.seed, a.clean_windows)
    out = RESULTS_DIR / "law_power.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for r in report["rows"]:
        if r.get("violated") or r.get("verified"):
            print(f"{r['law']:<26} {r['incident']:<25} sev {r['severity']}: verified {r.get('verified', 0)}, "
                  f"violated {r.get('violated', 0)}, n/a {r.get('not_applicable', 0)}")
    print("written to", out)


if __name__ == "__main__":
    main()
