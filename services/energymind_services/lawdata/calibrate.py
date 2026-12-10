"""Learn every law tolerance on the CLEAN training slice (energymind_physics/laws.yaml): nothing is set by hand.

For each node, random clean windows of the training part of the year are evaluated with the same code the engine uses
(`evaluate_stats`). Tolerance = margin x the (1 - target_fpr) quantile of the statistic (one-sided laws), or of its
distance to the median (two-sided laws, whose median is the learned offset: line losses, meter gain). Per node, plus a
pooled "*" entry. Grid-dependent tolerances are tied to the topology snapshot they were learned on.

    python -m energymind_services.lawdata.calibrate        # the published feeder -> data/work/calibration/laws.json
    python -m energymind_services.lawdata.calibrate --context-url URL --measurements-url URL --assets A,B
        --from 2026-09-01T00:00:00+00:00 --to 2026-09-15T00:00:00+00:00 --scope-token T   (any topology)
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from energymind_physics import load_law_params
from energymind_physics.engine import evaluate_stats
from energymind_physics.laws import ONE_SIDED, RATING_LAWS, Stat, Window

from ..data.unclean import UncleanSpans
from ..settings import calibration_dir, load_dataset_config
from .adapters import DatasetSeriesSource, SimbenchContextSource

MIN_SAMPLES = 20


def _tol(values: list[float], one_sided: bool, p: dict) -> dict | None:
    x = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    k = p.get("trim_mad_k")
    if k and one_sided and len(x) >= MIN_SAMPLES:
        # one-sided (a shortfall, an excess): Tukey's upper fence, k interquartile ranges above the third quartile
        q1, q3 = np.quantile(x, [0.25, 0.75])
        x = x[x <= q3 + k * (q3 - q1)]      # q1 == q3: three quarters of the clean values are one number: fence there
    if k and not one_sided and len(x) >= MIN_SAMPLES:
        # a source whose learning slice holds injected events (two-sided statistics only: a one-sided one is skewed by
        # nature and its median is often 0): drop the samples further than k robust sigmas (MAD) from
        # the median, so a few windows hit by an event cannot widen a tolerance (label-free; off unless the source asks)
        sigma = 1.4826 * float(np.median(np.abs(x - np.median(x))))
        if sigma > 0:
            x = x[np.abs(x - np.median(x)) <= k * sigma]
    if len(x) < MIN_SAMPLES:
        return None
    if one_sided:
        hw = float(np.quantile(x, 1 - p["target_fpr"])) * p["margin"]       # may be exactly 0 (e.g. PV at night)
        return {"center": 0.0, "lo": 0.0, "hi": hw, "half_width": hw, "n": int(len(x))}
    # two-sided: bounds from BOTH tails (clean residuals are skewed: losses are positive, meter errors are not)
    center = float(np.median(x))
    lo = center - p["margin"] * (center - float(np.quantile(x, p["target_fpr"] / 2)))
    hi = center + p["margin"] * (float(np.quantile(x, 1 - p["target_fpr"] / 2)) - center)
    lo, hi = min(lo, center - 1e-9), max(hi, center + 1e-9)
    return {"center": round(center, 6), "lo": round(lo, 6), "hi": round(hi, 6),
            "half_width": round(max(center - lo, hi - center), 6), "n": int(len(x))}


def learn_tolerances_from(contexts: dict, source, start, end, step, p: dict, unclean=None) -> dict:
    """Any topology: `contexts` = {node: NodeContext} (one snapshot), `source.series(meters, start, end)` = the
    measurement store (HTTP or local), [start, end) = the CLEAN history to learn on, `step` = the meters' cadence."""
    rng = np.random.default_rng(p["seed"])
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=step, inclusive="left")
    n_train = len(idx)
    samples: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for node, ctx in contexts.items():
        meters = list(dict.fromkeys([m.meter_id for m in ctx.meters] + [n.meter_id for n in ctx.neighbours if n.meter_id]))
        S = source.series(meters, idx[0], idx[n_train - 1] + step)
        lo, hi = p["baseline_steps"], n_train - p["window_steps"] - 1
        for pos in rng.integers(lo, hi, size=p["windows_per_node"]):
            w = Window(pd.Timestamp(idx[pos]), pd.Timestamp(idx[pos + p["window_steps"]]),
                       pd.Timestamp(idx[pos - p["baseline_steps"]]))
            if unclean is not None and unclean.overlaps(w.start, w.end):
                continue                 # v4: a span of the clean view that is not clean is never learned on
            seen_keys: set[str] = set()
            for law, st in evaluate_stats(ctx, S, w, p).items():
                if not isinstance(st, Stat) or law in RATING_LAWS:     # a declared bound is never learned
                    continue
                seen_keys.add(st.key)
                if st.parts:
                    for part, v in st.parts.items():
                        samples[f"{st.key}:{part}"][node].append(v)
                else:
                    samples[st.key][node].append(st.value)
            # the no-impedance form of L7 is learned too, so a partial context can still use it
            no_rx = ctx.model_copy(update={"zone": None})
            st7 = evaluate_stats(no_rx, S, w, p).get("L7_voltage_sensitivity")
            if isinstance(st7, Stat) and st7.key not in seen_keys:        # already learned when there is no zone
                samples[st7.key][node].append(st7.value)
    laws: dict[str, dict] = {}
    for key, per_node in samples.items():
        one_sided = key in ONE_SIDED
        entry = {n: t for n, vals in per_node.items() if (t := _tol(vals, one_sided, p))}
        pooled = _tol([v for vals in per_node.values() for v in vals], one_sided, p)
        if pooled:
            entry["*"] = pooled
        floor = (p.get("min_half_width") or {}).get(key)
        if floor:                         # a law whose clean statistic is exactly constant still allows rounding
            for t in entry.values():
                if t["half_width"] < floor:
                    t.update(lo=min(t["lo"], t["center"] - floor), hi=max(t["hi"], t["center"] + floor),
                             half_width=floor)
        if entry:
            laws[key] = entry
    ctx0 = next(iter(contexts.values()))
    return {"name": p["name"], "snapshot_id": ctx0.topology_snapshot_id, "snapshot_hash": ctx0.snapshot_hash,
            "learned_on": [pd.Timestamp(start).isoformat(), pd.Timestamp(end).isoformat()],
            "params": {k: p[k] for k in ("target_fpr", "margin", "train_fraction", "windows_per_node", "window_steps",
                                         "baseline_steps", "min_coverage")} | ({"trim_mad_k": p["trim_mad_k"]} if p.get("trim_mad_k") else {}),
            "laws": laws}


def learn_tolerances(data, ctx_source: SimbenchContextSource, p: dict, nodes=None) -> dict:
    """The published feeder: its first `train_fraction` of the year, through the generic learner."""
    nodes = list(nodes or data.nodes)
    p = {**p, "trim_mad_k": (data.cfg.get("calibration") or {}).get("trim_mad_k")}
    idx = data.frame(nodes[0]).index
    n_train = int(len(idx) * p["train_fraction"])
    step = idx[1] - idx[0]
    tol = learn_tolerances_from({n: ctx_source.context(n) for n in nodes}, DatasetSeriesSource(data, ctx_source.cfg),
                                idx[0], idx[n_train - 1] + step, step, p, unclean=UncleanSpans.of(data.cfg))
    tol.pop("learned_on", None)
    return tol


def calibrate_from_services(*, context_url: str, measurements_url: str, assets: list[str], start, end,
                            scope_token: str, params: dict, client=None) -> dict:
    """A topology we have never seen, from the two contract endpoints: GET /v1/nodes/{id}/context and
    POST /v1/measurements:query. [start, end) must be CLEAN history (no known incident)."""
    import httpx

    import energymind_contracts as c

    from energymind_physics.http_source import HttpSeriesSource
    http = client or httpx.Client(timeout=params["store_timeout_s"])
    contexts = {}
    for asset in assets:
        r = http.get(f"{context_url.rstrip('/')}/v1/nodes/{asset}/context", params={"scope_token": scope_token})
        if r.status_code >= 400:
            raise RuntimeError(f"node context for {asset}: {r.status_code} {r.text[:200]}")
        contexts[asset] = c.NodeContext.model_validate(r.json())
    snaps = {ctx.snapshot_hash for ctx in contexts.values()}
    if len(snaps) != 1 or None in snaps:
        raise RuntimeError("tolerances are learned on ONE topology snapshot: the assets' contexts disagree or have none")
    first = next(iter(contexts.values()))
    own = next((m for m in first.meters if m.location.asset_id == first.asset.asset_id), None)
    if own is None:
        raise RuntimeError(f"the context of {first.asset.asset_id} describes no meter of its own")
    source = HttpSeriesSource(measurements_url, scope_token=scope_token, client=http)
    if own.cadence_s:
        step = pd.Timedelta(seconds=own.cadence_s)
    else:          # cadence is optional in the contract: measure it on one day of the store's own timestamps
        day = source.series([own.meter_id], pd.Timestamp(start), pd.Timestamp(start) + pd.Timedelta(days=1))
        gaps = [s.index.to_series().diff().dropna() for s in day._s.values() if len(s) > 2]
        if not gaps:
            raise RuntimeError(f"{own.meter_id}: no cadence declared and no data to measure it on")
        step = pd.concat(gaps).median()
    return learn_tolerances_from(contexts, source, start, end, step, params)


def compare_tolerances(learned: dict, reference: dict, max_ratio: float) -> list[str]:
    """One line per law and node whose tolerance, AS THE ENGINE WILL USE IT (the node's own entry, else the pooled "*"),
    exceeds `max_ratio` x the reference's. A law on one side only is skipped; a reference of 0 flags any learned value
    above 0."""
    out = []
    for key, entry in sorted(learned.get("laws", {}).items()):
        ref_entry = reference.get("laws", {}).get(key)
        if not ref_entry:
            continue
        for node in sorted((set(entry) | set(ref_entry)) - {"*"}) + ["*"]:
            mine = (entry.get(node) or entry.get("*") or {}).get("half_width")
            ref = (ref_entry.get(node) or ref_entry.get("*") or {}).get("half_width")
            if mine is None or ref is None or mine <= max_ratio * ref:
                continue
            ratio = f"{mine / ref:.2f}x" if ref else "reference is 0"
            who = "pooled" if node == "*" else node
            out.append(f"{key} [{who}]: learned half-width {mine} vs reference {ref} ({ratio}, bound {max_ratio}x)")
    return out


def write_unless_wider(tol: dict, out: Path, reference: dict | None, max_ratio: float) -> list[str]:
    """The guard runs BEFORE anything is written: a refused tolerance file never reaches disk (the service loads
    whatever laws.json it finds). Returns the offending lines; empty = written."""
    wider = compare_tolerances(tol, reference, max_ratio) if reference is not None else []
    if not wider:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(tol, indent=1), encoding="utf-8")
    return wider


def load_tolerances(path: Path | None = None) -> dict | None:
    path = path or calibration_dir(load_dataset_config()) / "laws.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Learn the law tolerances of a topology from its clean history.")
    ap.add_argument("--context-url", help="node context service (GET /v1/nodes/{id}/context); omit = the published feeder")
    ap.add_argument("--measurements-url", help="measurement store (POST /v1/measurements:query)")
    ap.add_argument("--assets", help="comma-separated asset ids of the zone(s) to calibrate")
    ap.add_argument("--from", dest="start", help="start of CLEAN history, ISO 8601 with timezone")
    ap.add_argument("--to", dest="end", help="end of CLEAN history, ISO 8601 with timezone")
    ap.add_argument("--scope-token", help="token the services accept for these assets")
    ap.add_argument("--guard-against", metavar="CONFIG", help="also learn the tolerances of this dataset config (the "
                    "clean reference, with the active config's boundary meters) and exit 1 if any law got wider than "
                    "laws.yaml relearn_max_ratio")
    ap.add_argument("--out", default=None, help="default: laws.json in the active source's calibration directory")
    args = ap.parse_args()
    p = load_law_params()
    if args.context_url:
        missing = [n for n in ("measurements_url", "assets", "start", "end", "scope_token") if not getattr(args, n)]
        if missing:
            ap.error("with --context-url, also give: " + ", ".join("--" + m.replace("_", "-") for m in missing))
        tol = calibrate_from_services(context_url=args.context_url, measurements_url=args.measurements_url,
                                      assets=args.assets.split(","), start=pd.Timestamp(args.start),
                                      end=pd.Timestamp(args.end), scope_token=args.scope_token, params=p)
    else:
        from ..data.feeder_data import FeederData
        cfg = load_dataset_config()
        data = FeederData.load(cfg)
        tol = learn_tolerances(data, SimbenchContextSource(data, cfg), p)
    out = Path(args.out) if args.out else calibration_dir(load_dataset_config()) / "laws.json"
    reference = None
    if args.guard_against:
        import copy
        ref_cfg = copy.deepcopy(load_dataset_config(args.guard_against))
        # the same simulated boundary channels on both sides; the clean files hold no boundary column of their own
        ref_cfg["boundary"] = {"simulated": list(load_dataset_config()["boundary"].get("simulated") or []), "map": {}}
        ref = FeederData.load(ref_cfg)
        reference = learn_tolerances(ref, SimbenchContextSource(ref, ref_cfg), p)
    wider = write_unless_wider(tol, out, reference, p["relearn_max_ratio"])
    for key, entry in sorted(tol["laws"].items()):
        star = entry.get("*", {})
        print(f"{key:<40} center {star.get('center')}  half-width {star.get('half_width')}  (n={star.get('n')})")
    if wider:
        for line in wider:
            print("WIDER THAN THE CLEAN REFERENCE:", line)
        print(f"REFUSED: nothing written to {out}")
        raise SystemExit(1)
    print("snapshot", tol["snapshot_id"], "written to", out)
    if reference is not None:
        print(f"guard: every law and node within {p['relearn_max_ratio']}x of the clean reference")


if __name__ == "__main__":
    main()
