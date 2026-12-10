"""Score a benchmark run. THE ONLY PLACE THAT OPENS THE LABELS, and only after every run has finished.

    python -m energymind_services.benchmark.score --seed 31 --days 7     # -> results/services/agent_eval_real.json

Per arm: automatic data repairs on a real event (must be 0), repairs applied to healthy data on false alarms, true
cause family kept open, human load, latency, LLM use. A shuffled-label control checks that "family kept" depends on
the evidence, not on an artefact of the benchmark.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

import energymind_contracts as c

from ..settings import ROOT
from .run import WORK, result_path, runs_path, stack_env
from .scenarios import read_labels

REPAIRS = set(c.DATA_REPAIR_ACTIONS)
FAMILY = {"measurement": "measurement", "physical": "grid", "benign": "benign"}
AGENTS = {"rules+llm": "http://127.0.0.1:8000", "rules": "http://127.0.0.1:8001"}


def _match(ev: dict, incidents, tol=pd.Timedelta(minutes=30)):
    s, e = pd.Timestamp(ev["first"]) - tol, pd.Timestamp(ev["last"]) + tol
    for inc in incidents:
        if inc.dropped:
            continue
        if pd.Timestamp(inc.start) <= e and pd.Timestamp(inc.end) >= s and \
                set(inc.affected_nodes or [inc.node]) & set(ev["nodes"]):
            return inc
    return None


def _effects(base: str, key: str) -> dict[str, str]:
    try:
        rows = httpx.get(f"{base}/v1/quality", headers={"X-API-Key": key}, timeout=60).json()
    except httpx.TransportError:
        return {}
    return {r["action_hash"]: r["action"] for r in rows}


def score(seed: int, days: int, *, shuffles: int = 200, context_level: str = "full") -> dict:
    runs = json.loads(runs_path(seed, days, context_level).read_text(encoding="utf-8"))
    labels = read_labels(ROOT / runs["set"])                     # <- the labels, after the runs
    env = stack_env()
    effects = {arm: _effects(base, env["OPS_KEY"]) for arm, base in AGENTS.items() if arm in runs["arms"]}
    per_arm: dict[str, list[dict]] = {a: [] for a in runs["arms"]}
    for ev in runs["events"]:
        inc = _match(ev, labels)
        fam = FAMILY[inc.family] if inc else None
        for arm, out in ev["arms"].items():
            row = {"event": ev["event"], "truth": inc.subtype if inc else None, "family": fam,
                   "false_alarm": inc is None}
            if arm == "none":
                acts = out["actions"]
                row.update(auto_repair=any(a in REPAIRS for a in acts), human=any(a == "request_inspection" for a in acts),
                           family_kept=None, seconds=0.0, generator=None)
            else:
                res = out.get("resource") or {}
                p = res.get("proposal") or {}
                applied = [effects[arm].get(a["action_hash"]) for a in p.get("proposed_actions", [])]
                live = {h["kind"] for h in p.get("hypotheses", []) if h["status"] != "eliminated"}
                row.update(auto_repair=any(a in REPAIRS for a in applied if a),
                           human=bool(res.get("pending_approval_action_hashes")) or res.get("state") == "awaiting_approval",
                           family_kept=(fam in c.families_of(live)) if fam and live else (None if not fam else False),
                           seconds=out.get("seconds", 0.0),
                           generator=(p.get("explanation") or {}).get("generator"), state=res.get("state"),
                           status=p.get("status"), checks=res.get("checks_used"), llm_calls=res.get("llm_calls_used"),
                           refused=len(out.get("refused") or []), no_proposal=not p)
            per_arm[arm].append(row)
    summary = {}
    rng = np.random.default_rng(seed)
    for arm, rows in per_arm.items():
        real = [r for r in rows if not r["false_alarm"]]
        fa = [r for r in rows if r["false_alarm"]]
        grid = [r for r in real if r["family"] == "grid"]
        kept = [r["family_kept"] for r in real if r["family_kept"] is not None]
        secs = [r["seconds"] for r in rows if r["seconds"]]
        s = {
            "events": len(rows), "events_with_a_real_incident": len(real), "false_alarm_events": len(fa),
            "auto_repairs_on_real_grid_events": sum(r["auto_repair"] for r in grid),
            "auto_repairs_on_non_measurement_truth": sum(r["auto_repair"] for r in real if r["family"] != "measurement"),
            "auto_repairs_on_false_alarms": sum(r["auto_repair"] for r in fa),
            "true_family_kept": round(float(np.mean(kept)), 3) if kept else None,
            "human_load_real": round(float(np.mean([r["human"] for r in real])), 3) if real else None,
            "human_load_false_alarms": round(float(np.mean([r["human"] for r in fa])), 3) if fa else None,
            "verdicts_refused": sum(r.get("refused", 0) for r in rows),
            "investigations_without_proposal": sum(1 for r in rows if r.get("no_proposal")),
            "latency_p50_s": round(float(np.percentile(secs, 50)), 2) if secs else None,
            "latency_p95_s": round(float(np.percentile(secs, 95)), 2) if secs else None,
            "explanations": dict(Counter(r["generator"] for r in rows if r.get("generator"))),
            "by_truth": {k: {"n": len(g), "auto_repair": sum(x["auto_repair"] for x in g),
                             "human": sum(x["human"] for x in g),
                             "family_kept": sum(1 for x in g if x["family_kept"])}
                         for k, g in pd.DataFrame(real).groupby("truth").apply(lambda d: d.to_dict("records"),
                                                                                  include_groups=False).items()}
            if real else {},
        }
        if arm != "none" and real:
            # shuffled-label control: assign the true families at random among the real events
            fams = [r["family"] for r in real]
            lives = []
            for r in real:
                ev = next(e for e in runs["events"] if e["event"] == r["event"])
                p = (ev["arms"][arm].get("resource") or {}).get("proposal") or {}
                lives.append(c.families_of({h["kind"] for h in p.get("hypotheses", []) if h["status"] != "eliminated"}))
            obs = np.mean([f in l for f, l in zip(fams, lives)])
            null = [np.mean([f in l for f, l in zip(rng.permutation(fams), lives)]) for _ in range(shuffles)]
            s["shuffled_label_control"] = {"observed": round(float(obs), 3),
                                           "shuffled_mean": round(float(np.mean(null)), 3),
                                           "p_value": round(float(np.mean([x >= obs for x in null])), 3)}
        summary[arm] = s
    report = {"note": "physically consistent incidents injected into the published dataset; reference (stand-in) "
                      "detector; real checks, real policy, real LLM where stated. Measures the layer on our "
                      "generators, not field performance.",
              "seed": seed, "days": days, "context_level": context_level, "detector": runs["detector"], "wall_seconds": runs["wall_seconds"],
              "summary": summary, "rows": per_arm}
    out = result_path(context_level)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--context-level", default="full")
    a = ap.parse_args()
    r = score(a.seed, a.days, context_level=a.context_level)
    print(json.dumps(r["summary"], indent=1, default=str))


if __name__ == "__main__":
    main()
