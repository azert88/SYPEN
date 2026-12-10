"""What running the agent costs, measured from its audit trail (jury platform plan Task 6, the brief's business scope).

    python -m energymind_services.benchmark.running_cost [--audit agent/data/stack/agent/audit.jsonl]

Tokens per investigation are summed from the agent's own `agent_turn` records. The model's limits and prices are
declared inputs (configs/running_cost.yaml, with their source and date), never guessed: a price left empty is shown
as "not set". The audit records one token total per turn (prompt + completion), so a cost is a range: every token at
the input price (low) to every token at the output price (high).
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from ..settings import ROOT, load_yaml

OUT = ROOT.parent / "results" / "agent" / "running_cost.json"


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def cost_per_investigation(rows: list[dict]) -> dict:
    tokens, calls = defaultdict(int), defaultdict(int)
    for r in rows:
        if r.get("type") == "agent_turn" and r.get("incident_id"):
            tokens[r["incident_id"]] += int(r.get("tokens") or 0)
            calls[r["incident_id"]] += 1
    t = list(tokens.values())
    return {"investigations": len(t), "tokens_p50": statistics.median(t) if t else None,
            "tokens_p95": _pct(t, 0.95) if t else None,
            "calls_p50": statistics.median(calls.values()) if calls else None, "tokens_total": sum(t)}


def running_cost(c: dict, cfg: dict) -> dict:
    tpd = (cfg.get("limits") or {}).get("tokens_per_day")
    per = c.get("tokens_p50")
    lo, hi = cfg.get("price_per_mtok_in"), cfg.get("price_per_mtok_out")
    months = None
    if per and lo is not None and hi is not None:
        months = [{"investigations_per_day": n, "usd_low": round(n * 30 * per / 1e6 * lo, 2),
                   "usd_high": round(n * 30 * per / 1e6 * hi, 2)} for n in cfg.get("volumes_per_day") or []]
    return {**c, "free_tier_investigations_per_day": int(tpd // per) if tpd and per else None, "per_month": months,
            "model": cfg.get("model"), "limits": cfg.get("limits"), "prices": {"per_mtok_in": lo, "per_mtok_out": hi,
                                                                               "source": cfg.get("price_source")}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--audit", default=str(ROOT.parent / "agent" / "data" / "stack" / "agent" / "audit.jsonl"))
    a = ap.parse_args()
    rows = [json.loads(line) for line in Path(a.audit).read_text(encoding="utf-8").splitlines() if line.strip()]
    report = running_cost(cost_per_investigation(rows), load_yaml("running_cost.yaml"))
    report["audit"] = Path(a.audit).name
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("investigations", "tokens_p50", "calls_p50",
                                             "free_tier_investigations_per_day")}), "->", OUT)


if __name__ == "__main__":
    main()
