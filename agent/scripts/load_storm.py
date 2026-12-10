"""Load test (batch 2, D6): a burst of verdicts at once against a running agent. Every verdict must end with a proposal
before its deadline, and no action may execute twice.

    .venv\\Scripts\\python scripts\\load_storm.py --n 40 --agent-url http://127.0.0.1:8000

Keys from the environment (EM_DETECTOR_API_KEY, EM_OPS_API_KEY). Each verdict gets its own one-hour window in the past, so
the burst is N separate incidents, not one merged incident. Run it with the LLM switched off (EM_LLM_ENABLED=false) so
it never spends the provider's quota. Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import httpx

import energymind_contracts as c

ACTIVE = ("evidence_received", "investigating", "retrieving", "proposing", "policy_evaluated")


def _verdict(i: int, node: str, now: datetime) -> dict:
    # two hours apart: well beyond the coordinator's grouping margin, so the burst is N incidents, not one merged one
    end = (now - timedelta(hours=2 + 2 * i)).replace(minute=0, second=0, microsecond=0)
    conf = 0.45
    v = c.VerdictV1(incident_id=f"STORM-{i}", node_id=node, start=end - timedelta(minutes=45), end=end,
                    probs=[(1 - conf) / 2, conf, (1 - conf) / 2], label="unresolved", confidence=conf, channels=["v"],
                    model_version="load-storm", model_run_id=f"STORM-{i}", hypotheses=["sensor_bias:v", "grid_voltage_event"])
    return {"verdict": v.model_dump(mode="json")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--agent-url", default=os.environ.get("EM_AGENT_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--nodes", default="house_01,house_04,house_07,house_10,house_12")
    ap.add_argument("--deadline-s", type=float, default=180)
    a = ap.parse_args()
    det, ops = {"X-API-Key": os.environ["EM_DETECTOR_API_KEY"]}, {"X-API-Key": os.environ["EM_OPS_API_KEY"]}
    nodes, now, http = a.nodes.split(","), datetime.now(timezone.utc), httpx.Client(timeout=60)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as pool:                 # the burst: all verdicts at once
        posted = list(pool.map(lambda i: http.post(f"{a.agent_url}/v1/verdicts", json=_verdict(i, nodes[i % len(nodes)], now),
                                                   headers=det), range(a.n)))
    accepted = [r.json()["investigation_id"] for r in posted if r.status_code == 202]
    refused = Counter(r.status_code for r in posted if r.status_code != 202)
    # verdicts that still merge into one incident make new incident versions: an incident is judged by its LATEST
    # version (earlier ones are superseded by design and never propose)
    latest: dict[str, str] = {}
    for inv in accepted:
        inc, ver = inv.rsplit("-", 1)
        if inc not in latest or int(ver) > int(latest[inc].rsplit("-", 1)[1]):
            latest[inc] = inv
    accepted = list(latest.values())
    done, slowest = {}, 0.0
    while len(done) < len(accepted) and time.time() - t0 < a.deadline_s + 60:
        for inv in accepted:
            if inv in done:
                continue
            res = http.get(f"{a.agent_url}/v1/investigations/{inv}", headers=ops).json()
            if res.get("state") == "superseded":          # a later verdict joined this incident: follow its new version
                inc, ver = inv.rsplit("-", 1)
                accepted[accepted.index(inv)] = f"{inc}-{int(ver) + 1}"
                continue
            if res.get("proposal") and res["state"] not in ACTIVE:
                done[inv] = time.time() - t0
                slowest = max(slowest, done[inv])
        time.sleep(1)
    effects = http.get(f"{a.agent_url}/v1/quality", headers=ops).json()
    hashes = Counter(e.get("action_hash") for e in (effects if isinstance(effects, list) else effects.get("effects", [])))
    twice = [h for h, k in hashes.items() if h and k > 1]
    ok = not refused and len(done) == len(accepted) and slowest <= a.deadline_s and not twice
    print(f"posted {a.n}: refused {dict(refused) or 0}; incidents {len(accepted)}")
    print(f"proposals {len(done)}/{len(accepted)}; slowest {slowest:.1f} s (deadline {a.deadline_s:.0f} s)")
    print(f"actions executed twice: {len(twice)}")
    print("LOAD STORM:", "GREEN" if ok else "RED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
