"""Run test-bench input files headless against a running layer and print the workflow (plan §4).

    .venv\\Scripts\\python scripts\\testbench_cli.py scenarios/report_demo/1_real_grid_event.json [more.json ...]
        [--url http://127.0.0.1:8000] [--approve] [--reveal]

The key is read from .stack.env (TESTBENCH_KEY) unless --key is given. Exit code 1 if any graded expectation fails.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

AGENT = Path(__file__).resolve().parents[1]


def stack_key() -> str:
    for line in (AGENT / ".stack.env").read_text(encoding="utf-8").splitlines():
        if line.startswith("TESTBENCH_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("no TESTBENCH_KEY in .stack.env: start the stack with scripts/run_stack.py")


def run_one(client: httpx.Client, path: Path, *, approve: bool, reveal: bool, timeout_s: float) -> dict:
    spec = json.loads(path.read_text(encoding="utf-8"))
    run_id = client.post("/v1/testbench/runs", json=spec).raise_for_status().json()["run_id"]
    t0 = time.time()
    while True:
        run = client.get(f"/v1/testbench/runs/{run_id}").json()
        if run["status"] not in ("queued", "running"):
            break
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"{path.name}: still {run['status']} after {timeout_s}s")
        time.sleep(1)
    if approve and run["status"] == "awaiting_approval":
        for inv in run["investigations"]:
            for h in inv["pending"]:
                client.post(f"/v1/testbench/runs/{run_id}/decision", json={
                    "kind": "decision", "run_id": run_id, "action_hash": h, "decision": "approved"})
        time.sleep(2)
        run = client.get(f"/v1/testbench/runs/{run_id}").json()
    out = {"file": path.name, "run_id": run_id, "status": run["status"], "error": run["error"],
           "seconds": round(time.time() - t0, 1), "baseline": run["baseline"], "investigations": []}
    for inv in run["investigations"]:
        p = inv["proposal"] or {}
        out["investigations"].append({
            "thread": inv["thread"], "state": inv["state"], "checks_used": inv["checks_used"], "llm_calls": inv["llm_calls"],
            "checks": [(c["check_id"], c["outcome"]) for c in inv["checks_run"]],
            "open": sorted({h["kind"] for h in inv["hypotheses"] if h["status"] == "open"}),
            "supported": sorted({h["kind"] for h in inv["hypotheses"] if h["status"] == "supported"}),
            "eliminated": sorted({h["kind"] for h in inv["hypotheses"] if h["status"] == "eliminated"}),
            "status": p.get("status"), "escalation": p.get("escalation_reason"),
            "actions": [(a["action"], a["decision"], "executed" if a["executed"] else "pending" if a["pending"] else "-")
                        for a in p.get("actions", [])],
            "explanation_by": (p.get("explanation") or {}).get("generator"),
            "explanation": (p.get("explanation") or {}).get("text", "")})
    if reveal and run["status"] != "error":
        out["reveal"] = client.post(f"/v1/testbench/runs/{run_id}/reveal").json()
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--key")
    ap.add_argument("--approve", action="store_true", help="approve every pending action (as the console operator)")
    ap.add_argument("--reveal", action="store_true", help="reveal the injected truth and grade `expect`")
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args()
    client = httpx.Client(base_url=a.url, headers={"X-API-Key": a.key or stack_key()}, timeout=60)
    failed = 0
    for f in a.files:
        res = run_one(client, Path(f), approve=a.approve, reveal=a.reveal, timeout_s=a.timeout)
        print(json.dumps(res, indent=1, ensure_ascii=False))
        grade = (res.get("reveal") or {}).get("grade") or {}
        failed += int(grade.get("passed") is False or res["status"] == "error")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
