"""End to end with the ML owner's detector: their model scores their rows, the bridge sends the verdicts and the
SHAP/LIME artifacts, the agent investigates on the measurements the model saw. Runs its OWN stack (no Docker) on
separate ports and a throw-away state directory, so a stack already running is never touched.

    .venv\\Scripts\\python scripts\\ml_handover_e2e.py [--features <csv|parquet>] [--limit 4] [--explain shap,lime] [--llm]

Without --llm the agent runs with rules and templates only (no provider quota is spent). Exit code 0 = every event sent
ended in a proposal.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("EM_STACK_BASE_PORT", "9200")
os.environ.setdefault("EM_STACK_AGENT_PORT", "9200")

import run_stack  # noqa: E402

DETECTOR = run_stack.ROOT / "detector" / "legacy_lgbm"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", default=str(DETECTOR / "examples" / "sample_inputs.csv"))
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--explain", default="shap,lime")
    ap.add_argument("--llm", action="store_true", help="let the agent call the LLM (spends provider quota)")
    ap.add_argument("--json", default=None, help="also write the full result here")
    a = ap.parse_args()
    if not a.llm:
        os.environ["EM_LLM_ENABLED"], os.environ["EM_LLM_REQUIRED"] = "false", "false"

    state = Path(tempfile.mkdtemp(prefix="em-ml-e2e-"))
    procs, s, p = run_stack.start(state, quiet=True)
    agent, ops = f"http://127.0.0.1:{p['agent']}", {"X-API-Key": s["OPS_KEY"]}
    try:
        env = {**os.environ, "EMS_FEEDER_URL": f"http://127.0.0.1:{p['feeder']}", "EMS_ADMIN_KEY": s["ADMIN_KEY"],
               "EMS_AGENT_URL": agent, "EMS_DETECTOR_KEY": s["DETECTOR_KEY"], "EMS_STATE_DIR": str(state / "bridge"),
               "PYTHONWARNINGS": "ignore"}
        results = []
        audit = state / "agent" / "audit.jsonl"       # written by the agent on its first entry
        # one event at a time: each one mounts its own measured view, and the next mount would replace it mid-run
        for k in range(a.limit):
            run = subprocess.run([str(run_stack.SPY), "-m", "energymind_services.detector.handover", "--features",
                                  a.features, "--skip", str(k), "--limit", "1", "--explain", a.explain],
                                 cwd=run_stack.SERVICES, env=env, capture_output=True, text=True)
            if run.returncode != 0:
                print(run.stderr[-1500:] or run.stdout[-1500:])
                return 1
            sent = json.loads(run.stdout[run.stdout.index("["):])
            if not sent:
                break
            ev = sent[0]
            res, t0 = None, time.time()
            while time.time() - t0 < 240:
                res = httpx.get(f"{agent}/v1/investigations/{ev['investigation_id']}", headers=ops, timeout=30).json()
                if res.get("proposal") or res.get("state") in ("failed", "rejected_input", "closed"):
                    break
                time.sleep(1)
            prop = res.get("proposal") or {}
            lines = audit.read_text(encoding="utf-8").splitlines() if audit.exists() else []
            events = [json.loads(x) for x in lines if x.strip()]
            events = [e for e in events if e.get("incident_id") == ev["incident_id"]]
            laws = next((e for e in events if e.get("type") == "law_screen"), {})
            hyps = prop.get("hypotheses", [])
            results.append({
                **ev, "state": res.get("state"), "seconds": round(time.time() - t0, 1),
                "causes": {st: sorted({h["kind"] for h in hyps if h["status"] == st})
                           for st in ("supported", "open", "eliminated")},
                "laws": {k: v for k, v in laws.items() if k[:1] == "L"},
                "checks": [(x["check_id"], x["outcome"]) for x in prop.get("checks_run", [])],
                "actions": [x["action"] for x in prop.get("proposed_actions", [])],
                "status": prop.get("status"), "missing": prop.get("missing", [])[:8],
                "attribution_in_explanation": "SHAP" in json.dumps(prop).upper() or "LIME" in json.dumps(prop).upper()})
        for r in results:
            print(f"\n== {r['node']} {r['data_end']}  detector: {r['label']}  -> {r['state']} in {r['seconds']} s"
                  f"\n   laws      : {r['laws'] or 'none evaluable'}"
                  f"\n   checks    : {r['checks']}"
                  f"\n   supported : {r['causes']['supported']}"
                  f"\n   ruled out : {r['causes']['eliminated']}"
                  f"\n   open      : {len(r['causes']['open'])} cause(s)"
                  f"\n   actions   : {r['actions']}  (proposal: {r['status']})"
                  f"\n   SHAP/LIME : {r['artifacts']} sent, shown in the explanation: {r['attribution_in_explanation']}")
        if a.json:
            Path(a.json).write_text(json.dumps(results, indent=1), encoding="utf-8")
        ok = bool(results) and all(r["status"] for r in results)
        print(f"\nML HAND-OVER END TO END: {'GREEN' if ok else 'RED'} ({len(results)} event(s))")
        return 0 if ok else 1
    finally:
        run_stack.stop(procs)


if __name__ == "__main__":
    raise SystemExit(main())
