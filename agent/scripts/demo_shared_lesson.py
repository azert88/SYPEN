"""Report 8.4 / 9 end to end on the running layer: one house teaches another, through humans only.

    .venv\\Scripts\\python scripts\\demo_shared_lesson.py [--first scenarios/report_demo/2_isolated_meter_bias.json]
        [--second-house house_07] [--inspector-finds sensor_bias]

1. The first scenario runs on the real path (dataset, power flow, checks, detector, policy, LLM). Pending actions are
   approved as the console operator would.
2. An inspector reports what they found: `--inspector-finds` is THEIR input (a human finding, source="inspection"),
   it is not taken from the injected truth. The script prints both afterwards so you see whether they agree.
3. The agent curates the reviewed outcome into a reduced case card (no house id, no timestamp) and submits it.
4. A reviewer approves the card in the case library (reviewer key).
5. The SAME physical situation is injected at another house. Its investigation retrieves the card as a hint: it shows
   in `retrieved_case_ids` and in the explanation, and it never counts as evidence or rules a cause out.

Nothing here decides an outcome: each step is a real service call and the printed result is what came back.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT / "scripts"))
from testbench_cli import run_one  # noqa: E402


def env() -> dict[str, str]:
    out = {}
    for line in (AGENT / ".stack.env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def show(title: str, res: dict) -> None:
    print(f"\n=== {title}: run {res['run_id']} -> {res['status']} ({res['seconds']} s)")
    for inv in res["investigations"]:
        print(f"  {inv['thread']}: {inv['status']} / escalation {inv['escalation']}")
        print(f"    checks     {inv['checks']}")
        print(f"    open       {inv['open']}   supported {inv['supported']}   eliminated {inv['eliminated']}")
        print(f"    actions    {inv['actions']}")
        print(f"    text ({inv['explanation_by']}): {inv['explanation'][:400]}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--cases-url", default="http://127.0.0.1:8102")
    ap.add_argument("--first", default=str(AGENT / "scenarios" / "report_demo" / "2_isolated_meter_bias.json"))
    ap.add_argument("--second-house", default="house_07")
    ap.add_argument("--inspector-finds", required=False, default="sensor_bias",
                    help="the cause the field inspector reports (a HypothesisKind): a human input")
    ap.add_argument("--timeout", type=float, default=600)
    a = ap.parse_args()
    keys = env()
    bench = httpx.Client(base_url=a.url, headers={"X-API-Key": keys["TESTBENCH_KEY"]}, timeout=60)
    ops = httpx.Client(base_url=a.url, headers={"X-API-Key": keys["OPS_KEY"]}, timeout=60)
    approvals = httpx.Client(base_url=a.url, headers={"X-API-Key": keys["APPROVALS_KEY"]}, timeout=60)
    reviewer = httpx.Client(base_url=a.cases_url, headers={"X-API-Key": keys["REVIEWER_KEY"]}, timeout=60)

    first_path = Path(a.first)
    first = run_one(bench, first_path, approve=True, reveal=False, timeout_s=a.timeout)
    show("1. first house", first)
    if not first["investigations"]:
        print("the first scenario opened no investigation (the detector saw nothing): nothing to learn from")
        return 1
    inv_id = first["investigations"][0]["thread"]
    resource = ops.get(f"/v1/investigations/{inv_id}").raise_for_status().json()
    prop = resource["proposal"]

    outcome = {"outcome_id": "OUT-" + uuid.uuid4().hex[:10], "incident_id": prop["incident_id"],
               "incident_version": prop["incident_version"], "verified_cause": a.inspector_finds,
               "evidence_ids": prop["evidence_ids"][:5], "reviewer_id": "inspector-demo", "source": "inspection",
               "decided_at": datetime.now(timezone.utc).isoformat()}
    r = approvals.post(f"/v1/investigations/{inv_id}/outcome", json=outcome)
    print(f"\n=== 2-3. inspector reports '{a.inspector_finds}' -> curation: HTTP {r.status_code}")
    if r.status_code != 200:
        print("   ", r.text[:400])
        return 1
    body = r.json()
    cand = body["candidate"]
    print("   card (what leaves the house):", json.dumps({k: cand[k] for k in ("candidate_id", "equipment_class",
          "verified_cause", "supported_checks", "proposed_scope", "signature")}, ensure_ascii=False))
    print("   library:", body["library"])

    pending = reviewer.get("/v1/cases/candidates").raise_for_status().json()
    mine = [x for x in pending if x.get("candidate_id") == cand["candidate_id"]]
    if not mine:
        print("   the candidate is not pending in the library:", body["library"])
        return 1
    # the reviewer decides the sharing scope; here they accept the scope the card proposes
    rv = reviewer.post(f"/v1/cases/candidates/{cand['candidate_id']}/review",
                       json={"decision": "approve", "scope": cand["proposed_scope"],
                             "reason": "inspection report attached"})
    if rv.status_code != 200:
        print("\n=== 4. reviewer refused by the library:", rv.text[:300])
        return 1
    print(f"\n=== 4. reviewer approves (scope {cand['proposed_scope']}) -> case",
          (rv.json()["case_reference"] or {}).get("case_id"))

    spec = json.loads(first_path.read_text(encoding="utf-8"))
    spec["house"] = a.second_house
    second_path = Path(AGENT / "data" / "demo_second_house.json")
    second_path.parent.mkdir(parents=True, exist_ok=True)
    second_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    second = run_one(bench, second_path, approve=False, reveal=True, timeout_s=a.timeout)
    show(f"5. same situation at {a.second_house}", second)
    for inv in second["investigations"]:
        res = ops.get(f"/v1/investigations/{inv['thread']}").json()
        print(f"    retrieved cases: {(res.get('proposal') or {}).get('retrieved_case_ids')}")
    truth = (bench.post(f"/v1/testbench/runs/{first['run_id']}/reveal").json().get("truth") or {})
    print("\n=== truth of the first house (revealed only now):",
          [(i.get("family"), i.get("subtype")) for i in truth.get("incidents", [])],
          f"| inspector said: {a.inspector_finds}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
