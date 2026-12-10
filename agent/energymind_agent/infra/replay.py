"""Replay one incident from its records (report 5: "a replay trace links one incident end to end"; report Table 16).

    python -m energymind_agent.infra.replay INC-FDR-1-0001 [--data-dir data] [--json]

1. Verifies the hash chain of the audit log (an edited, inserted or reordered entry is named).
2. Rebuilds the trace of report Table 16 from the log and the LangGraph checkpoints.
3. Re-evaluates every policy decision with the policy file and compares it with the recorded decision. If the policy
   version changed since, it says so instead of comparing against another policy.
Read-only: it opens the stores, never the services.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import energymind_contracts as c

from .audit import JsonlAudit
from .clock import FakeClock
from .config import Settings
from ..case.inquiry import primary_of
from ..coordination.policy import evaluate_action, load_policy
from .store import Store


def replay(data_dir: str | Path, incident_id: str, *, policy_path: str | None = None,
           checkpoint_target: str | None = None) -> dict:
    """`checkpoint_target`: where the deployment keeps its LangGraph checkpoints (a postgresql:// DSN in Docker,
    EM_CHECKPOINT_TARGET); None = the SQLite file beside the store, as in development."""
    data = Path(data_dir)
    audit = JsonlAudit(data / "audit.jsonl", FakeClock(datetime.now().astimezone()))
    broken = audit.first_broken()
    rows = audit.read() if broken != -1 else []
    mine = [e for e in rows if e.get("incident_id") == incident_id]
    store = Store(data / "agent.db")
    policy = load_policy(policy_path)
    report = {"incident_id": incident_id, "audit_entries": len(rows), "chain_valid": broken is None,
              "first_broken_entry": broken, "trace": [], "policy_replay": [], "versions": {}}
    if not mine:
        report["error"] = "no audit entry for this incident"
        return report

    from ..engine import Engine
    from .gateway import Ports
    from ..coordination.scope import HmacScope
    clock = FakeClock(datetime.fromisoformat(mine[-1]["ts"]))
    from .checkpointing import make_checkpointer
    cp = make_checkpointer(checkpoint_target) if checkpoint_target else None
    engine = Engine(Ports(), store, clock, audit, policy, HmacScope(b"replay-read-only", clock), checkpointer=cp)
    threads = store.threads_of(incident_id)
    for thread in threads:
        st = engine.snapshot(thread)
        if not st:
            continue
        req = c.InvestigationRequest.model_validate(st["request"])
        inc = req.incident
        v = primary_of(inc)
        p = c.Proposal.model_validate(st["proposal"]) if st.get("proposal") else None
        report["versions"][thread] = {k: st.get(f"{k}_version") for k in ("policy", "workflow", "config", "reasoning")}
        t = report["trace"]
        t.append({"step": "Committed input", "record": f"window {v.window_id or '(minted)'} hash {v.content_hash or '-'}"})
        t.append({"step": "Local evidence", "record": f"model run {(v.verdict.model_run_id if v.verdict else '') or '-'}, evidence {', '.join(v.evidence_ids)}"})
        t.append({"step": "Grid context", "record": f"snapshot {st.get('topology_snapshot_id') or inc.topology_snapshot_id or '-'}, "
                                                    f"checks {[(x['check_id'], x['outcome'], x['evidence_id']) for x in st['checks_run']]}"})
        t.append({"step": "Incident", "record": f"{inc.incident_id} version {inc.incident_version}, houses {inc.node_ids}, "
                                                f"open families {sorted(c.families_of(h.kind for h in (p.hypotheses if p else []) if h.status != 'eliminated'))}"})
        if p:
            t.append({"step": "Explanation", "record": f"by {p.explanation.generator}, claim check {p.explanation.claim_check}"})
            for n, a in enumerate(p.proposed_actions, 1):
                dec = st["decisions"].get(a.action_hash)
                t.append({"step": "Proposal and policy", "record": f"{a.action} {a.action_hash[:23]}…, decision "
                                                                   f"{dec['outcome'] if dec else '-'}"})
                if dec:
                    if dec["policy_version"] != policy["version"]:
                        report["policy_replay"].append({"action": a.action, "recorded": dec["outcome"], "replayed": None,
                                                        "note": f"policy is now {policy['version']}, the decision was "
                                                                f"taken under {dec['policy_version']}: not comparable"})
                        continue
                    preq = engine._policy_request(st, req, p, a, n)
                    again = evaluate_action(preq, policy, datetime.fromisoformat(
                        next((e["ts"] for e in mine if e.get("type") == "policy_decision"
                              and e.get("action_hash") == a.action_hash), mine[-1]["ts"])))
                    report["policy_replay"].append({"action": a.action, "recorded": dec["outcome"],
                                                    "replayed": again.outcome, "same": again.outcome == dec["outcome"]})
            for h, ex in st.get("executed", {}).items():
                t.append({"step": "Approval and execution", "record": f"{h[:23]}… {ex.get('state', ex) if isinstance(ex, dict) else ex}"})
        outcomes = [e for e in mine if e.get("type") == "outcome_reviewed"]
        for o in outcomes:
            t.append({"step": "Reviewed outcome", "record": f"{o['outcome_id']}: {o['verified_cause']} ({o['source']}), "
                                                            f"candidate {o.get('candidate_id')}"})
    report["audit_types"] = sorted({e["type"] for e in mine})
    report["all_policy_decisions_reproduced"] = all(x.get("same") for x in report["policy_replay"] if x["replayed"])
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("incident_id")
    ap.add_argument("--data-dir", default=Settings().data_dir)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--checkpoint-target", default=Settings().checkpoint_target,
                    help="postgresql:// DSN of the checkpoints (default: EM_CHECKPOINT_TARGET, else the SQLite file)")
    a = ap.parse_args()
    r = replay(a.data_dir, a.incident_id, checkpoint_target=a.checkpoint_target)
    if a.json:
        print(json.dumps(r, indent=1, default=str))
        return
    print(f"incident {r['incident_id']} · audit chain {'VALID' if r['chain_valid'] else 'BROKEN at entry ' + str(r['first_broken_entry'])}")
    for row in r["trace"]:
        print(f"  {row['step']:<24} {row['record']}")
    for x in r["policy_replay"]:
        print(f"  policy replay: {x['action']:<20} recorded {x['recorded']:<7} replayed {x['replayed']}  {x.get('note', '')}")
    sys.exit(0 if r["chain_valid"] and r["all_policy_decisions_reproduced"] else 1)


if __name__ == "__main__":
    main()
