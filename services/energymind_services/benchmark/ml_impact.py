"""The agent's impact on the ML owner's detector output, scored against their labels (sub-project 4, step 1).

1. `drive`: the detector runtime streams the verdicts of a data range into a RUNNING stack (feeder on the injected
   source, agent), event by event; every investigation is read back over HTTP with the effects the quality ledger
   applied. Nothing here opens a label.
2. `score_events` / `summarise`: only afterwards, their labels decide what was true. Per event: wrong data repairs (a
   repair applied while the truth is not a measurement problem, or on a false alarm), correct repairs, true cause
   family kept open, true cause supported, human load; the Phase 1 rule (report Table 14) on the same verdicts is the
   baseline. Scored per event: in a multi-house incident the agent investigates the most cautious house's verdict.

    python -m energymind_services.benchmark.ml_impact --from 2018-11-01T00:00 --to 2019-01-01T00:00 --limit 40
        # needs EMS_FEEDER_URL, EMS_ADMIN_KEY, EMS_AGENT_URL, EMS_DETECTOR_KEY, EMS_OPS_KEY
        # (agent/scripts/ml_impact_e2e.py starts its own stack and runs this)
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import energymind_contracts as c

from ..settings import RESULTS_DIR, ROOT, load_dataset_config
from .injected_study import CELLS, labels_path

REPAIRS = set(c.DATA_REPAIR_ACTIONS)
FAMILY = {k: c.HYPOTHESIS_FAMILY[v[0]] for k, v in CELLS.items()}          # their anomaly type -> cause family
OUT = RESULTS_DIR / "ml_impact.json"


# ---------------------------------------------------------------- the Phase 1 rule (report Table 14), the baseline
def phase1_actions(label: str, confidence: float, th: dict) -> list[str]:
    if label == "measurement_problem":
        if confidence >= th["auto_quarantine_min"]:
            return ["quarantine_channel"]
        if confidence >= th["advisory_min"]:
            return ["advisory_estimate", "flag_sample"]
        return ["flag_sample"]
    return ["flag_sample", "request_inspection"]


# ---------------------------------------------------------------- scoring (labels opened here only)
def truth_of(ev: dict, labels: pd.DataFrame, tz: str, tol: pd.Timedelta = pd.Timedelta(minutes=15)) -> str | None:
    """The most frequent labelled anomaly type of the event's houses inside the event's window (+- tol); None = a
    false alarm (no labelled row there)."""
    s, e = pd.Timestamp(ev["data_start"]) - tol, pd.Timestamp(ev["data_end"]) + tol
    t = labels["timestamp"]
    t = t.dt.tz_localize(tz) if t.dt.tz is None else t
    hit = labels[(labels["is_anomaly"] == 1) & labels["house_id"].isin(ev["nodes"]) & (t >= s) & (t < e)]
    return None if hit.empty else str(hit["anomaly_type"].value_counts().index[0])


POWER = {"p", "i", "q", "s"}


def truth_at(node: str, start, end, labels: pd.DataFrame, tz: str,
             tol: pd.Timedelta = pd.Timedelta(minutes=15)) -> str | None:
    """The most frequent labelled anomaly type of ONE house inside [start - tol, end + tol); None = nothing labelled
    there (for that house, the verdict was a false alarm)."""
    s, e = pd.Timestamp(start) - tol, pd.Timestamp(end) + tol
    t = labels["timestamp"]
    t = t.dt.tz_localize(tz) if t.dt.tz is None else t
    hit = labels[(labels["is_anomaly"] == 1) & (labels["house_id"] == node) & (t >= s) & (t < e)]
    return None if hit.empty else str(hit["anomaly_type"].value_counts().index[0])


def _relevant(hyps: list[dict], truth: str | None) -> list[dict]:
    """The agent's hypotheses that stand for the true cause, on the true cause's channels (their meter faults are
    current-transformer errors: power channels; ruling out the VOLTAGE twin is right, not a miss)."""
    if truth not in CELLS:
        return []
    kind, ch = CELLS[truth]
    chans = POWER if ch == "p" else None
    return [h for h in hyps if h["kind"] == kind and (chans is None or not h.get("channel")
                                                       or h["channel"].split("_")[0] in chans)]


def score_events(events: list[dict], labels: pd.DataFrame, tz: str, th: dict) -> dict[str, list[dict]]:
    """Phase 1: one row per house verdict, judged on that house's labels. Agent: one row per event, judged on the
    house it investigated (in a multi-house incident the agent proposes for the most cautious house's verdict)."""
    rows: dict[str, list[dict]] = {"phase1": [], "agent": []}
    for ev in events:
        for v in ev["verdicts"]:
            truth = truth_at(v["node"], v["data_start"], v["data_end"], labels, tz)
            fam = FAMILY.get(truth) if truth else None
            acts = phase1_actions(v["label"], v["confidence"], th)
            repaired = any(a in REPAIRS for a in acts)
            rows["phase1"].append({"event": ev["event"], "node": v["node"], "truth": truth, "family": fam,
                                   "false_alarm": truth is None, "labels": [v["label"]],
                                   "wrong_repair": repaired and fam != "measurement",
                                   "correct_repair": repaired and fam == "measurement",
                                   "human": "request_inspection" in acts, "family_kept": None, "cause_supported": None})
        detail = (ev.get("case") or {}).get("detail") or {}
        node = (detail.get("verdict") or {}).get("node_id") or (ev["verdicts"][0]["node"] if ev["verdicts"] else None)
        mine = next((v for v in ev["verdicts"] if v["node"] == node), None)
        start, end = (mine["data_start"], mine["data_end"]) if mine else (ev["data_start"], ev["data_end"])
        truth = truth_at(node, start, end, labels, tz) if node else None
        fam = FAMILY.get(truth) if truth else None
        res = ev.get("resource") or {}
        prop = res.get("proposal") or {}
        hyps = prop.get("hypotheses", [])
        live = {h["kind"] for h in hyps if h["status"] != "eliminated"}
        rel = _relevant(hyps, truth)
        repaired = bool(set(ev.get("applied") or []) & REPAIRS)
        rows["agent"].append({
            "event": ev["event"], "node": node, "nodes": ev["nodes"], "truth": truth, "family": fam,
            "false_alarm": truth is None, "labels": sorted({v["label"] for v in ev["verdicts"]}),
            "event_truth": truth_of(ev, labels, tz),
            "wrong_repair": repaired and fam != "measurement", "correct_repair": repaired and fam == "measurement",
            "human": bool(res.get("pending_approval_action_hashes")) or res.get("state") == "awaiting_approval",
            "family_kept": (fam in c.families_of(live)) if fam else None,
            "cause_supported": any(h["status"] == "supported" for h in rel) if truth in CELLS else None,
            "cause_ruled_out": (bool(rel) and all(h["status"] == "eliminated" for h in rel)) if truth in CELLS else None,
            "status": prop.get("status"), "state": res.get("state"), "no_proposal": not prop,
            "seconds": ev.get("seconds"), "errors": len(ev.get("errors") or []),
            # sypen: did the LLM agent conclude, or did the case fall back (no key, quota or deadline)?
            "agent_concluded": bool(prop) and not str(res.get("error") or "").startswith("agent unavailable"),
            "llm_calls": res.get("llm_calls_used"), **effort(((ev.get("case") or {}).get("trace")) or [])})
    return rows


def effort(trace: list[dict]) -> dict:
    """What one investigation spent, from its audit trace. A reply's tokens sit on its first call only, so a turn is an
    agent_turn with tokens; no turn at all means no LLM ran (unknown, not zero)."""
    turns = [e for e in trace if e.get("type") == "agent_turn" and e.get("tokens")]
    calls = [e for e in trace if e.get("type") == "tool_call"]
    checks = [e for e in calls if e.get("tool") == "run_supported_check"]
    kinds: dict[str, int] = {}
    for e in calls:
        if e.get("status", "ok") != "ok":
            kinds[e["status"]] = kinds.get(e["status"], 0) + 1
    return {"tokens": sum(e["tokens"] for e in turns) if turns else None, "turns": len(turns) or None,
            "checks": len(checks), "unsupported": sum(e.get("status") == "unsupported" for e in checks),
            "error_kinds": kinds}


def _rate(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 3) if xs else None


def summarise(rows: dict[str, list[dict]]) -> dict:
    out = {}
    for arm, rs in rows.items():
        real = [r for r in rs if not r["false_alarm"]]
        fa = [r for r in rs if r["false_alarm"]]
        by = {}
        for truth in sorted({r["truth"] for r in real}):
            g = [r for r in real if r["truth"] == truth]
            by[truth] = {"n": len(g), "wrong_repairs": sum(r["wrong_repair"] for r in g),
                         "correct_repairs": sum(r["correct_repair"] for r in g), "human": sum(r["human"] for r in g),
                         "family_kept": _rate(r["family_kept"] for r in g),
                         "cause_supported": _rate(r["cause_supported"] for r in g),
                         "cause_ruled_out": sum(bool(r.get("cause_ruled_out")) for r in g)}
        secs = [r["seconds"] for r in rs if r.get("seconds")]
        out[arm] = {
            "unit": "house verdicts the rule acted on" if arm == "phase1" else "investigated houses (one per event)",
            "events": len(rs), "events_with_a_real_anomaly": len(real), "false_alarm_events": len(fa),
            "wrong_repairs": sum(r["wrong_repair"] for r in rs),
            "wrong_repairs_on_real_events": sum(r["wrong_repair"] for r in real),
            "wrong_repairs_on_false_alarms": sum(r["wrong_repair"] for r in fa),
            "correct_repairs": sum(r["correct_repair"] for r in rs),
            "true_family_kept": _rate(r["family_kept"] for r in real),
            "true_cause_supported": _rate(r["cause_supported"] for r in real),
            "true_cause_ruled_out": sum(bool(r.get("cause_ruled_out")) for r in real),
            "human_load_real": _rate(r["human"] for r in real), "human_load_false_alarms": _rate(r["human"] for r in fa),
            "events_without_proposal": sum(bool(r.get("no_proposal")) for r in rs) if arm == "agent" else None,
            "latency_p50_s": round(float(np.percentile(secs, 50)), 1) if secs else None,
            "latency_p95_s": round(float(np.percentile(secs, 95)), 1) if secs else None,
            "by_truth": by}
        if arm == "agent":
            done = [r for r in rs if r.get("agent_concluded")]
            calls = [r["llm_calls"] for r in done if r.get("llm_calls")]
            out[arm]["agent_concluded"] = len(done)
            out[arm]["agent_unavailable"] = len(rs) - len(done)
            out[arm]["llm_calls_p50"] = float(np.percentile(calls, 50)) if calls else None
            p50 = lambda k: float(np.percentile(v, 50)) if (v := [r[k] for r in rs if r.get(k)]) else None  # noqa: E731
            checks = sum(r.get("checks", 0) for r in rs)
            kinds: dict[str, int] = {}
            for r in rs:
                for k, n in (r.get("error_kinds") or {}).items():
                    kinds[k] = kinds.get(k, 0) + n
            out[arm].update(tokens_p50=p50("tokens"), turns_p50=p50("turns"), error_kinds=kinds,
                            unsupported_share=round(sum(r.get("unsupported", 0) for r in rs) / checks, 3) if checks else None)
            if done and len(done) < len(rs):        # the same metrics on the cases the agent itself concluded
                out["agent_concluded_only"] = summarise({"agent": done})["agent"]
    return out


# ---------------------------------------------------------------- driving a running stack (no label here)
def case_trace(audit_path, incident_id: str) -> list[dict]:
    """The agent's own reasoning trace of one incident (its audit log), in order: what each piece of evidence changed."""
    p = Path(audit_path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict) and e.get("incident_id") == incident_id:
            out.append(e)
    return out



def drive(start, end, *, limit: int | None, skip: int = 0, nodes=None) -> dict:
    import httpx

    from ..detector.runtime.__main__ import http_ports
    from ..detector.runtime.open import open_runtime, runtime_config
    from ..detector.runtime.stream import StreamDriver

    rt, dcfg = runtime_config(), load_dataset_config()
    tz, step = dcfg["grid"]["timezone"], timedelta(minutes=int(dcfg["grid"]["step_minutes"]))
    plugin, source = open_runtime(rt, dcfg)
    driver = StreamDriver(plugin, source, http_ports(), rt["stream"], tz, step=step)
    reports = driver.events_mode(pd.Timestamp(start), pd.Timestamp(end), nodes, limit=limit, skip=skip)
    agent, ops = os.environ["EMS_AGENT_URL"].rstrip("/"), {"X-API-Key": os.environ.get("EMS_OPS_KEY")
                                                          or os.environ["EMS_DETECTOR_KEY"]}
    http = httpx.Client(timeout=60)
    ledger = {r["action_hash"]: r["action"] for r in http.get(f"{agent}/v1/quality", headers=ops).json()}
    events = []
    for r in reports:
        ids = list(r.get("investigations") or {})
        last = max(ids, key=lambda i: int(i.rsplit("-", 1)[-1])) if ids else None     # the newest incident version
        res = http.get(f"{agent}/v1/investigations/{last}", headers=ops).json() if last else {}
        acts = (res.get("proposal") or {}).get("proposed_actions", [])
        # the case file as the operator sees it, and the agent's reasoning trace: what the console replays
        opk = os.environ.get("EMS_OPERATOR_KEY")
        detail = http.get(f"{agent}/v1/operator/investigations/{last}", headers={"X-API-Key": opk}).json()             if last and opk else None
        trace = case_trace(os.environ.get("EMS_AGENT_AUDIT", ""), res.get("incident_id", "")) if res else []
        events.append({"event": r["event"], "nodes": r["nodes"], "data_start": r["data_start"],
                       "data_end": r["data_end"], "verdicts": r.get("verdicts", []), "investigation_id": last,
                       "resource": res, "applied": [ledger[a["action_hash"]] for a in acts if a["action_hash"] in ledger],
                       "seconds": r.get("seconds"), "errors": r.get("errors", []), "states": r.get("states", {}),
                       "case": {"detail": detail, "trace": trace}})
    return {"dataset": dcfg["name"], "from": str(start), "to": str(end), "events": events,
            "thresholds": _policy_thresholds()}


def _policy_thresholds() -> dict | None:
    """The agent's policy thresholds (report Table 14), so the Phase 1 rule uses the same lines as the agent's policy."""
    import yaml
    p = ROOT.parent / "layer" / "agent" / "configs" / "policy.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))["thresholds"] if p.exists() else None


def score(run: dict) -> dict:
    cfg = load_dataset_config()
    if (cfg.get("labels") or {}).get("kind") == "v3":
        from .v3_labels import read_v3_labels
        labels = read_v3_labels(cfg)
    else:
        labels = pd.read_parquet(labels_path(cfg), columns=["timestamp", "house_id", "is_anomaly", "anomaly_type"])
    th = run.get("thresholds") or {"auto_quarantine_min": 0.9, "advisory_min": 0.7}
    rows = score_events(run["events"], labels, cfg["grid"]["timezone"], th)
    return {"note": f"the ML owner's detector (unchanged) on {cfg['name']}; the LLM agent investigated each event; "
                    "their labels opened only to score. Per event; the Phase 1 rule (report Table 14) on the same "
                    "verdicts.",
            "dataset": run["dataset"], "from": run["from"], "to": run["to"], "summary": summarise(rows), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--to", dest="end", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--rescore", action="store_true", help="score the recorded .runs.json again; no stack needed")
    a = ap.parse_args()
    runs_file = Path(a.out).with_suffix(".runs.json")
    if a.rescore:
        run = json.loads(runs_file.read_text(encoding="utf-8"))
    else:
        run = drive(a.start, a.end, limit=a.limit, skip=a.skip)
        runs_file.write_text(json.dumps(run, indent=1, default=str), encoding="utf-8")
    rep = score(run)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rep["summary"], indent=1, default=str))


if __name__ == "__main__":
    main()
