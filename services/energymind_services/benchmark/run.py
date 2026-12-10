"""End-to-end benchmark on the published dataset (FINISH_PLAN Task 16; report Phase 2 roadmap item 3).

    python -m energymind_services.benchmark.run --days 7 --arms none,rules,rules+llm --seed 31

1. A physically consistent scenario set on a stretch of the TEST part of the year (labels written apart).
2. The reference detector scans every house of it, as it would in operation: real verdicts, false alarms included.
3. Verdicts that overlap in time form one event; each event is mounted on the feeder stand-in as its own world and
   its verdicts are POSTed to the agent over HTTP, exactly as the detection teammate will.
4. The agent's results are read back over HTTP. Only after every run does `score.py` open the labels.
Arms: none = the Phase 1 rule on the verdict alone; rules = an agent with the LLM off; rules+llm = the main agent.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from ..data.feeder_data import FeederData
from ..data.scenario_view import load_measured
from ..data.timeline import ReplayTimeline
from ..detector.infer import LABELS, Detector
from ..settings import RESULTS_DIR, ROOT, load_dataset_config, load_yaml
from .scenarios import Generator, write_set

AGENT = ROOT.parent / "layer" / "agent"
WORK = ROOT / "data" / "work" / "benchmark"


def runs_path(seed: int, days: int, level: str = "full") -> Path:
    return WORK / f"runs-{seed}-{days}d{'' if level == 'full' else '-ctx-' + level}.json"


def result_path(level: str = "full") -> Path:
    return RESULTS_DIR / f"agent_eval_real{'' if level == 'full' else '_ctx-' + level}.json"


def stack_env() -> dict[str, str]:
    out = {}
    for line in (AGENT / ".stack.env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def build_set(seed: int, days: int) -> Path:
    out = WORK / f"set-{seed}-{days}d"
    if (out / "measured" / "manifest.json").exists():
        return out
    ds = load_dataset_config()
    data = FeederData.load(ds)
    gen = Generator(data, load_yaml("scenarios.yaml"))
    idx = data.frame(data.nodes[0]).index
    start = idx[int(len(idx) * 0.75) + 8]
    incs = gen.plan(seed, start=start - timedelta(days=gen.cfg["history_days"]), end=start + timedelta(days=days))
    applied, kept = gen.generate(incs)
    write_set(out, applied, kept, {"seed": seed, "days": days, "start": start.isoformat(), "purpose": "benchmark"})
    return out


def detector_events(set_dir: Path, *, merge_minutes: int) -> list[dict]:
    """Alerts of the detector on every house, grouped into events (verdicts overlapping in time)."""
    ds = load_dataset_config()
    clean = FeederData.load(ds)
    view = load_measured(clean, set_dir)
    det = Detector()
    meta = json.loads((set_dir / "measured" / "manifest.json").read_text(encoding="utf-8"))
    start = pd.Timestamp(meta["start"])
    end = start + timedelta(days=meta["days"])
    step = timedelta(minutes=ds["grid"]["step_minutes"])
    alerts = []
    for node in view.nodes:
        probs = det.scan(view, node, start, end)
        labels = np.array([det.label_of(p)[0] for p in probs.to_numpy()])
        flagged = np.flatnonzero(labels != "normal")
        # one verdict per contiguous alert segment, issued at its last step
        seg_end = [k for i, k in enumerate(flagged) if i + 1 == len(flagged) or flagged[i + 1] - k > 1]
        for k in seg_end:
            alerts.append({"node": node, "at": probs.index[k]})
    alerts.sort(key=lambda a: a["at"])
    events, cur = [], None
    for a in alerts:
        if cur and a["at"] - cur["last"] <= timedelta(minutes=merge_minutes):
            cur["alerts"].append(a)
            cur["last"] = a["at"]
        else:
            cur = {"first": a["at"], "last": a["at"], "alerts": [a]}
            events.append(cur)
    return [{"event": i, "first": e["first"].isoformat(), "last": e["last"].isoformat(),
             "nodes": [a["node"] for a in e["alerts"]], "at": [a["at"].isoformat() for a in e["alerts"]]}
            for i, e in enumerate(events)], view, det, step


def phase1(label: str, conf: float, th: dict) -> str:
    if label == "normal":
        return "none"
    if label in ("unresolved", "physical_event") or conf < th["abstain_below"]:
        return "request_inspection"
    if conf >= th["auto_quarantine_min"]:
        return "quarantine_channel"
    return "advisory_estimate" if conf >= th["advisory_min"] else "flag_sample"


def run(seed: int, days: int, arms: list[str], max_events: int | None, context_level: str = "full") -> dict:
    env = stack_env()
    set_dir = build_set(seed, days)
    events, view, det, step = detector_events(set_dir, merge_minutes=15)
    if max_events:
        events = events[:max_events]
    feeder = "http://127.0.0.1:8101"
    agents = {"rules+llm": "http://127.0.0.1:8000", "rules": "http://127.0.0.1:8001"}
    import yaml
    th = yaml.safe_load((AGENT / "configs" / "policy.yaml").read_text(encoding="utf-8"))["thresholds"]
    http = httpx.Client(timeout=120)
    results = []
    t_all = time.time()
    for ev in events:
        mount_id = f"B{seed}-{ev['event']:04d}"
        last = pd.Timestamp(ev["last"]) + step
        live = datetime.now(timezone.utc).replace(microsecond=0)
        tl = ReplayTimeline(last.to_pydatetime(), live)
        http.post(f"{feeder}/v1/admin/mount", headers={"X-API-Key": env["ADMIN_KEY"]}, json={
            "set_dir": str(set_dir), "mount_id": mount_id, "data_t0": tl.data_t0.isoformat(),
            "live_t0": tl.live_t0.isoformat(), "context_level": context_level}).raise_for_status()
        verdicts = [det.verdict(view, n, pd.Timestamp(a), timeline=tl).model_dump(mode="json")
                    for n, a in zip(ev["nodes"], ev["at"])]
        row = {"event": ev["event"], "mount": mount_id, "first": ev["first"], "last": ev["last"], "nodes": ev["nodes"],
               "verdicts": [{"node": v["node_id"], "label": v["label"], "confidence": v["confidence"],
                             "channels": v["channels"]} for v in verdicts], "arms": {}}
        if "none" in arms:
            row["arms"]["none"] = {"actions": [phase1(v["label"], v["confidence"], th) for v in verdicts]}
        for arm in [a for a in arms if a in agents]:
            base = agents[arm]
            t0 = time.time()
            threads, refused = [], []
            for v in verdicts:
                try:
                    r = http.post(f"{base}/v1/verdicts", headers={"X-API-Key": env["DETECTOR_KEY"]},
                                  json={"verdict": v, "source_tz": "UTC"})
                except httpx.TransportError as exc:
                    raise SystemExit(f"agent {arm} at {base} is not reachable ({type(exc).__name__}): start the stack "
                                     "with EM_STACK_RULES_AGENT=1") from None
                if r.status_code == 202 or (r.status_code == 200 and r.json().get("absorbed")):
                    threads.append(r.json()["investigation_id"])       # absorbed: the investigation that holds it
                elif r.status_code != 200:            # 200 = a normal verdict: no incident
                    refused.append({"status": r.status_code, "body": r.text[:300]})
            last_thread = threads[-1] if threads else None
            res = None
            while last_thread:
                res = http.get(f"{base}/v1/investigations/{last_thread}", headers={"X-API-Key": env["OPS_KEY"]}).json()
                if res.get("state") not in ("evidence_received", "investigating", "retrieving", "proposing",
                                            "policy_evaluated"):
                    break
                if time.time() - t0 > 600:
                    break
                time.sleep(1)
            row["arms"][arm] = {"seconds": round(time.time() - t0, 2), "resource": res, "threads": threads,
                                "refused": refused}
        results.append(row)
        print(f"event {ev['event']} {mount_id} {len(verdicts)} verdict(s): "
              + ", ".join(f"{k}={(v.get('resource') or {}).get('state', v.get('actions'))}" for k, v in row["arms"].items()),
              flush=True)
    out = {"seed": seed, "days": days, "context_level": context_level,
           "set": str(set_dir.relative_to(ROOT)), "detector": det.version,
           "arms": arms, "events": results, "wall_seconds": round(time.time() - t_all, 1),
           "run_at": datetime.now(timezone.utc).isoformat()}
    WORK.mkdir(parents=True, exist_ok=True)
    path = runs_path(seed, days, context_level)
    path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--arms", default="none,rules,rules+llm")
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--context-level", default="full", help="configs/context_levels.yaml: full, partial, identity, absent")
    a = ap.parse_args()
    out = run(a.seed, a.days, a.arms.split(","), a.max_events, a.context_level)
    print(f"{len(out['events'])} events in {out['wall_seconds']} s; now score with "
          f"python -m energymind_services.benchmark.score --seed {a.seed} --days {a.days} --context-level {a.context_level}")


if __name__ == "__main__":
    main()
