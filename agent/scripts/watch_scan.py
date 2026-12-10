"""Scan mode of the physics watch: step the watch window by window over a mounted time range and count who opens a case.

    .venv\\Scripts\\python scripts\\watch_scan.py --from 2018-08-01T00:00:00+01:00 --to 2018-09-01T00:00:00+01:00
    .venv\\Scripts\\python scripts\\watch_scan.py --injected --events-only --from 2018-08-08T03:00:00+01:00 --to 2019-01-01T00:00:00+01:00

The scan talks to a REAL feeder/physics service over HTTP (the watch's own HttpFeederPort: `get_node_context` and
`evaluate_laws`; no physics lives here). By default it starts only that one service (scripts/run_stack.py's helpers and
secrets) and stops it at the end; `--feeder-url` uses one that is already running (same `.stack.env`). The coordinator,
store, scope and audit are built in-process on a fake clock that follows the windows, and the requests the watch emits
are only RECORDED: no investigation runs, so the scan needs neither the agent service nor the LLM (`--with-llm` is
refused) and never touches the Groq quota. What is measured is who OPENS cases, not what the agent then decides.

Time: the range is mounted on the feeder like the detector's stream does (`POST /v1/admin/mount`, data_t0 = --from,
live_t0 = now); the watch sees live time, results are reported in data time. Never run it during another benchmark.

--events-only (injected): one watch per house, ticked only on the windows around that house's labelled events (the
others are not needed to know who opens an injected incident): about 13 times fewer law calls than the contiguous scan.
Its leads are the same leads a contiguous scan would emit on those windows; it says nothing about false leads.

Clean study (no injection): physics leads per day (a lead = one house, one window with a violated law), by law, and the
incidents the coordinator opened (one per feeder event). Injected study (--injected): the ML owner's labelled events,
read through the services' own loader, matched to the leads: an injected incident (event x house) counts as opened by
physics if a lead on the same house overlaps it within +-15 minutes. `opened_model_only` needs the detector's verdicts
on the same data; this repo holds no detector output for it, so the column is null (not measured), never estimated.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from energymind_agent.infra.paths import RESULTS_DIR

AGENT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
DEFAULT_OUT = RESULTS_DIR / "watch_study.json"
DEFAULT_TZ = "Africa/Tunis"
INJECTED_CONFIG = "configs/dataset_injected.yaml"          # relative to services (the feeder's working dir)


class MemoryAudit:
    """The scan's audit: in memory. (The agent's JsonlAudit re-reads its whole file on every append: quadratic over a
    month of windows, and nothing here needs a durable trail.) Same two methods the watch and the report use."""

    def __init__(self, clock):
        self._clock, self.rows = clock, []

    def append(self, entry: dict) -> str:
        if "type" not in entry:
            raise ValueError("audit entry needs a 'type'")
        self.rows.append({**entry, "ts": self._clock.now().isoformat()})
        return str(len(self.rows))

    def read(self) -> list[dict]:
        return list(self.rows)


# ---------------------------------------------------------------------------------------------- the watch, in process
def make_watch(*, laws, node_context, grid, nodes: list[str], workdir, clock, secret: bytes,
               offset: timedelta = timedelta(0), overrides: dict | None = None):
    """The real PhysicsWatch, coordinator, store and scope; fake or HTTP ports; `on_request` only records."""
    import energymind_contracts as c  # pyright: ignore[reportMissingImports]
    from energymind_agent.coordination.coordinator import LocalIncidentCoordinator
    from energymind_agent.coordination.policy import load_policy
    from energymind_agent.infra.runtime_config import RuntimeConfig
    from energymind_agent.coordination.scope import HmacScope
    from energymind_agent.infra.store import Store
    from energymind_agent.watch import PhysicsWatch

    cfg = RuntimeConfig.load().with_values(watch={**(overrides or {}), "enabled": True, "nodes": list(nodes)})
    store = Store(Path(workdir) / "scan.db")
    scope = HmacScope(secret, clock)
    coord = LocalIncidentCoordinator(store, clock, scope, load_policy(AGENT / "configs" / "policy.yaml"),
                                     config=cfg, grid=grid)
    audit = MemoryAudit(clock)
    requests: list[c.InvestigationRequest] = []
    watch = PhysicsWatch(laws=laws, node_context=node_context, coordinator=coord, store=store, scope=scope,
                         clock=clock, audit=audit, config=cfg, on_request=requests.append)
    return SimpleNamespace(watch=watch, coord=coord, store=store, audit=audit, clock=clock, cfg=cfg,
                           requests=requests, offset=offset)


def window_ends(start: datetime, end: datetime, window_s: int) -> list[datetime]:
    """End of every whole window in [start, end), counted from `start`."""
    w, out, t = timedelta(seconds=window_s), [], start + timedelta(seconds=window_s)
    while t <= end:
        out.append(t)
        t += w
    return out


def event_window_ends(events: list[dict], start: datetime, end: datetime, window_s: int, *, step_minutes: int,
                      margin_minutes: int) -> list[datetime]:
    """The windows that overlap an event widened by the margin: all the scan needs to know who opens an injected
    incident. A window [a, b) overlaps [lo, hi) when a < hi and b > lo."""
    w, step, margin = timedelta(seconds=window_s), timedelta(minutes=step_minutes), timedelta(minutes=margin_minutes)
    ends: set[datetime] = set()
    for e in events:
        lo, hi = e["start"] - margin, e["end"] + step + margin
        k = max(0, int((lo - start) // w))
        while True:
            a, b = start + k * w, start + (k + 1) * w
            if a >= hi or b > end:
                break
            if b > lo:
                ends.add(b)
            k += 1
    return sorted(ends)


def run_scan(env, ends: list[datetime], *, progress=None) -> dict:
    """Tick the watch at every window end, the fake clock standing at the boundary. The leads come back in data time."""
    leads, windows, last_day = [], 0, None
    for end in ends:
        env.clock.advance((end - env.clock.now()).total_seconds())
        for lead in env.watch.tick(end):
            leads.append({"node": lead.node_id, "start": lead.start - env.offset, "end": lead.end - env.offset,
                          "window_end": end, "violated": list(lead.violated_laws)})
        windows += 1
        day = (end - env.offset).date()
        if progress and day != last_day:
            last_day = day
            progress(windows, len(ends), len(leads), day)
    return {"windows": windows, "leads": leads}


# ---------------------------------------------------------------------------------------------------- the numbers
def _gaps(env) -> int:
    return sum(1 for e in env.audit.read() if e["type"] == "watch_gap")


def clean_summary(run: dict, env, start: datetime, end: datetime) -> dict:
    """Leads per day over the span scanned, by law, and the incidents the coordinator opened for them."""
    days = (end - start).total_seconds() / 86400
    by_law: dict[str, int] = defaultdict(int)
    per_day: dict[str, int] = defaultdict(int)
    for lead in run["leads"]:
        per_day[lead["start"].date().isoformat()] += 1
        for law in lead["violated"]:
            by_law[law] += 1
    incidents = env.store.incidents_all()
    return {"days": days, "windows": run["windows"], "houses": len(env.cfg.watch.nodes), "leads": len(run["leads"]),
            "leads_per_day": len(run["leads"]) / days if days else None, "by_law": dict(sorted(by_law.items())),
            "incidents": len(incidents), "incidents_per_day": len(incidents) / days if days else None,
            "gaps": _gaps(env), "requests_recorded": len(env.requests), "leads_per_day_by_date": dict(sorted(per_day.items()))}


def load_detector_alarms(path, tz: str = DEFAULT_TZ) -> tuple[list[dict], tuple[datetime, datetime]]:
    """The ML owner's detector verdicts a recorded end-to-end run posted (scripts/ml_impact_e2e.py's .runs.json): one
    alarm per posted house window, and the range that run covered. Read-only."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    alarms = [{"node": v["node"], "start": datetime.fromisoformat(v["data_start"]), "end": datetime.fromisoformat(v["data_end"])}
              for ev in raw["events"] for v in ev.get("verdicts", [])]
    return alarms, (_aware(raw["from"], tz), _aware(raw["to"], tz))      # the run's own range is naive: the dataset's tz


def injected_summary(events: list[dict], leads: list[dict], *, step_minutes: int, margin_minutes: int,
                     alarms: list[dict] | None = None, alarm_range: tuple[datetime, datetime] | None = None) -> dict:
    """Per injected class: its incidents (event x house), how many a physics lead on the same house opened (the lead's
    window overlaps the event, widened by the margin, in time), how many none did. `opened_model_only` is null on this
    table: it needs the detector's verdicts. Given a recorded detector run (`alarms`, over `alarm_range`), the incidents
    inside that range are counted again in `with_detector`: opened by physics, opened only by a detector alarm on the
    same house (same overlap rule, no physics lead), or by neither."""
    step, margin = timedelta(minutes=step_minutes), timedelta(minutes=margin_minutes)
    by_node: dict[str, list[dict]] = defaultdict(list)
    for lead in leads:
        by_node[lead["node"]].append(lead)
    matched: set[int] = set()
    cls: dict[str, dict] = {}
    laws_by_class: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for e in events:
        row = cls.setdefault(e["type"], {"incidents": 0, "opened_physics": 0, "opened_model_only": None, "missed": 0})
        row["incidents"] += 1
        hits = [x for x in by_node.get(e["house"], ()) if x["end"] > e["start"] - margin and x["start"] < e["end"] + step + margin]
        if hits:
            row["opened_physics"] += 1
            for x in hits:
                matched.add(id(x))
            for law in sorted({law for x in hits for law in x["violated"]}):
                laws_by_class[e["type"]][law] += 1
        else:
            row["missed"] += 1
    for k, row in cls.items():
        row["opened_by_law"] = dict(sorted(laws_by_class[k].items()))
    total = sum(r["incidents"] for r in cls.values())
    opened = sum(r["opened_physics"] for r in cls.values())
    leads_by_law: dict[str, int] = defaultdict(int)
    for lead in leads:
        for law in lead["violated"]:
            leads_by_law[law] += 1
    with_detector = None
    if alarms is not None and alarm_range is not None:
        a_by_node: dict[str, list[dict]] = defaultdict(list)
        for x in alarms:
            a_by_node[x["node"]].append(x)
        with_detector = {}
        for e in events:
            if not (alarm_range[0] <= e["start"] < alarm_range[1]):
                continue
            lo, hi = e["start"] - margin, e["end"] + step + margin
            by_physics = any(x["end"] > lo and x["start"] < hi for x in by_node.get(e["house"], ()))
            by_model = any(x["end"] > lo and x["start"] < hi for x in a_by_node.get(e["house"], ()))
            row = with_detector.setdefault(e["type"], {"incidents": 0, "opened_physics": 0, "opened_model_only": 0,
                                                       "missed": 0, "detector_alarm": 0})
            row["incidents"] += 1
            row["detector_alarm"] += by_model
            if by_physics:
                row["opened_physics"] += 1
            elif by_model:
                row["opened_model_only"] += 1
            else:
                row["missed"] += 1
        # a run that overlaps no scanned incident says nothing: no block, not an empty one that reads as "covered"
        with_detector = ({"from": alarm_range[0].isoformat(), "to": alarm_range[1].isoformat(),
                          "by_class": dict(sorted(with_detector.items())),
                          "note": "detector verdicts of a recorded run: only the newest windows of each event were posted"}
                         if with_detector else None)
    return {"leads_by_law": dict(sorted(leads_by_law.items())), "with_detector": with_detector, "by_class": dict(sorted(cls.items())), "incidents": total, "opened_physics": opened,
            "opened_physics_share": opened / total if total else None, "leads": len(leads),
            "unmatched_leads": len(leads) - len(matched), "margin_minutes": margin_minutes,
            "opened_model_only_note": "not measured: needs the detector's verdicts on this data"}


# ---------------------------------------------------------------------------------------------------------- the CLI
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="start", required=True, help="data time (ISO; naive = --tz)")
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--tz", default=DEFAULT_TZ)
    ap.add_argument("--set-dir", default=None, help="a scenario set's directory (its measured/ tree), as stream.py mounts")
    ap.add_argument("--with-llm", action="store_true", help="refused: scan mode never investigates")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--injected", action="store_true", help="serve configs/dataset_injected.yaml and score against its labels")
    ap.add_argument("--events-only", action="store_true", help="injected: scan only the windows around labelled events")
    ap.add_argument("--nodes", default=None, help="comma-separated; default: the houses of the served dataset")
    ap.add_argument("--min-consecutive", type=int, default=None, help="default: the agent config's watch value")
    ap.add_argument("--feeder-url", default=None, help="use a running feeder (same .stack.env); default: start only the feeder")
    ap.add_argument("--margin-minutes", type=int, default=15)
    ap.add_argument("--detector-runs", default=None, help="injected: a recorded detector run (ml_impact.runs.json) to read the model's alarms from")
    ap.add_argument("--key", default=None, help="name of the block written to --out (default: clean, or injected)")
    return ap.parse_args(argv)


def _aware(text: str, tz: str) -> datetime:
    t = datetime.fromisoformat(text)
    return t if t.tzinfo else t.replace(tzinfo=ZoneInfo(tz))


def _run_stack():
    sys.path.insert(0, str(SCRIPTS))
    import run_stack
    return run_stack


_TRUTH = ("import json, pandas as pd; from energymind_services.settings import load_dataset_config; "
          "from energymind_services.benchmark import injected_study as s; cfg = load_dataset_config(); tz = cfg['grid']['timezone']; "
          "labels = pd.read_parquet(s.labels_path(cfg), columns=['timestamp','house_id','is_anomaly','anomaly_type','event_id']); "
          "ev = s.events(labels, tz, pd.Timestamp('2000-01-01', tz=tz)); "
          "all_types = sorted(labels[labels.is_anomaly == 1].anomaly_type.unique()); "
          "print(json.dumps({'events': [{'type': e['type'], 'house': e['house_id'], 'start': e['start'].isoformat(), "
          "'end': e['end'].isoformat()} for e in ev], 'dropped_types': [t for t in all_types if t not in s.CELLS]}))")


def injected_truth(start: datetime, end: datetime) -> tuple[list[dict], list[str]]:
    """The injected events overlapping [start, end), read by the services' own loader (benchmark.injected_study): labels
    are opened HERE, for scoring, never by the feeder or the watch."""
    rs = _run_stack()
    out = subprocess.run([str(rs.SPY), "-c", _TRUTH], cwd=rs.SERVICES, env={**os.environ}, capture_output=True,
                         text=True, timeout=300)
    if out.returncode != 0:
        raise SystemExit(f"cannot read the injected labels: {out.stderr.strip()[-400:]}")
    raw = json.loads(out.stdout.strip().splitlines()[-1])
    evs = [{**e, "start": datetime.fromisoformat(e["start"]), "end": datetime.fromisoformat(e["end"])} for e in raw["events"]]
    return [e for e in evs if e["end"] >= start and e["start"] < end], raw["dropped_types"]


def _write(path: Path, key: str, block: dict) -> None:
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc[key] = block
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, default=str, sort_keys=True), encoding="utf-8")


def scan_range(build, nodes, events, start, end, offset, *, workdir, events_only, margin_minutes, progress=None,
               log=lambda m: None, contiguous_env=None):
    """(run, env): the scan of [start, end). Contiguous: one watch over every house at every window. Events only: one
    watch per house, ticked only on the windows around that house's labelled events; `env` then answers `audit` and
    `store` over all of those watches. `build(nodes, workdir)` makes a watch (make_watch)."""
    base = contiguous_env or build(nodes, workdir)
    window_s = base.cfg.watch.window_s
    if not events_only:
        return run_scan(base, [e + offset for e in window_ends(start, end, window_s)], progress=progress), base
    run, envs = {"windows": 0, "leads": []}, []
    for house in nodes:
        mine = [e for e in events if e["house"] == house]
        hours = [x + offset for x in event_window_ends(mine, start, end, window_s, step_minutes=window_s // 60,
                                                       margin_minutes=margin_minutes)]
        if not hours:
            continue
        (Path(workdir) / house).mkdir(exist_ok=True)
        envs.append(build([house], Path(workdir) / house))
        part = run_scan(envs[-1], hours)
        run["windows"] += part["windows"]
        run["leads"] += part["leads"]
        log(f"{house}: {len(mine)} events, {part['windows']} windows, {len(part['leads'])} leads")
    merged = SimpleNamespace(audit=SimpleNamespace(read=lambda: [r for e in envs for r in e.audit.read()]),
                             store=SimpleNamespace(incidents_all=lambda: [i for e in envs for i in e.store.incidents_all()]))
    return run, merged


def build_block(a, run, result_env, watch_env, events, dropped, start, end, *, wall_seconds, alarms=None,
                alarm_range=None) -> tuple[str, dict]:
    """The block written to the output file, and its key."""
    window_s = watch_env.cfg.watch.window_s
    meta = {"from": start.isoformat(), "to": end.isoformat(), "nodes": list(watch_env.cfg.watch.nodes), "window_s": window_s,
            "min_consecutive": watch_env.cfg.watch.min_consecutive, "agent_config": watch_env.cfg.name,
            "dataset": "injected" if a.injected else "clean", "set_dir": a.set_dir, "llm": False,
            "scan": "events_only" if a.events_only else "contiguous", "wall_seconds": wall_seconds}
    if not a.injected:
        return a.key or "clean", {**meta, **clean_summary(run, result_env, start, end)}
    block = {**meta, **injected_summary(events, run["leads"], step_minutes=window_s // 60, margin_minutes=a.margin_minutes,
                                        alarms=alarms, alarm_range=alarm_range),
             "dropped_label_types": dropped, "windows": run["windows"], "gaps": _gaps(result_env),
             "incidents_coordinator": len(result_env.store.incidents_all())}
    if not a.events_only:                       # a contiguous injected scan also says how many leads fall outside every event
        days = (end - start).total_seconds() / 86400
        block.update({"days": days, "leads_per_day": len(run["leads"]) / days})
    return a.key or "injected", {"by_class": block.pop("by_class"), **block}


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.with_llm:
        raise SystemExit("--with-llm is refused: scan mode records the requests the watch emits and never investigates "
                         "(no LLM, no agent service); run the agent stack with EM_WATCH_ENABLED=1 for that")
    import httpx
    from energymind_agent.adapters.http import HttpFeederPort
    from energymind_agent.infra.clock import FakeClock

    start, end = _aware(a.start, a.tz), _aware(a.end, a.tz)
    if end <= start:
        raise SystemExit("--to must be after --from")
    if a.injected:
        os.environ["EM_STACK_DATASET_CONFIG"] = INJECTED_CONFIG
    rs = _run_stack()
    nodes = a.nodes.split(",") if a.nodes else rs.house_ids()
    secrets, ports = rs.secrets_file(), rs.ports()
    procs, tmp = [], tempfile.TemporaryDirectory(prefix="watch_scan_")
    try:
        url = a.feeder_url
        if url is None:
            env = rs.env_for(secrets, ports, Path(tmp.name))["feeder"]
            for k in ("EMS_DATA_ROOT", "EMS_MEASURED_PATH"):      # env_for hands the services a clean EMS_* environment
                if os.environ.get(k):
                    env[k] = os.environ[k]
            out = subprocess.DEVNULL
            procs.append(subprocess.Popen([str(rs.SPY), "-m", "uvicorn", "energymind_services.feeder.app:app", "--port",
                                           str(ports["feeder"]), "--log-level", "warning"], cwd=rs.SERVICES, env=env,
                                          stdout=out, stderr=out))
            url = f"http://127.0.0.1:{ports['feeder']}"
        rs.wait(f"{url}/healthz", "feeder")
        live0 = datetime.now(timezone.utc).replace(microsecond=0)
        mount = httpx.post(f"{url}/v1/admin/mount", headers={"X-API-Key": secrets["ADMIN_KEY"]}, timeout=120, json={
            "set_dir": a.set_dir, "mount_id": f"watch-scan-{int(live0.timestamp())}", "data_t0": start.isoformat(),
            "live_t0": live0.isoformat()})
        mount.raise_for_status()
        offset = live0 - start
        port = HttpFeederPort(url, timeout_s=120)
        # each fake clock starts at the real now and only moves forward: the feeder checks scope expiry on the wall clock
        overrides = {"min_consecutive": a.min_consecutive} if a.min_consecutive else {}

        def build(house_nodes, workdir):
            return make_watch(laws=port, node_context=port, grid=port, nodes=house_nodes, workdir=workdir,
                              clock=FakeClock(live0), secret=secrets["SCOPE_SECRET"].encode(), offset=offset,
                              overrides=overrides)

        watch_env = build(nodes, tmp.name)
        t0 = time.time()

        def progress(done, total, leads, day):
            print(f"[{time.time() - t0:7.0f}s] {day}  windows {done}/{total}  leads {leads}", flush=True)

        events, dropped = (injected_truth(start, end) if a.injected else ([], []))
        run, result_env = scan_range(build, nodes, events, start, end, offset, workdir=tmp.name, events_only=a.events_only,
                                     margin_minutes=a.margin_minutes, progress=progress, log=lambda m: print(
                                         f"[{time.time() - t0:7.0f}s] {m}", flush=True), contiguous_env=watch_env)
        alarms, arange = (load_detector_alarms(a.detector_runs) if a.detector_runs else (None, None))
        key, block = build_block(a, run, result_env, watch_env, events, dropped, start, end,
                                 wall_seconds=round(time.time() - t0, 1), alarms=alarms, alarm_range=arange)
        _write(Path(a.out), key, block)
        print(json.dumps({k: v for k, v in block.items() if k != "leads_per_day_by_date"}, indent=1, default=str))
    finally:
        if procs:
            rs.stop(procs)
        tmp.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
