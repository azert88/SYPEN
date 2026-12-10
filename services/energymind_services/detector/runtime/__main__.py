"""Run the ML owner's detector over a time range and stream it to the agent (spec 4.2).

    python -m energymind_services.detector.runtime --from 2018-11-01T00:00 --to 2018-11-03T00:00 --limit 2
    python -m energymind_services.detector.runtime --from ... --to ... --dry-run out/     # files only, no network
    python -m energymind_services.detector.runtime --from ... --to ... --mode realtime     # paced on the live clock

Needs EMS_FEEDER_URL, EMS_ADMIN_KEY, EMS_AGENT_URL, EMS_DETECTOR_KEY (EMS_OPS_KEY reads investigations; default: the
detector key). The dataset config (EMS_DATASET_CONFIG) gives the timezone and the step; configs/detector_runtime.yaml
gives the plugin, the feature source and the stream settings.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from ...settings import load_dataset_config
from .open import open_runtime, runtime_config
from .stream import Ports, StreamDriver

NEEDED = ("EMS_FEEDER_URL", "EMS_ADMIN_KEY", "EMS_AGENT_URL", "EMS_DETECTOR_KEY")


class VirtualClock:
    """A dry run never waits: sleeping only moves this clock."""

    def __init__(self):
        self.t = datetime.now(timezone.utc).replace(microsecond=0)

    def now(self) -> datetime:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += timedelta(seconds=s)


def http_ports() -> Ports:
    import httpx
    http = httpx.Client(timeout=120)
    feeder, agent = os.environ["EMS_FEEDER_URL"].rstrip("/"), os.environ["EMS_AGENT_URL"].rstrip("/")
    det, ops = os.environ["EMS_DETECTOR_KEY"], os.environ.get("EMS_OPS_KEY") or os.environ["EMS_DETECTOR_KEY"]

    def call(method: str, url: str, key: str, body: dict | None = None) -> dict:
        r = http.request(method, url, json=body, headers={"X-API-Key": key})
        if r.status_code >= 300:
            raise RuntimeError(f"{url} answered {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else {}

    return Ports(mount=lambda b: call("POST", f"{feeder}/v1/admin/mount", os.environ["EMS_ADMIN_KEY"], b),
                 post_verdict=lambda b: call("POST", f"{agent}/v1/verdicts", det, b),
                 post_artifact=lambda b: call("POST", f"{agent}/v1/attributions", det, b),
                 investigation=lambda i: call("GET", f"{agent}/v1/investigations/{i}", ops),
                 now=lambda: datetime.now(timezone.utc).replace(microsecond=0), sleep=time.sleep)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="start", required=True, help="data time, as the feature table stores it")
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--nodes", default=None, help="comma-separated; default: every node of the feature source")
    ap.add_argument("--mode", choices=("events", "realtime"), default="events")
    ap.add_argument("--limit", type=int, default=None, help="events mode: events to send (each one is investigated)")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None, help="realtime mode: stop after this many steps")
    ap.add_argument("--dry-run", metavar="DIR", default=None, help="write what would be sent to DIR; no network")
    a = ap.parse_args(argv)
    if not a.dry_run:
        missing = [k for k in NEEDED if not os.environ.get(k)]
        if missing:
            ap.error(f"set {', '.join(missing)} (or use --dry-run DIR)")

    rt, dcfg = runtime_config(), load_dataset_config()
    tz, step = dcfg["grid"]["timezone"], timedelta(minutes=int(dcfg["grid"]["step_minutes"]))
    plugin, source = open_runtime(rt, dcfg)
    sent: dict[str, list] = {"verdicts": [], "artifacts": [], "mounts": []}
    if a.dry_run:
        clock = VirtualClock()
        ports = Ports(mount=lambda b: sent["mounts"].append(b) or {}, post_verdict=lambda b: sent["verdicts"].append(b),
                      post_artifact=lambda b: sent["artifacts"].append(b), investigation=lambda i: {"state": "closed"},
                      now=clock.now, sleep=clock.sleep)
    else:
        ports = http_ports()
    d = StreamDriver(plugin, source, ports, rt["stream"], tz, step=step)
    nodes = a.nodes.split(",") if a.nodes else None
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)
    report = (d.events_mode(start, end, nodes, limit=a.limit, skip=a.skip) if a.mode == "events"
              else d.realtime_mode(start, end, nodes, max_steps=a.max_steps))
    if a.dry_run:
        out = Path(a.dry_run)
        out.mkdir(parents=True, exist_ok=True)
        for name, items in {**sent, "report": report}.items():
            (out / f"{name}.json").write_text(json.dumps(items, indent=1, default=str), encoding="utf-8")
    print(json.dumps(report, indent=1, default=str))
    for line in getattr(source, "report", []):       # houses the source could not score (raw_stream: short history)
        print(f"not scored: {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
