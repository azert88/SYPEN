"""'Try it' on the platform: a visitor injects one of the dataset's measurement faults into one house.

The fault is written as an overlay of raw readings (data/overlay.py) that the feeder and the detector both read, then
that house's window is scored by the detector like any data; an alarm becomes the next event the agent investigates.
Nothing here posts a verdict. What was injected (the truth) stays in this service's state file and is given to the
platform, which shows it only after the agent's proposal.
"""
from __future__ import annotations

import json
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.overlay import overlay_store
from ..detector.injector import FAULTS, HISTORY, inject
from ..detector.runtime.stream import Event

STEP = pd.Timedelta(minutes=15)
MIN_STEPS = 4
OPEN = ("queued", "injecting", "investigating", "waiting for the clock")


class Refused(Exception):
    """An injection the service cannot take now; the message says why, in plain words."""


class TryIt:
    def __init__(self, settings: dict, state_dir: Path | None, now=lambda: datetime.now(timezone.utc)):
        self.window = pd.Timedelta(hours=float(settings.get("window_hours", 6)))
        self.window_by_fault = {f: pd.Timedelta(hours=float(h)) for f, h in (settings.get("window_hours_by_fault") or {}).items()}
        self.cooldown_s = float(settings.get("cooldown_s", 120))
        self.daily_cap = int(settings.get("daily_cap", 20))
        self.file = Path(state_dir) / "injections.json" if state_dir else None
        self.now, self.lock = now, threading.Lock()
        self.rows: list[dict] = json.loads(self.file.read_text(encoding="utf-8")) if self.file and self.file.exists() else []
        self.pending: dict | None = None
        self.close_open("stopped: the stream restarted before its case was investigated")

    # ------------------------------------------------------------------ requests (HTTP thread)
    def request(self, house: str, fault: str, *, running: bool, position: str | None, data_end: str | None,
                houses: list[str] | None) -> dict:
        if fault not in FAULTS:
            raise ValueError(f"unknown fault {fault!r}: one of {', '.join(FAULTS)}")
        if houses is not None and house not in houses:
            raise ValueError(f"unknown house {house!r}")
        with self.lock:
            if not running or position is None:
                raise Refused("start the live stream first: a fault is injected at the stream's current position")
            busy = self.pending or next((r for r in self.rows if r["status"] in OPEN), None)
            if busy:
                raise Refused(f"one injection at a time: {busy['fault'].replace('_', ' ')} on {busy['house']} is still "
                              f"{busy['status']}")
            now = self.now()
            recent = [r for r in self.rows if (now - datetime.fromisoformat(r["requested_at"])).total_seconds() < 86400]
            if len(recent) >= self.daily_cap:
                raise Refused(f"the daily limit of {self.daily_cap} injections is reached (it keeps model quota for "
                              "the live stream)")
            if recent:
                wait = self.cooldown_s - (now - datetime.fromisoformat(recent[-1]["requested_at"])).total_seconds()
                if wait > 0:
                    raise Refused(f"the last injection was moments ago: try again in {int(wait) + 1} s")
            pos = pd.Timestamp(position)
            start = (pos.tz_localize(None) if pos.tz is not None else pos) + STEP
            last = pd.Timestamp(data_end) if data_end else start + self.window
            last = last.tz_localize(None) if last.tz is not None else last
            end = min(start + self.window_by_fault.get(fault, self.window), last + STEP)
            if (end - start) / STEP < MIN_STEPS:
                raise Refused("too close to the end of the data for a fault window: restart the stream")
            row = {"injection_id": f"inj-{now:%Y%m%dT%H%M%S}-{secrets.token_hex(2)}", "house": house, "fault": fault,
                   "description": FAULTS[fault], "data_start": start.isoformat(), "data_end": end.isoformat(),
                   "requested_at": now.isoformat(), "status": "queued", "params": None, "flagged": None,
                   "investigation_ids": [], "error": None}
            self.rows.append(row)
            self.pending = row
            self._save()
            return dict(row)

    def close_open(self, status: str) -> None:
        """Rows no stream will finish any more (the stream stopped, ended or restarted) get a final status, so
        they never block the next injection."""
        with self.lock:
            self.pending = None
            changed = False
            for r in self.rows:
                if r["status"] in OPEN:
                    r["status"] = status
                    changed = True
            if changed:
                self._save()

    def end_of_run(self, why: str) -> None:
        """A run ended (range end or stop): its queue and open case are gone. A row whose case reached the agent is
        done (the case carries on there); any other open row is closed with `why`; overlays leave the readings, or a
        later run over the same window would score them again as real data (final review 2026-11-28)."""
        with self.lock:
            self.pending = None
            for r in self.rows:
                if r["status"] in OPEN:
                    r["status"] = "done" if r.get("investigation_ids") else why
            self._save()
        store = overlay_store()
        if store is not None:
            store.clear()

    def new_stream(self) -> None:
        """A stream starts from the live range: earlier visitors' faults leave the readings (or they would be
        scored again as if they were real), and unfinished rows are closed."""
        store = overlay_store()
        if store is not None:
            store.clear()
        self.close_open("stopped: the stream restarted before its case was investigated")

    def list(self) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.rows]

    # ------------------------------------------------------------------ the stream's thread
    def take(self):
        """The stream calls this between events: the pending injection as a job, or None."""
        with self.lock:
            row, self.pending = self.pending, None
        if row is None:
            return None
        return lambda driver: self._run(driver, row)

    def _run(self, driver, row: dict) -> Event | None:
        self._set(row, status="injecting")
        try:
            store = overlay_store()
            if store is None:
                raise RuntimeError("no overlay folder is configured (EMS_OVERLAY_DIR)")
            house = driver.source._house(row["house"])
            t = house["timestamp"].to_numpy()
            a, b = pd.Timestamp(row["data_start"]), pd.Timestamp(row["data_end"])
            i, j = int(t.searchsorted(a.to_datetime64())), int(t.searchsorted(b.to_datetime64()))
            if i < HISTORY:
                raise RuntimeError("not enough readings before the fault window")
            rng = np.random.default_rng(int(row["injection_id"].encode().hex(), 16) % 2**32)
            rows, params = inject(house, row["fault"], i, j, rng)
            store.write(row["house"], rows, row["injection_id"])
            verdicts = driver.score_range(a, b, [row["house"]])
            alarms = [v for v in verdicts if v["label"] != "normal"]
            self._set(row, params=params, flagged=bool(alarms),
                      status="investigating" if alarms else "not flagged by the detector")
            if not alarms:
                return None
            return Event([row["house"]], alarms, datetime.fromisoformat(alarms[0]["start"]),
                         datetime.fromisoformat(alarms[-1]["end"]), injected=row["injection_id"])
        except Exception as exc:  # noqa: BLE001 - shown on the platform, the stream goes on
            self._set(row, status="failed", error=f"{type(exc).__name__}: {exc}"[:300])
            return None

    # ------------------------------------------------------------------ the feeder clock (stream.clock_mode)
    def prepare(self, source) -> None:
        """Before the clock scores its next step: write the pending fault into the readings just ahead of the clock.
        The clock then reaches the window and our detector scores it like any data."""
        with self.lock:
            row, self.pending = self.pending, None
        if row is None:
            return
        try:
            store = overlay_store()
            if store is None:
                raise RuntimeError("no overlay folder is configured (EMS_OVERLAY_DIR)")
            house = source._house(row["house"])
            t = house["timestamp"].to_numpy()
            i = int(t.searchsorted(pd.Timestamp(row["data_start"]).to_datetime64()))
            j = int(t.searchsorted(pd.Timestamp(row["data_end"]).to_datetime64()))
            if i < HISTORY:
                raise RuntimeError("not enough readings before the fault window")
            rng = np.random.default_rng(int(row["injection_id"].encode().hex(), 16) % 2**32)
            rows, params = inject(house, row["fault"], i, j, rng)
            store.write(row["house"], rows, row["injection_id"])
            self._set(row, params=params, status="waiting for the clock")
        except Exception as exc:  # noqa: BLE001 - shown on the platform, the stream goes on
            self._set(row, status="failed", error=f"{type(exc).__name__}: {exc}"[:300])

    def tag(self, house: str, t) -> str | None:
        """The clock flagged `house` at data time `t`: the injection whose window holds it, if any."""
        t = pd.Timestamp(t)
        t = t.tz_localize(None) if t.tz is not None else t
        with self.lock:
            for r in self.rows:
                if r["house"] == house and r["status"] in ("waiting for the clock", "investigating") and \
                        pd.Timestamp(r["data_start"]) <= t < pd.Timestamp(r["data_end"]):
                    if r["status"] == "waiting for the clock":
                        r.update(status="investigating", flagged=True)
                        self._save()
                    return r["injection_id"]
        return None

    def passed(self, t) -> None:
        """The clock reached data time `t`: an injection whose window ended without an alarm was not flagged."""
        t = pd.Timestamp(t)
        t = t.tz_localize(None) if t.tz is not None else t
        with self.lock:
            changed = False
            for r in self.rows:
                if r["status"] == "waiting for the clock" and pd.Timestamp(r["data_end"]) <= t:
                    r.update(status="not flagged by the detector", flagged=False)
                    changed = True
            if changed:
                self._save()

    def on_posted(self, report: dict) -> None:
        """The injected event's verdicts reached the agent: link its investigations now, while it is investigated."""
        if not report.get("injected"):
            return
        with self.lock:
            for r in self.rows:
                if r["injection_id"] == report["injected"]:
                    r["investigation_ids"] = list(report.get("investigations") or {})
            self._save()

    def on_report(self, report: dict) -> None:
        """Link the investigations of an injected event, and close it once its event is done."""
        if not report.get("injected"):
            return
        with self.lock:
            for r in self.rows:
                if r["injection_id"] == report["injected"]:
                    r["investigation_ids"] = list(report.get("investigations") or {})
                    r["status"] = "done"
            self._save()

    def _set(self, row: dict, **kw) -> None:
        with self.lock:
            row.update(kw)
            self._save()

    def _save(self) -> None:
        if self.file:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps(self.rows, indent=1, default=str), encoding="utf-8")


__all__ = ["Refused", "TryIt"]
