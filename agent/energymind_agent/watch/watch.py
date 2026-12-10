"""The physics watch. Once per window it asks the law service about every watched house; a house with a violated law
for `min_consecutive` windows in a row becomes a physics lead, which the coordinator turns into (or joins to) a case.

The watch decides nothing about the physics: it calls the graph service for the node's context and the law service for
the verdict of the laws (no physics code lives here). `not_applicable` laws and symptoms never open a case, and a
failing service is a gap in the audit, never a lead and never a reason to stop.
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Callable

import energymind_contracts as c  # pyright: ignore[reportMissingImports]

from ..case.catalog import REASONING
from ..infra.clock import Clock
from ..case.context_intake import parse_node_context
from ..case.leads import Lead
from ..infra.runtime_config import RuntimeConfig

log = logging.getLogger(__name__)


def _window_id(node_id: str, start: datetime, end: datetime) -> str:
    """The same rule as `inquiry.window_ref` for a window with no id of its own."""
    return "W-" + c.sha256_of({"node": node_id, "start": start.isoformat(), "end": end.isoformat()})[7:19]


class PhysicsWatch:
    def __init__(self, *, laws, node_context, coordinator, store, scope, clock: Clock, audit, config: RuntimeConfig,
                 on_request: Callable[[c.InvestigationRequest], None]):
        self.cfg = config.watch
        if self.cfg.enabled and not self.cfg.nodes:
            raise ValueError("watch.nodes is empty")
        self.laws, self.node_context, self.coordinator, self.store = laws, node_context, coordinator, store
        self.scope, self.clock, self.audit, self.on_request = scope, clock, audit, on_request
        self._scope_ttl_s = config.coordination.scope_ttl_extra_s
        self._ring: dict[str, deque[tuple[datetime, datetime, c.LawReport]]] = {}
        self._lock = threading.Lock()

    # ---- the evaluation of one window ----
    def tick(self, window_end: datetime) -> list[Lead]:
        """Evaluate every watched house for [window_end - window_s, window_end); the leads emitted."""
        start, leads = window_end - timedelta(seconds=self.cfg.window_s), []
        for node in self.cfg.nodes:
            try:
                report = self._evaluate(node, start, window_end)
            except Exception as exc:  # noqa: BLE001 - any failure of either port is a gap, never a lead, never a stop
                self._gap(node, window_end, exc)
                continue
            try:
                self._remember(node, start, window_end, report)
                if not self._triggered(node):
                    continue
                lead = self._lead(node, start, window_end, report)
            except Exception as exc:  # noqa: BLE001 - nothing about one house may stop the others
                self._gap(node, window_end, exc, stage="lead")
                continue
            try:
                self.store.evidence_put(report.evidence_id, report.model_dump(mode="json"))   # the case reuses this report
                request, _info = self.coordinator.ingest_lead(lead)
            except Exception as exc:  # noqa: BLE001 - e.g. the grid service is down: no feeder, no case; next house
                self._gap(node, window_end, exc, stage="lead")
                continue
            leads.append(lead)                                # the case is open (or already knew this lead) from here on
            if request is not None:                           # None = absorbed into a case that already knows this lead
                try:
                    self.on_request(request)                  # first: the bumped version must be investigated
                except Exception as exc:  # noqa: BLE001
                    self._gap(node, window_end, exc, stage="deliver")
            self._audit({"type": "watch_lead", "node_id": node, "window_id": _window_id(node, start, window_end),
                         "violated_laws": list(lead.violated_laws), "evidence_id": report.evidence_id})
        return leads

    def _evaluate(self, node: str, start: datetime, end: datetime) -> c.LawReport:
        wid = _window_id(node, start, end)
        token = self.scope.issue(f"watch:{node}", 1, [node], None, ttl_s=self._scope_ttl_s)
        # the node context is fetched every window (the spec budgets one context call and one law call per house per
        # window): the law service echoes the context it is sent, so nothing in a report could tell a stale one
        ctx, gaps = parse_node_context(self.node_context.get_node_context(node, token))      # as the engine does
        if ctx is None:
            raise ValueError("node context unusable: " + "; ".join(gaps)[:200])       # never evaluated, never kept
        return self.laws.evaluate_laws(c.LawRequest(
            asset_id=node, window_id=wid, start=start, end=end, context=ctx,
            scope_token=token, idempotency_key=f"watch:{node}:{wid}"))

    def _audit(self, entry: dict) -> None:
        """Best effort: the watch's own trail must never stop the watch or lose a case."""
        try:
            self.audit.append(entry)
        except Exception:  # noqa: BLE001
            log.exception("physics watch could not write %s to the audit log", entry.get("type"))

    def _gap(self, node: str, window_end: datetime, exc: Exception, stage: str | None = None) -> None:
        error = f"{type(exc).__name__}: {exc}"[:300]
        self._audit({"type": "watch_gap", "node_id": node, "window_end": window_end.isoformat(),
                     "error": f"{stage}: {error}" if stage else error})

    # ---- the ring and the trigger ----
    def _remember(self, node: str, start: datetime, end: datetime, report: c.LawReport) -> None:
        with self._lock:
            ring = self._ring.setdefault(node, deque(maxlen=self.cfg.keep_windows))
            for i, (s, e, _r) in enumerate(ring):
                if (s, e) == (start, end):                    # the same window again (a restart): the latest report stands
                    ring[i] = (start, end, report)
                    return
            ring.append((start, end, report))

    def last_report(self, node_id: str, start: datetime, end: datetime) -> c.LawReport | None:
        with self._lock:
            return next((r for s, e, r in self._ring.get(node_id, ()) if (s, e) == (start, end)), None)

    @staticmethod
    def _violated(report: c.LawReport) -> list[str]:
        return sorted(x.law_id for x in report.results if x.status == "violated")

    def _triggered(self, node: str) -> bool:
        """The last `min_consecutive` windows are back to back and each has a violated law."""
        with self._lock:
            ring = list(self._ring.get(node, ()))
        n = self.cfg.min_consecutive
        last = ring[-n:]
        if len(last) < n:
            return False
        if any(a[1] != b[0] for a, b in zip(last, last[1:])):          # a gap in between: not consecutive
            return False
        return all(self._violated(r) for _s, _e, r in last)

    def _lead(self, node: str, start: datetime, end: datetime, report: c.LawReport) -> Lead:
        violated = self._violated(report)
        return Lead(node_id=node, start=start, end=end, origin="physics", channels=self._channels(violated),
                    law_evidence_id=report.evidence_id, violated_laws=violated)

    @staticmethod
    def _channels(violated: list[str]) -> list[str]:
        """Union of the channels each violated law is about (reasoning.yaml); a law that names none, or an unknown
        one, is about the channel families a verdict that names none is investigated on."""
        default = set().union(*(REASONING.channel_sets[k] for k in REASONING.investigate_when_unnamed))
        out: set[str] = set()
        for law in violated:
            spec = REASONING.laws.get(law)
            eff = spec.effects.get("violated") if spec else None
            chans = (eff.channels if eff and eff.channels else None) or (spec.channels if spec else None)
            out |= set(chans) if chans else default
        return sorted(out)

    # ---- the loop ----
    def run_forever(self, stop: threading.Event) -> None:
        """Sleep to the next window boundary on the injected clock, evaluate the window that just ended, repeat."""
        w = self.cfg.window_s
        while not stop.is_set():
            now = self.clock.now().timestamp()
            boundary = (now // w + 1) * w
            if stop.wait(max(0.0, boundary - now)):
                return
            try:
                self.tick(datetime.fromtimestamp(boundary, tz=timezone.utc))
            except Exception:  # noqa: BLE001 - an unreadable audit or the like must not kill the watch
                log.exception("physics watch tick failed")
