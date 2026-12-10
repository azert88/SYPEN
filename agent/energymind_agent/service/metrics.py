"""Prometheus metrics. Every audit entry passes through MeteredAudit, so counting happens in exactly one place and the
metrics can never disagree with the audit log."""
from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timedelta, timezone

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from ..infra.store import Store

KNOWN_STATUSES = ["evidence_received", "investigating", "retrieving", "proposing", "policy_evaluated",
                  "awaiting_approval", "closed", "unresolved", "rejected_input", "superseded"]


class Metrics:
    def __init__(self, store: Store, clock=None):
        self.store = store
        self._clock = clock
        self._gap_times: deque[datetime] = deque(maxlen=10000)     # when each watch gap was audited (for /readyz)
        self._gap_lock = threading.Lock()                          # the watch thread appends, the HTTP thread counts
        self.registry = CollectorRegistry()
        r = self.registry
        self.audit_events = Counter("em_audit_events", "Audit entries by type and status", ["type", "status"], registry=r)
        self.policy = Counter("em_policy_decisions", "Policy decisions by outcome", ["outcome"], registry=r)
        self.executions = Counter("em_executions", "Executed actions by final state", ["state"], registry=r)
        self.llm_calls = Counter("em_llm_calls", "LLM calls", ["purpose", "status", "accepted"], registry=r)
        self.llm_tokens = Counter("em_llm_tokens", "LLM tokens", ["kind"], registry=r)
        self.proposals = Counter("em_proposals", "Proposals by status and escalation reason",
                                 ["status", "escalation_reason"], registry=r)
        self.investigations = Gauge("em_investigations", "Investigations by projected status", ["status"], registry=r)
        # latency and quality of service (report 11.1: job latency, unsupported checks, policy denials)
        self.investigation_s = Histogram("em_investigation_seconds", "Wall time of one investigation run",
                                         buckets=(1, 2, 5, 10, 20, 30, 60, 90, 120, 180, 300), registry=r)
        self.tool_s = Histogram("em_tool_seconds", "Tool call latency", ["tool"],
                                buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30), registry=r)
        self.llm_s = Histogram("em_llm_seconds", "LLM call latency", ["purpose"],
                               buckets=(0.25, 0.5, 1, 2, 4, 8, 15, 30), registry=r)
        self.ingestion_lag_s = Histogram("em_ingestion_lag_seconds", "Verdict window end to acceptance",
                                         buckets=(1, 5, 15, 60, 300, 900, 3600), registry=r)
        self.unsupported = Counter("em_unsupported_checks", "Checks that could not be evaluated", ["check"], registry=r)
        self.denials = Counter("em_policy_denials", "Policy denials by reason", ["reason"], registry=r)
        self.llm_fallbacks = Counter("em_llm_fallbacks", "LLM answers not used (rejected or failed)", ["purpose"],
                                     registry=r)
        self.watch_gaps = Counter("em_watch_gaps", "Physics watch windows that could not be evaluated", registry=r)
        self.watch_windows = Counter("em_watch_windows", "Physics watch windows evaluated", registry=r)
        self.watch_leads = Counter("em_watch_leads", "Leads the physics watch opened or renewed", ["origin"], registry=r)
        self.watch_lag_s = Gauge("em_watch_lag_seconds", "Window end to the end of its evaluation (last window)",
                                 registry=r)

    def observe(self, e: dict) -> None:
        kind = e.get("type", "unknown")
        self.audit_events.labels(kind, str(e.get("status", ""))).inc()
        if kind == "policy_decision":
            self.policy.labels(e["outcome"]).inc()
            if e["outcome"] == "deny":
                self.denials.labels(str(e.get("reason", ""))[:40]).inc()
        elif kind == "tool_call":
            if e.get("duration_ms") is not None:
                self.tool_s.labels(e["tool"]).observe(e["duration_ms"] / 1000)
            if e.get("status") == "unsupported":
                self.unsupported.labels(str(e.get("check_id", "unknown"))).inc()
        elif kind == "watch_gap":
            self.watch_gaps.inc()
            with self._gap_lock:
                self._gap_times.append(self._now())
        elif kind == "investigation_timing":
            self.investigation_s.observe(e["seconds"])
        elif kind == "execution_result":
            self.executions.labels(e["state"]).inc()
        elif kind == "proposal":
            self.proposals.labels(e["status"], e["escalation_reason"]).inc()
        elif kind == "llm_call":
            self.llm_calls.labels(e["purpose"], e["status"], str(e["accepted"]).lower()).inc()
            self.llm_tokens.labels("prompt").inc(e.get("prompt_tokens", 0))
            self.llm_tokens.labels("completion").inc(e.get("completion_tokens", 0))
            if e.get("latency_ms") is not None:
                self.llm_s.labels(e["purpose"]).observe(e["latency_ms"] / 1000)
            if not e.get("accepted"):
                self.llm_fallbacks.labels(e["purpose"]).inc()

    def _now(self) -> datetime:
        return self._clock.now() if self._clock is not None else datetime.now(timezone.utc)

    def gaps_last_hour(self) -> int:
        since = self._now() - timedelta(hours=1)
        with self._gap_lock:
            times = list(self._gap_times)
        return sum(1 for t in times if t >= since)

    def render(self) -> bytes:
        counts = self.store.count_by_status()
        for status in KNOWN_STATUSES:
            self.investigations.labels(status).set(counts.get(status, 0))
        return generate_latest(self.registry)


class MeteredAudit:
    """Audit log wrapper: counts each successfully written entry, delegates everything else."""

    def __init__(self, audit, metrics: Metrics, bus=None):
        self._audit, self._metrics, self._bus = audit, metrics, bus
        self._seq_lock = threading.Lock()
        self._seq = len(audit.read()) if bus is not None else 0       # the next entry's position in the log

    def append(self, entry: dict) -> str:
        with self._seq_lock:                  # the position and the write stay in step for the live stream
            h = self._audit.append(entry)
            seq, self._seq = self._seq, self._seq + 1
        self._metrics.observe(entry)
        if self._bus is not None:
            self._bus.publish(seq, entry)
        return h

    def __getattr__(self, name):
        return getattr(self._audit, name)
