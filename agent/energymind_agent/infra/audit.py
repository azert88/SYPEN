"""Single-writer, hash-chained JSONL audit log (plan D12).

Same chain algorithm as the Phase 1 `energymind/decision_log.py` (sha256(prev + canonical body)), so the existing UI
and `decision_log.verify` read it. Entries use kind="decision" with a `type` field, as sharing.py does, because the
Phase 1 KINDS set is closed. A failed write raises: callers that execute actions must not proceed without a trace.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

from .clock import Clock

GENESIS = "0" * 64
FORBIDDEN_KEYS = {"raw", "series", "samples", "trace", "values"}
MAX_NUMERIC_LIST = 16


class AuditUnavailable(Exception):
    """The log cannot be written or read reliably."""


def _hash(prev: str, body: dict) -> str:
    return hashlib.sha256((prev + json.dumps(body, sort_keys=True, default=str)).encode()).hexdigest()


def _lint(obj, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                raise ValueError(f"audit entry must not carry {k!r} ({path or 'root'})")
            _lint(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        if len(obj) > MAX_NUMERIC_LIST and all(isinstance(x, (int, float)) for x in obj):
            raise ValueError(f"audit entry must not carry a raw numeric series ({path})")
        for x in obj:
            _lint(x, path)


class JsonlAudit:
    def __init__(self, path, clock: Clock):
        self.path, self._clock, self._lock = Path(path), clock, threading.Lock()

    def _write(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def _rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def read(self) -> list[dict]:
        try:
            return self._rows()
        except ValueError as exc:
            raise AuditUnavailable(f"audit log is corrupt: {exc}") from exc

    def append(self, entry: dict) -> str:
        if "type" not in entry:
            raise ValueError("audit entry needs a 'type'")
        _lint(entry)
        with self._lock:
            try:
                rows = self._rows()
                prev = rows[-1]["hash"] if rows else GENESIS
                body = {**entry, "kind": "decision", "ts": self._clock.now().isoformat(), "prev_hash": prev}
                body["hash"] = _hash(prev, {k: v for k, v in body.items() if k not in ("hash", "prev_hash")})
                self._write(json.dumps(body, sort_keys=True, default=str) + "\n")
            except (OSError, ValueError, KeyError) as exc:
                raise AuditUnavailable(str(exc)) from exc
            return body["hash"]

    def verify(self) -> bool:
        return self.first_broken() is None

    def first_broken(self) -> int | None:
        """Index of the first entry that breaks the chain (edited, inserted or reordered), or None if intact.
        -1 means the file itself cannot be parsed."""
        try:
            rows = self._rows()
        except ValueError:
            return -1
        prev = GENESIS
        for i, r in enumerate(rows):
            if r.get("prev_hash") != prev:
                return i
            if r.get("hash") != _hash(prev, {k: v for k, v in r.items() if k not in ("hash", "prev_hash")}):
                return i
            prev = r["hash"]
        return None

    def anchor(self, anchor_path) -> str:
        """Write the latest hash and row count OUTSIDE the log, so truncation of the tail is detectable."""
        rows = self.read()
        head = rows[-1]["hash"] if rows else GENESIS
        Path(anchor_path).write_text(json.dumps({"hash": head, "count": len(rows)}), encoding="utf-8")
        return head

    def verify_anchor(self, anchor_path) -> bool:
        try:
            a = json.loads(Path(anchor_path).read_text(encoding="utf-8"))
            rows = self._rows()
        except (OSError, ValueError):
            return False
        if a["count"] == 0:
            return True
        return len(rows) >= a["count"] and rows[a["count"] - 1]["hash"] == a["hash"] and self.verify()
