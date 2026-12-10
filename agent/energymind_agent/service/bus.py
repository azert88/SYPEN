"""In-process fan-out of audit entries to the platform's live stream (server-sent events).

The audit writer publishes each entry with its position in the log (its seq); every open stream subscribes a queue.
A slow or vanished browser only fills its own bounded queue, never the writer.
"""
from __future__ import annotations

import queue
import threading


class AuditBus:
    def __init__(self, max_queue: int):
        self._subs: set[queue.Queue] = set()
        self._lock = threading.Lock()
        self._max = max_queue

    def publish(self, seq: int, entry: dict) -> None:
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait((seq, entry))
            except queue.Full:            # a stalled reader catches up from the log when it reconnects
                pass

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=self._max)
        with self._lock:
            self._subs.add(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            self._subs.discard(q)
