"""One agent process per store (batch 2, D1).

The agent's own store is SQLite (incidents, inbox, outbox, approvals, quality ledger): safe for ONE writer process. A
second agent on the same data directory would race the outbox and the approvals, so the service takes an exclusive OS
lock on `<data_dir>/agent.lock` at start-up and holds it for its life. The OS releases it when the process ends, even
on a crash: there is never a stale lock to remove by hand. (Several agents need the store in PostgreSQL first.)
"""
from __future__ import annotations

import os
from pathlib import Path


class AnotherAgentRunning(RuntimeError):
    pass


class InstanceLock:
    def __init__(self, fh, path: Path):
        self._fh, self.path = fh, path

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh = None


def acquire(data_dir: str | Path) -> InstanceLock:
    path = Path(data_dir) / "agent.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        raise AnotherAgentRunning(
            f"another agent process already uses the store in {Path(data_dir).resolve()}: one agent per store "
            "(stop it first, or give this one its own EM_DATA_DIR)") from None
    return InstanceLock(fh, path)


__all__ = ["AnotherAgentRunning", "InstanceLock", "acquire"]
