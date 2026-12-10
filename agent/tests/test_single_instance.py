"""Batch 2, D1: one agent process per store. The SQLite store (incidents, outbox, approvals, quality ledger) is safe for
one writer process; a second agent on the same data directory would race the outbox and the approvals. The service
takes an OS lock at start-up and keeps it for its life: a second start fails at once, with a clear message, and a
crash releases the lock (no stale lock to clean up)."""
from __future__ import annotations

import subprocess
import sys

import pytest

from energymind_agent.infra.single_instance import AnotherAgentRunning, acquire

TRY = ("import sys\nfrom energymind_agent.infra.single_instance import acquire, AnotherAgentRunning\n"
       "try:\n    acquire(sys.argv[1])\nexcept AnotherAgentRunning as e:\n    print(e); sys.exit(3)\nprint('acquired')")


def _second_process(data_dir) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", TRY, str(data_dir)], capture_output=True, text=True, timeout=60)


def test_a_second_agent_on_the_same_store_is_refused_with_a_clear_message(tmp_path):
    lock = acquire(tmp_path)
    try:
        r = _second_process(tmp_path)
        assert r.returncode == 3, r.stdout + r.stderr
        assert "another agent process" in r.stdout and str(tmp_path) in r.stdout
    finally:
        lock.release()


def test_the_lock_is_free_again_once_released(tmp_path):
    acquire(tmp_path).release()
    assert _second_process(tmp_path).returncode == 0


def test_another_store_is_independent(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    lock = acquire(a)
    try:
        assert _second_process(b).returncode == 0
    finally:
        lock.release()


def test_the_same_process_cannot_take_it_twice(tmp_path):
    lock = acquire(tmp_path)
    try:
        with pytest.raises(AnotherAgentRunning):
            acquire(tmp_path)
    finally:
        lock.release()
