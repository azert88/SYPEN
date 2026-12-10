r"""Build demo/store from a recorded live run, so a fresh clone of the repository is never empty.

    .venv\Scripts\python agent\scripts\make_demo_store.py <state folder of a run> [--recorded 2026-11-26]

Copies the run's service state (agent store, audit log, checkpoints; cases, approvals, feeder), leaves out lock files,
and keeps only the LATEST checkpoint of each investigation (what the pages read; every step stays in the audit log),
which takes the checkpoint database from megabytes to kilobytes. `run_stack.py --platform` copies demo/store into a
store that has no history yet, and the platform's footer says the cases were recorded, with their date.
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "demo" / "store"
SERVICES = ("agent", "cases", "approvals", "feeder")


def compact_checkpoints(db: Path) -> None:
    c = sqlite3.connect(db)
    try:
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        c.execute("""DELETE FROM checkpoints WHERE rowid NOT IN (
                       SELECT rowid FROM checkpoints c1 WHERE checkpoint_id = (
                         SELECT max(checkpoint_id) FROM checkpoints c2
                         WHERE c2.thread_id = c1.thread_id AND c2.checkpoint_ns = c1.checkpoint_ns))""")
        c.execute("""DELETE FROM writes WHERE (thread_id, checkpoint_ns, checkpoint_id) NOT IN
                       (SELECT thread_id, checkpoint_ns, checkpoint_id FROM checkpoints)""")
        c.commit()
        c.execute("PRAGMA journal_mode=DELETE")
        c.execute("VACUUM")
    finally:
        c.close()


def build(src: Path, out: Path, recorded: str) -> Path:
    if out.exists():
        shutil.rmtree(out)
    for name in SERVICES:
        if (src / name).exists():
            shutil.copytree(src / name, out / name, ignore=shutil.ignore_patterns("*.lock", "*-shm", "*-wal"))
    # the checkpoint database is copied after a checkpoint of its write-ahead log, so nothing is lost
    db = src / "agent" / "agent.graph.sqlite"
    if db.exists():
        shutil.copy2(db, out / "agent" / db.name)
        for side in ("-wal", "-shm"):
            if Path(f"{db}{side}").exists():
                shutil.copy2(f"{db}{side}", out / "agent" / f"{db.name}{side}")
        compact_checkpoints(out / "agent" / db.name)
        for side in ("-wal", "-shm"):
            Path(f"{out / 'agent' / db.name}{side}").unlink(missing_ok=True)
    (out / "RECORDED").write_text(recorded, encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("state", help="the state folder of a recorded run (agent/, cases/, ...)")
    ap.add_argument("--recorded", required=True, help="the date the run was recorded, shown in the footer")
    a = ap.parse_args()
    out = build(Path(a.state), OUT, a.recorded)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"demo store written to {out} ({size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
