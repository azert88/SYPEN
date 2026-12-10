"""Checks the three stores of compose.yaml are reachable with the credentials in .env.

    .venv\\Scripts\\python scripts\\stack_check.py      -> one OK/FAIL line per store, exit 1 on any FAIL
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Path) -> None:
    """Fill os.environ from .env without overriding what the shell already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def check_neo4j() -> str:
    from neo4j import GraphDatabase
    with GraphDatabase.driver(os.environ["NEO4J_URI"],
                              auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])) as d:
        info = d.get_server_info()
        return info.agent


def check_qdrant() -> str:
    import httpx
    r = httpx.get(os.environ["QDRANT_URL"].rstrip("/") + "/", timeout=5)
    r.raise_for_status()
    return "qdrant " + r.json().get("version", "?")


def check_postgres() -> str:
    import psycopg
    with psycopg.connect(os.environ["POSTGRES_DSN"], connect_timeout=5) as conn:
        return conn.execute("select version()").fetchone()[0].split(",")[0]


def main() -> int:
    load_env(ROOT / ".env")
    failed = False
    for name, fn in (("neo4j", check_neo4j), ("qdrant", check_qdrant), ("postgres", check_postgres)):
        try:
            print(f"OK   {name:9s}{fn()}")
        except Exception as exc:  # noqa: BLE001 - report every store, never stop at the first
            failed = True
            print(f"FAIL {name:9s}{type(exc).__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
