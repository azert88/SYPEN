"""Install the Noosphere vault's schema and its least-privilege database role. Idempotent; run as the database OWNER.

    python scripts/db/vault_setup.py [--env-file .env] [--no-demo]

Connects with POSTGRES_DSN (the compose superuser: used here and by scripts/db/load_testbed.py, never by the agent),
generates EM_VAULT_DB_PASSWORD into .env when it is missing (never printed), applies scripts/db/noosphere.sql and creates
the role `em_vault`. The agent service connects only as that role (EM_NOOSPHERE_DSN, built by agent/scripts/run_stack.py).
--no-demo drops the demo-edit functions (a deployment without the admin demo controls).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "knowledge"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "contracts"))

import load_testbed as lt  # noqa: E402  (the same .env helpers the testbed loader uses)

VAULT_ROLE = "em_vault"
PW_VAR = "EM_VAULT_DB_PASSWORD"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--no-demo", action="store_true")
    a = ap.parse_args(argv)
    path = lt.find_env_file(a.env_file)
    if path is None:
        raise SystemExit("no .env found: pass --env-file")
    if lt.ensure_passwords(path, (PW_VAR,)):
        print(f"generated {PW_VAR} in {path.name}")
    env = lt.read_env(path)
    if not env.get("POSTGRES_DSN"):
        raise SystemExit("BLOCKED: POSTGRES_DSN is not set (.env, or the environment); is the compose stack up?")
    from energymind_knowledge.vaultstore import apply_schema
    apply_schema(env["POSTGRES_DSN"], VAULT_ROLE, env[PW_VAR], demo=not a.no_demo)
    print(f"the Noosphere schema and role {VAULT_ROLE} are in place" + (" (demo controls removed)" if a.no_demo else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
