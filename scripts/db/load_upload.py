"""Bring your own data: validate a folder of per-house CSVs, then load it into its own schema. Run as the database OWNER.

    python scripts/db/load_upload.py --id <slug> --csv-dir <folder> [--replace] [--env-file .env]
    scripts/up.ps1 -Dataset upload:<slug>          (then switch the stack to it)

Why a script and not an HTTP endpoint: loading needs CREATE SCHEMA, which no service role has (the agent runs as em_app,
the vault as em_vault); only the compose owner creates schemas, like scripts/db/load_testbed.py and vault_setup.py.

In order: (1) validate the folder (services/energymind_services/data/upload.py): every problem is printed, none loads;
(2) create schema `upload_<slug>` (refused when it exists, unless --replace, which swaps it in one transaction) with the
testbed's wide `readings` table, an empty `boundary` and a `houses` list; (3) GRANT SELECT to em_app ONLY (never to
em_inspector or em_vault); (4) write a row in datasets.upload_registry (scripts/db/upload.sql); (5) write
services/configs/dataset_upload_<slug>.yaml (git-ignored). Prints counts, never a credential.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "services"))

import load_testbed as lt  # noqa: E402  (the same .env helpers and COPY routine the testbed loader uses)
from energymind_services.data import upload as up  # noqa: E402
from energymind_services.settings import CONFIGS, load_dataset_config  # noqa: E402

APP_ROLE = "em_app"


def schema_of(slug: str) -> str:
    return "upload_" + up.check_slug(slug)


def load(conn, slug: str, report: up.Report, *, replace: bool = False, app_role: str = APP_ROLE) -> dict:
    """Create the schema and load the validated readings, in one transaction. `report` must be a clean `validate_folder`."""
    from psycopg import sql
    from psycopg.types.json import Jsonb
    import pandas as pd
    if not report.ok:
        raise ValueError("the folder has problems: nothing is loaded")
    schema = schema_of(slug)
    if conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (app_role,)).fetchone() is None:
        raise SystemExit(f"BLOCKED: the database role {app_role} does not exist: run `python scripts/db/load_testbed.py "
                         "--ensure-passwords` and scripts/up.ps1 -Dataset testbed once (they create the service roles)")
    conn.execute((HERE / "upload.sql").read_text(encoding="utf-8"))
    exists = conn.execute("SELECT 1 FROM information_schema.schemata WHERE schema_name = %s", (schema,)).fetchone()
    known = conn.execute("SELECT 1 FROM datasets.upload_registry WHERE id = %s", (slug,)).fetchone()
    if exists and not replace:
        raise SystemExit(f"REFUSED: schema {schema} already exists: pass --replace to load over it")
    if exists and not known:
        raise SystemExit(f"REFUSED: schema {schema} exists but is not a registered upload: not touching it")
    frames = [f.rename_axis("ts").reset_index().assign(house_id=h) for h, f in report.frames.items()]
    data = pd.concat(frames, ignore_index=True)
    cols = ["house_id", "ts", *[c for c in up.READING_COLUMNS if c in data.columns]]
    ident = sql.Identifier
    with conn.transaction(), conn.cursor() as cur:
        if exists:
            cur.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(ident(schema)))
        cur.execute(sql.SQL("CREATE SCHEMA {}").format(ident(schema)))
        reading_cols = sql.SQL(", ").join(
            sql.SQL("{} {}").format(ident(c), sql.SQL("text" if c in up.TEXT_COLUMNS else "double precision"))
            for c in up.READING_COLUMNS)
        cur.execute(sql.SQL("CREATE TABLE {} (house_id text NOT NULL, ts timestamptz NOT NULL, {}, "
                            "PRIMARY KEY (house_id, ts))").format(ident(schema, "readings"), reading_cols))
        boundary_cols = sql.SQL(", ").join(sql.SQL("{} double precision").format(ident(c)) for c in up.BOUNDARY_COLUMNS)
        cur.execute(sql.SQL("CREATE TABLE {} (ts timestamptz PRIMARY KEY, {})").format(ident(schema, "boundary"), boundary_cols))
        cur.execute(sql.SQL("CREATE TABLE {} (house_id text PRIMARY KEY)").format(ident(schema, "houses")))
        lt._copy_frame(cur, f"{schema}.readings", data, cols)
        lt._copy_frame(cur, f"{schema}.houses", pd.DataFrame({"house_id": sorted(report.frames)}), ["house_id"])
        cur.execute(sql.SQL("REVOKE ALL ON SCHEMA {} FROM PUBLIC").format(ident(schema)))
        cur.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(ident(schema), ident(app_role)))
        cur.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA {} TO {}").format(ident(schema), ident(app_role)))
        cur.execute("INSERT INTO datasets.upload_registry (id, loaded_at, houses, row_count, first_ts, last_ts) "
                    "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET loaded_at = excluded.loaded_at, "
                    "houses = excluded.houses, row_count = excluded.row_count, first_ts = excluded.first_ts, "
                    "last_ts = excluded.last_ts",
                    (slug, datetime.now(timezone.utc), Jsonb(sorted(report.frames)), report.rows,
                     report.first.to_pydatetime(), report.last.to_pydatetime()))
    return {"schema": schema, "status": "replaced" if exists else "loaded", "rows": report.rows,
            "houses": len(report.frames)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--id", required=True, help="the dataset's slug, [a-z0-9_]{1,24}: it names the schema upload_<id>")
    ap.add_argument("--csv-dir", required=True, type=Path, help="a folder with one <house_id>.csv per house")
    ap.add_argument("--replace", action="store_true", help="load over an existing upload of the same id")
    ap.add_argument("--env-file", default=None)
    a = ap.parse_args(argv)
    try:
        schema_of(a.id)
    except ValueError as exc:
        print(f"REFUSED: {exc}")
        return 2
    try:
        cfg = load_dataset_config(str(CONFIGS / "dataset_testbed.yaml"))
        houses, pv = up.topology(cfg)
    except FileNotFoundError as exc:
        raise SystemExit(f"BLOCKED: the topology (the v4 house inventory) is not laid out: {exc.filename}; run "
                         "`python -m energymind_services.data.v4_setup` first (scripts/up.ps1 does)")
    report = up.validate_folder(a.csv_dir, houses, pv, cfg["grid"]["timezone"])
    if not report.ok:
        print(f"{len(report.problems)} problem(s) in {a.csv_dir}: nothing was loaded")
        for p in report.problems:
            print(f"  - {p}")
        return 1
    print(f"the folder is valid: {len(report.frames)} houses, {report.rows} rows, {report.first} to {report.last}")
    env = lt.read_env(lt.find_env_file(a.env_file))
    if not env.get("POSTGRES_DSN"):
        raise SystemExit("BLOCKED: POSTGRES_DSN is not set (.env, or the environment); is the compose stack up?")
    import psycopg
    with psycopg.connect(env["POSTGRES_DSN"], autocommit=True, connect_timeout=15) as conn:
        res = load(conn, a.id, report, replace=a.replace)
    out = CONFIGS / f"dataset_upload_{a.id}.yaml"
    out.write_text(up.render_config(a.id, report.first, report.last), encoding="utf-8", newline="\n")
    print(f"upload {res['status']}: schema {res['schema']}, {res['houses']} houses, {res['rows']} rows; "
          f"SELECT granted to {APP_ROLE} only")
    print(f"wrote {out.relative_to(REPO)} (git-ignored)")
    print(f"switch the stack:  scripts/up.ps1 -Dataset upload:{a.id}    (up.sh: --dataset upload:{a.id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
