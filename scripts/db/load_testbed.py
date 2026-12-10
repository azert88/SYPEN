"""Load the jury testbed into the compose PostgreSQL (database energymind). Idempotent.

    python scripts/db/load_testbed.py [--data services/data/testbed] [--env-file .env] [--force]
    python scripts/db/load_testbed.py --ensure-passwords          # only generate the two role passwords into .env
    python scripts/db/load_testbed.py --calendar-only             # only (re)load the maintenance calendar

What it does, in order:
  1. applies scripts/db/testbed.sql (schemas, tables, the roles em_app and em_inspector with their passwords from
     EM_APP_DB_PASSWORD / EM_INSPECTOR_DB_PASSWORD, and the privileges that keep testbed_truth from em_app);
  2. compares the folder's manifest hash with the one in the database: equal = nothing to do; different (or --force) =
     the dataset is REPLACED, in one transaction (a reader sees the old testbed or the new one, never half);
  3. bulk-loads readings, boundary, houses, the truth and the manifest with COPY;
  4. replaces testbed.maintenance_calendar with the calendar rows inside the testbed's segments (the readings untouched).

Connects as the database owner (POSTGRES_DSN in .env or the environment). Prints counts, never a credential.
Folder produced by detector/training/scripts/16_build_testbed.py.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "services"))

PW_VARS = ("EM_APP_DB_PASSWORD", "EM_INSPECTOR_DB_PASSWORD")
CALENDAR = REPO / "services" / "data" / "work" / "operations" / "maintenance_calendar.csv"
TABLES = ("testbed.readings", "testbed.boundary", "testbed.houses", "testbed.manifest",
          "testbed_truth.events", "testbed_truth.scenarios")


def find_env_file(explicit: str | None = None) -> Path | None:
    """--env-file, EM_ENV_FILE, else the nearest `.env` above this script (a worktree finds its main checkout's)."""
    for cand in (explicit, os.environ.get("EM_ENV_FILE")):
        if cand:
            return Path(cand)
    for d in [REPO, *REPO.parents]:
        if (d / ".env").is_file():
            return d / ".env"
    return None


def read_env(path: Path | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if path and path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
            if m:
                out[m.group(1)] = m.group(2).strip()
    return {**out, **{k: v for k, v in os.environ.items() if v}}      # the shell wins


def ensure_passwords(path: Path, names: tuple[str, ...] = PW_VARS) -> list[str]:
    """Append (or fill) the role passwords in `.env` when missing, random, without printing them. Returns the names set."""
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    set_now = []
    for name in names:
        m = re.search(rf"(?m)^{name}=(.*)$", text)
        if m and m.group(1).strip():
            continue
        value = secrets.token_hex(12)
        if m:
            text = re.sub(rf"(?m)^{name}=.*$", f"{name}={value}", text)
        else:
            text += ("" if text.endswith("\n") or not text else "\n") + f"{name}={value}\n"
        set_now.append(name)
    if set_now:
        path.write_text(text, encoding="utf-8", newline="\n")
    return set_now


def _copy_frame(cur, table: str, df, columns: list[str]) -> None:
    from psycopg import sql
    q = sql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT csv, NULL '')").format(
        sql.Identifier(*table.split(".")), sql.SQL(", ").join(sql.Identifier(c) for c in columns))
    with cur.copy(q) as cp:
        for i in range(0, len(df), 20000):
            buf = io.StringIO()
            df.iloc[i:i + 20000][columns].to_csv(buf, index=False, header=False, na_rep="")
            cp.write(buf.getvalue().encode("utf-8"))


def _ensure_columns(cur, df, table: str, skip: set[str]) -> list[str]:
    """Columns the frame has and the table lacks are added (a later dataset may carry more); returns the frame's columns."""
    from psycopg import sql
    schema, name = table.split(".")
    cur.execute("SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = %s",
                (schema, name))
    have = {r[0] for r in cur.fetchall()}
    for c in df.columns:
        if c not in have and c not in skip:
            kind = "text" if df[c].dtype == object else "double precision"
            cur.execute(sql.SQL("ALTER TABLE {} ADD COLUMN {} " + kind).format(sql.Identifier(schema, name),
                                                                                sql.Identifier(c)))
    return list(df.columns)


def apply_schema(conn, env: dict[str, str]) -> None:
    from psycopg import sql
    missing = [n for n in PW_VARS if not env.get(n)]
    if missing:
        raise SystemExit(f"BLOCKED: {', '.join(missing)} not set: run scripts/up.ps1 -Dataset testbed (or up.sh), or "
                         "`python scripts/db/load_testbed.py --ensure-passwords`")
    text = (HERE / "testbed.sql").read_text(encoding="utf-8")
    for var, pw in (("app_pw", env["EM_APP_DB_PASSWORD"]), ("inspector_pw", env["EM_INSPECTOR_DB_PASSWORD"])):
        text = text.replace(f":'{var}'", sql.Literal(pw).as_string(conn))
    conn.execute(text)


def load(conn, folder: Path, *, force: bool) -> dict:
    from psycopg.types.json import Jsonb
    from energymind_services.data import testbed as tb
    bed = tb.read(folder)
    man = bed.manifest
    with conn.cursor() as cur:
        cur.execute("SELECT content_hash FROM testbed.manifest WHERE dataset = %s", (man["dataset"],))
        row = cur.fetchone()
    if row and row[0] == man["content_hash"] and not force:
        return {"status": "unchanged", "hash": man["content_hash"]}
    with conn.transaction(), conn.cursor() as cur:
        replaced = bool(row)
        cur.execute("TRUNCATE " + ", ".join(TABLES))
        cols = _ensure_columns(cur, bed.readings, "testbed.readings", set())
        _copy_frame(cur, "testbed.readings", bed.readings, cols)
        _copy_frame(cur, "testbed.boundary", bed.boundary, _ensure_columns(cur, bed.boundary, "testbed.boundary", set()))
        _copy_frame(cur, "testbed.houses", bed.houses, ["house_id", "type", "tier", "primary_scenario"])
        ev = bed.events.copy()
        ev["snr_est"], ev["amplitude"] = ev["snr_est"].astype(float), ev["amplitude"].astype(float)
        _copy_frame(cur, "testbed_truth.events", ev, list(ev.columns))
        for s in bed.scenarios:
            cur.execute(
                "INSERT INTO testbed_truth.scenarios (id, tier, house, houses, title, description, window_start, "
                "window_end, stream_start, expected_family, expected_cause, expected_action_ids, value_drivers, "
                "event_ids, composition) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (s["id"], s["tier"], s["house"], Jsonb(s["houses"]), s["title"], s["description"], s["window"]["start"],
                 s["window"]["end"], s["stream_start"], s["expected_family"], s["expected_cause"],
                 Jsonb(s["expected_action_ids"]), Jsonb(s["value_drivers"]), Jsonb(s["event_ids"]),
                 s.get("composition")))
        cur.execute(
            "INSERT INTO testbed.manifest (dataset, houses, steps_per_house, row_count, seed, step_minutes, segments, "
            "catalogue, created_at, content_hash) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (man["dataset"], Jsonb(man["houses"]), man["steps_per_house"], man["rows"], man["seed"],
             man["step_minutes"], Jsonb(man["segments"]), Jsonb(man["catalogue"]), man["created_at"],
             man["content_hash"]))
    return {"status": "replaced" if replaced else "loaded", "hash": man["content_hash"]}


def load_calendar(conn, csv: Path, folder: Path) -> int:
    """Replace testbed.maintenance_calendar with the rows of `csv` (services/scripts/build_maintenance_calendar.py)
    that overlap one of the testbed's segments (manifest.json): the readings are not touched. Returns the row count."""
    import pandas as pd
    from energymind_services.settings import CONFIGS, load_dataset_config
    tz = load_dataset_config(str(CONFIGS / "dataset_testbed.yaml"))["grid"]["timezone"]
    segs = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["segments"]
    cal = pd.read_csv(csv, parse_dates=["start", "end"])
    cal["start_ts"], cal["end_ts"] = cal["start"].dt.tz_localize(tz), cal["end"].dt.tz_localize(tz)
    inside = pd.Series(False, index=cal.index)
    for s in segs:            # `to` is the segment's last step, inclusive
        inside |= (cal["start_ts"] <= pd.Timestamp(s["to"])) & (cal["end_ts"] > pd.Timestamp(s["from"]))
    cal = cal[inside]
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM testbed.maintenance_calendar")
        _copy_frame(cur, "testbed.maintenance_calendar", cal, ["ref", "house_id", "start_ts", "end_ts", "kind"])
    return len(cal)


def counts(conn) -> dict[str, int]:
    out = {}
    with conn.cursor() as cur:
        for t in TABLES:
            cur.execute(f"SELECT count(*) FROM {t}")
            out[t] = cur.fetchone()[0]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=REPO / "services" / "data" / "testbed")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--force", action="store_true", help="replace the dataset even when the hash is unchanged")
    ap.add_argument("--ensure-passwords", action="store_true")
    ap.add_argument("--calendar", type=Path, default=CALENDAR)
    ap.add_argument("--calendar-only", action="store_true", help="load only the maintenance calendar")
    a = ap.parse_args()
    env_path = find_env_file(a.env_file)
    if a.ensure_passwords:
        if env_path is None:
            raise SystemExit("no .env found: pass --env-file")
        done = ensure_passwords(env_path)
        print("generated " + ", ".join(done) if done else "the role passwords are already set")
        return 0
    env = read_env(env_path)
    if not env.get("POSTGRES_DSN"):
        raise SystemExit("BLOCKED: POSTGRES_DSN is not set (.env, or the environment); is the compose stack up?")
    data = a.data if a.data.is_absolute() else Path.cwd() / a.data
    if not (data / "manifest.json").exists():
        data = a.data if (a.data / "manifest.json").exists() else REPO / "services" / "data" / "testbed"
    if not (data / "manifest.json").exists():
        raise SystemExit(f"no testbed folder at {data}: run detector/training/scripts/16_build_testbed.py first")
    import psycopg
    with psycopg.connect(env["POSTGRES_DSN"], autocommit=True, connect_timeout=15) as conn:
        apply_schema(conn, env)
        if not a.calendar_only:
            res = load(conn, data, force=a.force)
            print(f"testbed {res['status']} (hash {res['hash'][:16]})")
            for t, n in counts(conn).items():
                print(f"  {t:28s} {n:>9d}")
        if a.calendar.exists():
            print(f"  {'testbed.maintenance_calendar':28s} {load_calendar(conn, a.calendar, data):>9d}")
        elif a.calendar_only:
            raise SystemExit(f"no calendar at {a.calendar}: run services/scripts/build_maintenance_calendar.py first")
        else:
            print(f"no maintenance calendar at {a.calendar} (services/scripts/build_maintenance_calendar.py): not loaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
