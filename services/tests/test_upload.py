"""Bring your own data (data/upload.py, data/datasets.py `upload:<slug>`, scripts/db/load_upload.py).

The core needs no database: a folder of per-house CSVs is validated and EVERY problem is reported at once, a truth
column is refused, the slug rules hold, `upload:<slug>` resolves to a config that extends the testbed's, and
PostgresSource still refuses any relation in `testbed_truth`. One live test (skipped without EM_TEST_PG_DSN, the pattern
of knowledge/tests/test_vaultstore.py) loads a tiny folder into a throwaway schema and reads it back as a throwaway role:

    set EM_TEST_PG_DSN=postgresql://energymind:<POSTGRES_PASSWORD>@127.0.0.1:5432/energymind
"""
from __future__ import annotations

import copy
import importlib.util
import os
import re
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energymind_services.data import testbed_db
from energymind_services.data import upload as up
from energymind_services.data.datasets import config_name
from energymind_services.data.feeder_data import FeederData
from energymind_services.data.sources import GroundTruthRefused, PostgresSource
from energymind_services.settings import CONFIGS, load_dataset_config

REPO = Path(__file__).resolve().parents[2]
TZ = "Africa/Tunis"
HOUSES = ["h1", "h2", "h3"]
PV = {"h2"}
DAYS = 31
STEP = pd.Timedelta(minutes=15)


def make_folder(path: Path, houses=HOUSES, pv=PV, days=DAYS) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    idx = pd.date_range("2018-03-01", periods=days * 96, freq="15min")
    for k, h in enumerate(houses):
        cols = {c: 10.0 * (k + 1) + np.arange(len(idx)) % 7 for c in up.READING_COLUMNS[:22]}
        if h in pv:
            cols["P_PV_W"] = np.arange(len(idx)) % 5 * 1.0
            cols["inverter_status"] = "inverting"
        df = pd.DataFrame(cols)
        df.insert(0, "timestamp", idx.strftime("%Y-%m-%d %H:%M:%S"))
        df.to_csv(path / f"{h}.csv", index=False)
    return path


def edit(folder: Path, house: str, fn) -> None:
    p = folder / f"{house}.csv"
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    fn(df).to_csv(p, index=False)


def check(folder: Path, houses=HOUSES, pv=PV) -> up.Report:
    return up.validate_folder(folder, houses, pv, TZ)


@pytest.fixture
def folder(tmp_path):
    return make_folder(tmp_path / "up")


# ------------------------------------------------------------------------------------------------- validation
def test_a_valid_folder_passes_and_keeps_its_readings(folder):
    rep = check(folder)
    assert rep.ok and rep.problems == []
    assert sorted(rep.frames) == HOUSES and rep.rows == 3 * DAYS * 96
    assert str(rep.frames["h1"].index.tz) == TZ and rep.first == pd.Timestamp("2018-03-01", tz=TZ)
    assert rep.last == rep.first + (DAYS * 96 - 1) * STEP
    assert rep.frames["h2"]["inverter_status"].iloc[0] == "inverting" and rep.frames["h1"]["P_TOT"].dtype == float


def test_every_problem_is_reported_at_once_with_its_file_and_row(folder):
    edit(folder, "h1", lambda d: d.drop(columns="Q_2").assign(mystery="1").assign(P_1=lambda x: x.P_1.where(x.index != 5, "abc")))
    def h2(d):
        d.loc[10, "timestamp"] = "not-a-date"
        d.loc[20, "timestamp"] = d.loc[19, "timestamp"]       # a repeat: not strictly increasing
        return d.drop(columns="P_PV_W")
    edit(folder, "h2", h2)
    edit(folder, "h3", lambda d: d.drop(index=range(100, 104)).reset_index(drop=True))     # four missing steps
    (folder / "h9.csv").write_text((folder / "h1.csv").read_text())
    rep = check(folder, [*HOUSES, "h4"])
    text = "\n".join(rep.problems)
    assert not rep.ok and rep.frames == {}
    for expected in ("h1.csv: missing column(s) Q_2", "h1.csv: unknown column(s) mystery",
                     "h1.csv: row 7: column P_1 is not numeric", "h2.csv: row 12: unparsable timestamp",
                     "h2.csv: row 22: timestamps are not strictly increasing", "h2.csv: missing column(s) P_PV_W",
                     "h3.csv: 1 gap(s)", "4 missing step(s)", "h4: no file h4.csv", "h9.csv: h9 is not a house"):
        assert expected in text, f"{expected!r} not in:\n{text}"
    assert all(re.match(r"\S+: ", p) for p in rep.problems)        # a plain sentence with its file in front


def test_a_timestamp_off_the_quarter_hour_or_with_an_offset_is_named(folder):
    def f(d):
        d.loc[3, "timestamp"] = "2018-03-01 00:50:00"
        d.loc[4, "timestamp"] = "2018-03-01 01:00:00+01:00"
        return d
    edit(folder, "h1", f)
    text = "\n".join(check(folder).problems)
    assert "h1.csv: row 5: timestamp is not on the 15-minute grid" in text
    assert "h1.csv: row 6: unparsable timestamp" in text


def test_fewer_than_28_days_of_history_is_refused(tmp_path):
    rep = check(make_folder(tmp_path / "short", days=20))
    assert not rep.ok and any("holds 19 days" in p and "28 days of history" in p for p in rep.problems)
    assert len(rep.problems) == 3                      # one per house: all three reported, not only the first


def test_houses_must_cover_the_same_period(folder):
    edit(folder, "h3", lambda d: d.iloc[:-96])
    assert any("h3.csv: covers" in p and "same period" in p for p in check(folder).problems)


def test_a_pv_house_needs_its_pv_power(folder):
    edit(folder, "h2", lambda d: d.drop(columns="P_PV_W"))
    assert check(folder).problems == ["h2.csv: missing column(s) P_PV_W (a PV house also needs P_PV_W)."]
    assert check(folder, pv=set()).ok                     # a house with no PV does not


@pytest.mark.parametrize("column", ["anomaly_label", "ground_truth_fault", "event_id", "is_injected", "Label"])
def test_a_truth_column_is_refused_with_that_sentence(folder, column):
    edit(folder, "h1", lambda d: d.assign(**{column: "0"}))
    rep = check(folder)
    assert not rep.ok and rep.frames == {}
    (problem,) = rep.problems                          # refused, and not also counted as an unknown column
    assert problem.startswith("h1.csv:") and column in problem and "there is no answer key" in problem and "R10" in problem


def test_an_empty_or_missing_folder_is_a_problem_not_a_crash(tmp_path):
    assert "not a folder" in check(tmp_path / "nope").problems[0]
    (tmp_path / "empty").mkdir()
    assert any("no .csv file" in p for p in check(tmp_path / "empty").problems)


def test_readings_columns_are_the_testbed_tables_columns():
    sql = (REPO / "scripts" / "db" / "testbed.sql").read_text(encoding="utf-8")
    body = sql.split("CREATE TABLE IF NOT EXISTS testbed.readings (")[1].split("PRIMARY KEY")[0]
    cols = re.findall(r'^\s+"([^"]+)" (double precision|text)', body, re.M)
    assert tuple(c for c, _ in cols) == up.READING_COLUMNS
    assert {c for c, t in cols if t == "text"} == up.TEXT_COLUMNS
    body = sql.split("CREATE TABLE IF NOT EXISTS testbed.boundary (")[1].split(");")[0]
    assert tuple(re.findall(r'^\s+"?([A-Za-z_]+)"? double precision', body, re.M)) == up.BOUNDARY_COLUMNS


def test_with_no_transformer_meter_the_stream_spans_the_houses():
    from types import SimpleNamespace
    from energymind_services.detector.runtime.raw_stream import RawStreamSource
    src = RawStreamSource.__new__(RawStreamSource)
    t = pd.date_range("2018-03-01", periods=4, freq="15min")
    src._trafo, src._houses = pd.DataFrame({"timestamp": pd.DatetimeIndex([])}), {"h1": pd.DataFrame({"timestamp": t})}
    src.measured = SimpleNamespace(nodes=["h1"], source=SimpleNamespace())
    assert src.span() == (t[0], t[-1])


def test_the_topology_is_the_inventory_of_the_dataset():
    cfg = load_dataset_config(str(CONFIGS / "dataset_testbed.yaml"))
    try:
        houses, pv = up.topology(cfg)
    except FileNotFoundError:
        pytest.skip("the v4 inventory is not laid out (python -m energymind_services.data.v4_setup)")
    assert len(houses) == 13 and houses[0] == "house_01" and pv and pv < set(houses)


# --------------------------------------------------------------------------------------------------- the slug
@pytest.mark.parametrize("slug", ["a", "acme_2026", "x" * 24, "0"])
def test_good_slugs(slug):
    assert up.check_slug(slug) == slug


@pytest.mark.parametrize("slug", ["", "Acme", "has-dash", "has space", "x" * 25, "a;drop", "é", "a.b", "upload:a"])
def test_bad_slugs(slug):
    with pytest.raises(ValueError, match="1 to 24"):
        up.check_slug(slug)


# ------------------------------------------------------------------ upload:<slug> and the config it writes
@pytest.fixture
def config(request):
    """A generated config in services/configs (git-ignored), removed afterwards."""
    slug = "t_" + uuid.uuid4().hex[:8]
    first = pd.Timestamp("2018-03-01 00:00")
    path = CONFIGS / f"dataset_upload_{slug}.yaml"
    path.write_text(up.render_config(slug, first, first + pd.Timedelta(days=31) - STEP), encoding="utf-8")
    yield slug, path
    path.unlink(missing_ok=True)
    load_dataset_config.cache_clear()


def test_upload_slug_resolves_in_datasets(config):
    slug, path = config
    assert config_name(f"upload:{slug}") == f"configs/dataset_upload_{slug}.yaml" and path.exists()


def test_upload_names_are_checked_in_datasets():
    with pytest.raises(ValueError, match="1 to 24"):
        config_name("upload:Bad-Slug")
    with pytest.raises(ValueError, match="load the data first"):
        config_name("upload:never_loaded_xyz")
    with pytest.raises(ValueError, match="upload:<slug>"):
        config_name("nope")


def test_the_config_is_the_testbeds_on_the_uploads_schema_without_scenarios(config):
    slug, path = config
    cfg = load_dataset_config(str(path))
    pg = cfg["measured"]["postgres"]
    assert cfg["measured"]["format"] == "postgres" and cfg["name"] == f"dataset-upload-{slug}"
    assert [pg[k] for k in ("readings", "boundary", "houses")] == [f"upload_{slug}.{t}" for t in ("readings", "boundary", "houses")]
    assert pg["dsn_role"] == "em_app" and "testbed_truth.*" in cfg["never_read"]       # the truth firewall is inherited
    assert not cfg["boundary"].get("map") and not cfg["boundary"].get("simulated")
    assert cfg["calibration"]["dir"] == "data/work/calibration-testbed"
    assert cfg["replay"]["live_range"] == {"from": "2018-03-29T00:00", "to": "2018-04-01T00:00"}      # after the 28 days of history
    assert cfg["replay"]["blocks"] == [{"block": 1, "from": "2018-03-29T00:00", "to": "2018-04-01T00:00"}]
    assert testbed_db.serves_testbed(cfg) is False and testbed_db.serves_testbed(load_dataset_config(str(CONFIGS / "dataset_testbed.yaml")))


class MiniReader:
    """What PgReader gives, from the validated frames: one reading table, no boundary rows."""

    def __init__(self, frames):
        self.frames = {h: f.tz_convert("UTC") for h, f in frames.items()}

    def nodes(self):
        return sorted(self.frames)

    def house(self, node):
        return self.frames[node].copy()

    def boundary(self):
        return pd.DataFrame(index=next(iter(self.frames.values())).index)

    def bounds(self):
        i = next(iter(self.frames.values())).index
        return i.min(), i.max()

    def off_grid(self, origin, step_seconds):
        return 0


def test_feeder_data_serves_an_upload_with_no_transformer_meter(config, folder, monkeypatch):
    slug, path = config
    rep = check(folder)
    monkeypatch.setattr(testbed_db, "PgReader", lambda *a, **k: MiniReader(rep.frames))
    monkeypatch.setattr(testbed_db, "role_dsn", lambda role: "postgresql://unused")
    cfg = copy.deepcopy(load_dataset_config(str(path)))
    fd = FeederData(cfg, folder, pd.DataFrame({"house_id": HOUSES, "has_pv": [0, 1, 0]}))
    assert isinstance(fd.source, PostgresSource) and fd.has_upstream is False and fd.source.boundary_raw() is None
    f = fd.frame("h1")
    assert f["p"].notna().all() and len(f) == DAYS * 96 and str(f.index.tz) == TZ
    assert fd.source.relations["readings"] == f"upload_{slug}.readings"


def test_a_site_without_a_calendar_says_so(config, folder, monkeypatch):
    slug, path = config
    rep = check(folder)
    monkeypatch.setattr(testbed_db, "PgReader", lambda *a, **k: MiniReader(rep.frames))
    monkeypatch.setattr(testbed_db, "role_dsn", lambda role: "postgresql://unused")
    fd = FeederData(copy.deepcopy(load_dataset_config(str(path))), folder, pd.DataFrame({"house_id": HOUSES, "has_pv": [0, 1, 0]}))
    at = pd.Timestamp("2018-03-02 11:00", tz=TZ)
    assert fd.calendar is None and fd.maintenance("h1", at, at + STEP) is None


def test_no_scenarios_for_an_upload_replay_inspection_and_the_picker(config, monkeypatch):
    from fastapi.testclient import TestClient
    from energymind_services.replay.app import create_app
    slug, path = config
    monkeypatch.setenv("EMS_DATASET_CONFIG", str(path))
    monkeypatch.setenv("EMS_ADMIN_KEY", "admin-k")
    load_dataset_config.cache_clear()
    monkeypatch.setattr(testbed_db, "catalogue", lambda dsn: pytest.fail("an upload never reads the testbed's catalogue"))
    c = TestClient(create_app())
    h = {"X-API-Key": "admin-k"}
    assert c.get("/v1/replay/scenarios", headers=h).status_code == 404
    assert c.get("/v1/replay/houses", headers=h).status_code == 404


# --------------------------------------------------------------------------------------------------- rule R10
@pytest.mark.parametrize("relation", ["testbed_truth.events", "testbed_truth.scenarios", "TESTBED_TRUTH.hard_negative_windows"])
def test_postgres_source_refuses_the_truth_in_an_upload_config_too(config, relation):
    slug, path = config
    cfg = copy.deepcopy(load_dataset_config(str(path)))
    for key in ("readings", "boundary", "houses"):
        bad = copy.deepcopy(cfg)
        bad["measured"]["postgres"][key] = relation
        with pytest.raises(GroundTruthRefused):
            PostgresSource(bad, Path("."), set(), reader=MiniReader({"h1": pd.DataFrame(index=pd.date_range("2018-03-01", periods=2, freq="15min", tz=TZ))}))


# ------------------------------------------------------------------------------- the real database, if given
PG = os.environ.get("EM_TEST_PG_DSN")


def _role_dsn(base: str, role: str, pw: str) -> str:
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    return make_conninfo(**{**conninfo_to_dict(base), "user": role, "password": pw})


@pytest.mark.skipif(not PG, reason="EM_TEST_PG_DSN not set")
def test_live_load_reads_back_as_the_app_role_and_nobody_else_can(tmp_path):
    import psycopg
    spec = importlib.util.spec_from_file_location("load_upload", REPO / "scripts" / "db" / "load_upload.py")
    lu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lu)
    tag = uuid.uuid4().hex[:8]
    slug, app, other, pw = f"t_{tag}", f"em_app_t_{tag}", f"em_other_t_{tag}", "pw" + uuid.uuid4().hex
    rep = check(make_folder(tmp_path / "up", houses=["h1", "h2"], pv={"h2"}, days=30), ["h1", "h2"], {"h2"})
    assert rep.ok
    with psycopg.connect(PG, autocommit=True) as owner:
        for r in (app, other):
            owner.execute(f'CREATE ROLE "{r}" LOGIN PASSWORD \'{pw}\'')
        try:
            res = lu.load(owner, slug, rep, app_role=app)
            assert res == {"schema": f"upload_{slug}", "status": "loaded", "rows": rep.rows, "houses": 2}
            with pytest.raises(SystemExit, match="REFUSED"):                      # an existing schema, no --replace
                lu.load(owner, slug, rep, app_role=app)
            assert lu.load(owner, slug, rep, replace=True, app_role=app)["status"] == "replaced"      # idempotent
            reg = owner.execute("SELECT houses, row_count, first_ts, last_ts FROM datasets.upload_registry WHERE id = %s",
                                (slug,)).fetchone()
            assert reg[0] == ["h1", "h2"] and reg[1] == rep.rows and reg[2] == rep.first.to_pydatetime()
            # the app role reads the upload through PostgresSource, exactly the frames that were validated
            cfg = copy.deepcopy(load_dataset_config())
            cfg["measured"] = {"format": "postgres", "postgres": {}}
            reader = testbed_db.PgReader(_role_dsn(PG, app, pw), f"upload_{slug}.readings", f"upload_{slug}.boundary",
                                         f"upload_{slug}.houses")
            src = PostgresSource(cfg, Path("."), set(), reader=reader)
            assert src.nodes() == ["h1", "h2"] and src.span() == (rep.first, rep.last)
            got = src.raw("h2")
            pd.testing.assert_series_equal(got["P_TOT"], rep.frames["h2"]["P_TOT"], check_freq=False, check_names=False)
            assert "P_PV_W" in got.columns and "P_PV_W" not in src.raw("h1").columns
            # nobody else: another role, and the app role on the registry
            with psycopg.connect(_role_dsn(PG, other, pw), autocommit=True) as c, pytest.raises(psycopg.errors.InsufficientPrivilege):
                c.execute(f'SELECT 1 FROM "upload_{slug}".readings')
            with psycopg.connect(_role_dsn(PG, app, pw), autocommit=True) as c:
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    c.execute("SELECT 1 FROM datasets.upload_registry")
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    c.execute(f'DELETE FROM "upload_{slug}".readings')
        finally:
            owner.execute(f'DROP SCHEMA IF EXISTS "upload_{slug}" CASCADE')
            owner.execute("DELETE FROM datasets.upload_registry WHERE id = %s", (slug,))
            for r in (app, other):
                owner.execute(f'DROP ROLE IF EXISTS "{r}"')
