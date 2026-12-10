"""PostgresSource (measured.format: postgres): the jury testbed served to FeederData exactly as the CSV source serves v4.

Two layers. An in-memory fake reader covers what must hold whatever the database says: rule R10 refusal of any relation in
testbed_truth, the visitor's overlay, a regular tz-aware index, the reference readings. The contract tests then run
against the real PostgreSQL of the compose stack when it is reachable and the testbed is loaded (they skip, with the
reason, when it is not): the same frames as the CSV source, and em_app can never read the answer key.
"""
from __future__ import annotations

import copy
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energymind_services.data import testbed_db
from energymind_services.data.feeder_data import FeederData
from energymind_services.data.overlay import OverlayStore
from energymind_services.data.sources import GroundTruthRefused, PostgresSource, SourceError, guard_relation, open_source
from energymind_services.settings import load_dataset_config

REPO = Path(__file__).resolve().parents[2]
TZ = "Africa/Tunis"
T0 = pd.Timestamp("2018-02-12 00:00", tz=TZ)
STEP = pd.Timedelta(minutes=15)
CFG = load_dataset_config()
MAP = {"v_l1": ["U_1", "v", "L1", "V"], "p": ["P_TOT", "p", "total", "W"]}


class FakeReader:
    """What PgReader gives, from frames in memory. Segments with a gap between them, like the testbed's blocks."""

    def __init__(self, nodes=("n1", "n2"), seg=8, gap=5, boundary=True, off_grid=0):
        idx = pd.DatetimeIndex(list(pd.date_range(T0, periods=seg, freq=STEP)) +
                               list(pd.date_range(T0 + (seg + gap) * STEP, periods=seg, freq=STEP))).tz_convert("UTC")
        self._nodes, self._off = list(nodes), off_grid
        self.frames = {}
        for k, n in enumerate(nodes):
            df = pd.DataFrame({"U_1": 230.0 + np.arange(len(idx)), "P_TOT": 100.0 * (k + 1) + np.arange(len(idx)),
                               "check_meter_energy_kwh": 0.1 * (k + 1),
                               "P_PV_W": np.nan if n == "n1" else 5.0}, index=idx)
            self.frames[n] = df
        self.bnd = pd.DataFrame({"transformer_P_kw": 40.0 + np.arange(len(idx)), "other_feeders_P_kw": 30.0,
                                 "transformer_loading_percent": 50.0}, index=idx) if boundary else pd.DataFrame(index=idx)
        self.queries = 0

    def nodes(self):
        return sorted(self._nodes)

    def house(self, node):
        self.queries += 1
        return self.frames[node].copy()

    def boundary(self):
        return self.bnd.copy()

    def bounds(self):
        i = self.frames[self._nodes[0]].index
        return (i.min(), i.max()) if len(i) else None

    def off_grid(self, origin, step_seconds):
        return self._off


def cfg_for(**pg) -> dict:
    cfg = copy.deepcopy(CFG)
    cfg["measured"] = {"format": "postgres", "postgres": {"reference_columns": ["check_meter_energy_kwh"], **pg}}
    cfg["never_read"] = [*cfg.get("never_read", []), "testbed_truth.*", "*testbed_truth*"]
    return cfg


def source(reader=None, columns=frozenset({"U_1", "P_TOT"}), bcols=frozenset(), **pg) -> PostgresSource:
    return PostgresSource(cfg_for(**pg), Path("."), set(columns), frozenset(bcols), reader=reader or FakeReader())


# ----------------------------------------------------------------------------------------------- rule R10
@pytest.mark.parametrize("relation", ["testbed_truth.events", "testbed_truth.scenarios", '"testbed_truth"."events"',
                                      "TESTBED_TRUTH.hard_negative_windows", "other.ground_truth_events",
                                      "public.testbed_truth_copy"])
def test_a_relation_of_the_truth_is_refused_wherever_it_is_configured(relation):
    for key in ("readings", "boundary", "houses"):
        with pytest.raises(GroundTruthRefused):
            source(**{key: relation})


def test_the_floor_refuses_even_when_never_read_is_empty():
    cfg = cfg_for(readings="testbed_truth.events")
    cfg["never_read"] = []
    with pytest.raises(GroundTruthRefused):
        PostgresSource(cfg, Path("."), set(), reader=FakeReader())


def test_never_read_patterns_apply_to_relations():
    cfg = cfg_for(readings="staging.labels_of_houses")
    cfg["never_read"] = ["*labels*"]
    with pytest.raises(GroundTruthRefused, match="never_read"):
        PostgresSource(cfg, Path("."), set(), reader=FakeReader())


def test_a_relation_must_be_schema_qualified():
    for bad in ("readings", "a.b.c", ".x", "x."):
        with pytest.raises(SourceError, match="schema.table"):
            guard_relation(bad, {})


def test_the_default_dataset_config_names_the_truth_in_never_read():
    cfg = load_dataset_config(str(Path(__file__).resolve().parents[1] / "configs" / "dataset_testbed.yaml"))
    assert "testbed_truth.*" in cfg["never_read"] and "*ground_truth*" in cfg["never_read"]
    assert cfg["measured"]["format"] == "postgres"
    assert all("testbed_truth" not in v for v in cfg["measured"]["postgres"].values() if isinstance(v, str))


# ------------------------------------------------------------------------------------- the frames it serves
def test_raw_is_tz_aware_sorted_and_regular_with_the_gap_as_nan_rows():
    s = source()
    raw = s.raw("n1")
    assert str(raw.index.tz) == TZ and raw.index.is_monotonic_increasing and raw.index.is_unique
    assert pd.Series(raw.index).diff().dropna().eq(STEP).all()          # regular: every step is there
    held = raw["P_TOT"].notna()
    assert held.sum() == 16 and len(raw) == 8 + 5 + 8
    assert raw.loc[T0 + 9 * STEP, ["U_1", "P_TOT"]].isna().all()       # a step between blocks is NaN at its own time
    assert raw.loc[T0, "U_1"] == 230.0 and raw.loc[T0 + 13 * STEP, "U_1"] == 238.0     # nothing shifted


def test_a_column_the_house_lacks_is_absent_not_nan():
    s = source()
    assert "P_PV_W" not in s.raw("n1").columns and "P_PV_W" in s.raw("n2").columns


def test_nodes_and_unknown_node():
    s = source()
    assert s.nodes() == ["n1", "n2"]
    with pytest.raises(KeyError):
        s.raw("nope")


def test_references_come_from_the_readings_as_stored():
    ref = source().references("n2")
    assert list(ref.columns) == ["check_meter_energy_kwh"] and str(ref.index.tz) == TZ and len(ref) == 16


def test_boundary_columns_are_served_on_the_same_regular_index():
    s = source(bcols={"transformer_P_kw", "other_feeders_P_kw"})
    b = s.boundary_raw()
    assert list(b.columns) == ["other_feeders_P_kw", "transformer_P_kw"] and len(b) == 21
    assert b["transformer_P_kw"].iloc[8] != b["transformer_P_kw"].iloc[8]          # NaN in the gap
    assert len(s.boundary_table()) == 16 and "transformer_loading_percent" in s.boundary_table().columns


def test_a_missing_boundary_column_is_refused_by_name():
    with pytest.raises(SourceError, match="transformer_Q_kvar"):
        source(bcols={"transformer_Q_kvar"})


def test_no_boundary_declared_gives_none():
    assert source().boundary_raw() is None


def test_rows_off_the_grid_are_refused():
    with pytest.raises(SourceError, match="3 rows are off"):
        source(reader=FakeReader(off_grid=3))


def test_an_empty_relation_says_to_load_the_testbed():
    r = FakeReader()
    r.bounds = lambda: None
    with pytest.raises(SourceError, match="load_testbed"):
        source(reader=r)


# ----------------------------------------------------------------------------------------- the overlay
def test_the_visitors_overlay_replaces_the_rows_it_touches_like_the_other_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("EMS_OVERLAY_DIR", str(tmp_path))
    s = source()
    base = s.raw("n1")
    v0 = s.overlay_version()
    OverlayStore(tmp_path).write("n1", pd.DataFrame({"timestamp": [(T0 + STEP).tz_localize(None), (T0 + 2 * STEP).tz_localize(None)],
                                                     "P_TOT": [0.0, 0.0]}), "inj-20260101T000000-aaaa")
    out = s.raw("n1")
    assert out.loc[T0 + STEP, "P_TOT"] == 0.0 and out.loc[T0 + 2 * STEP, "P_TOT"] == 0.0
    assert out.loc[T0, "P_TOT"] == base.loc[T0, "P_TOT"] and out.loc[T0 + 3 * STEP, "P_TOT"] == base.loc[T0 + 3 * STEP, "P_TOT"]
    assert s.raw("n2").loc[T0 + STEP, "P_TOT"] == 201.0          # another house is untouched
    assert s.overlay_version() != v0          # readers drop what they cached under the old version


def test_without_an_overlay_directory_the_version_is_empty(monkeypatch):
    monkeypatch.delenv("EMS_OVERLAY_DIR", raising=False)
    assert source().overlay_version() == ""


# ------------------------------------------------------------ the same frames as the CSV / wide-table sources
def test_feeder_data_over_postgres_gives_the_frames_of_the_wide_table_source(tmp_path, monkeypatch):
    """The contract: swapping the source changes nothing FeederData, the checks and the detector see (the held steps)."""
    reader = FakeReader()
    monkeypatch.setattr(testbed_db, "PgReader", lambda *a, **k: reader)
    monkeypatch.setattr(testbed_db, "role_dsn", lambda role: "postgresql://unused")
    cfg = copy.deepcopy(CFG)
    cfg["channels"] = {"map": MAP, "derived": {}, "net_of_pv": ["p"], "unused_prefixes": [], "unused": []}
    cfg["boundary"] = {"simulated": [], "map": {}}
    inv = pd.DataFrame({"house_id": ["n1", "n2"], "has_pv": [0, 1]})
    wide = pd.concat([f.assign(house_id=n) for n, f in reader.frames.items()]).rename_axis("timestamp").reset_index()
    wide["timestamp"] = wide["timestamp"].dt.tz_convert(TZ).dt.tz_localize(None)
    path = tmp_path / "wide.parquet"
    wide.drop(columns=["P_PV_W"]).to_parquet(path)
    cfg_w = {**copy.deepcopy(cfg), "measured": {"format": "wide_table", "path": str(path), "node_column": "house_id",
                                                "time_column": "timestamp"}}
    cfg_p = {**copy.deepcopy(cfg), "measured": {"format": "postgres", "postgres": {}}}
    fw, fp = FeederData(cfg_w, tmp_path, inv), FeederData(cfg_p, tmp_path, inv)
    assert isinstance(fp.source, PostgresSource) and type(open_source(cfg_p, tmp_path, set(), frozenset())) is PostgresSource
    for n in ("n1", "n2"):
        a, b = fp.frame(n), fw.frame(n)
        held = b["p"].notna()
        pd.testing.assert_frame_equal(a.loc[held.index[held]], b.loc[held], check_freq=False)
        assert str(a.index.tz) == TZ and a.index.is_monotonic_increasing


# ----------------------------------------------------------------------------- DSNs: never a guessed credential
def test_role_dsn_needs_its_own_password_and_never_invents_one():
    env = {"POSTGRES_DSN": "postgresql://energymind:owner@127.0.0.1:5432/energymind"}
    with pytest.raises(testbed_db.DatabaseNotConfigured, match="EM_APP_DB_PASSWORD"):
        testbed_db.role_dsn("em_app", env)
    with pytest.raises(testbed_db.DatabaseNotConfigured, match="EM_INSPECTOR_DB_PASSWORD"):
        testbed_db.role_dsn("em_inspector", env)
    with pytest.raises(testbed_db.DatabaseNotConfigured):
        testbed_db.role_dsn("energymind", env)


def test_role_dsn_takes_host_port_database_from_the_owner_dsn_and_the_role_name_and_password():
    pytest.importorskip("psycopg")
    env = {"POSTGRES_DSN": "postgresql://energymind:owner@db.example:5499/energymind", "EM_APP_DB_PASSWORD": "pw-app"}
    dsn = testbed_db.role_dsn("em_app", env)
    assert "user=em_app" in dsn and "password=pw-app" in dsn and "host=db.example" in dsn and "port=5499" in dsn
    assert "owner" not in dsn and "energymind " not in dsn.replace("dbname=energymind", "")
    assert testbed_db.role_dsn("em_app", {**env, "EMS_PG_APP_DSN": "postgresql://ready"}) == "postgresql://ready"


# ============================================================================ the real database, when reachable
def _load_env() -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("load_testbed", REPO / "scripts" / "db" / "load_testbed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.read_env(mod.find_env_file())


@pytest.fixture(scope="module")
def live():
    """The compose PostgreSQL with the testbed loaded, or a skip that says why (never a fake)."""
    pytest.importorskip("psycopg")
    env = _load_env()
    try:
        app, ins = testbed_db.role_dsn("em_app", env), testbed_db.role_dsn("em_inspector", env)
        with testbed_db.connect(app) as c:
            n = c.execute("SELECT count(*) FROM testbed.manifest").fetchone()[0]
    except Exception as exc:                          # noqa: BLE001 - the reason is the skip message
        pytest.skip(f"PostgreSQL testbed not reachable as em_app: {type(exc).__name__} (docker compose up -d; "
                    "python scripts/db/load_testbed.py)")
    if not n:
        pytest.skip("the testbed is not loaded: python scripts/db/load_testbed.py")
    return {"app": app, "inspector": ins, "env": env}


def _live_cfg() -> dict:
    return load_dataset_config(str(Path(__file__).resolve().parents[1] / "configs" / "dataset_testbed.yaml"))


def test_live_em_app_cannot_read_the_answer_key(live):
    import psycopg
    for rel in ("testbed_truth.events", "testbed_truth.scenarios", "testbed_truth.hard_negative_windows"):
        with testbed_db.connect(live["app"]) as c, pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute(f"SELECT * FROM {rel} LIMIT 1")
    with testbed_db.connect(live["app"]) as c, pytest.raises(psycopg.errors.InsufficientPrivilege):
        c.execute("SELECT count(*) FROM testbed_truth.scenarios")


def test_live_em_app_cannot_even_list_the_truth_columns_or_write_the_readings(live):
    import psycopg
    with testbed_db.connect(live["app"]) as c:
        assert c.execute("SELECT has_schema_privilege('em_app', 'testbed_truth', 'USAGE')").fetchone()[0] is False
        assert c.execute("SELECT has_table_privilege('em_app', 'testbed.readings', 'INSERT')").fetchone()[0] is False
        assert c.execute("SELECT has_table_privilege('em_app', 'testbed_overlay.overlay_rows', 'INSERT')").fetchone()[0] is True
    with testbed_db.connect(live["app"]) as c, pytest.raises(psycopg.errors.InsufficientPrivilege):
        c.execute("DELETE FROM testbed.readings")


def test_live_em_inspector_reads_the_truth_and_nothing_else(live):
    import psycopg
    scen = testbed_db.truth_scenarios(live["inspector"])
    assert [s["id"] for s in scen] == [f"S{i}" for i in range(1, 9)]
    assert all(s["expected_action_ids"] and s["window"]["start"] < s["window"]["end"] for s in scen)
    assert testbed_db.truth_events(live["inspector"], "fault") and testbed_db.truth_events(live["inspector"], "hard_negative")
    with testbed_db.connect(live["inspector"]) as c, pytest.raises(psycopg.errors.InsufficientPrivilege):
        c.execute("SELECT 1 FROM testbed.readings LIMIT 1")
    with testbed_db.connect(live["inspector"]) as c, pytest.raises(psycopg.errors.InsufficientPrivilege):
        c.execute("DELETE FROM testbed_truth.events")


def test_live_the_public_catalogue_in_the_manifest_leaks_no_truth(live):
    from energymind_services.data.testbed import PUBLIC_KEYS, TRUTH_KEYS
    cat = testbed_db.catalogue(live["app"])
    assert len(cat) == 8
    for c in cat:
        assert set(c) == {*PUBLIC_KEYS, "stream_start"} and not (set(c) & TRUTH_KEYS)
    assert {h["tier"] for h in testbed_db.houses(live["app"])} == {"easy", "medium", "hard", "control"}


def test_live_postgres_source_refuses_the_truth_before_touching_the_database(live, monkeypatch):
    cfg = copy.deepcopy(_live_cfg())
    cfg["measured"]["postgres"]["readings"] = "testbed_truth.events"
    monkeypatch.setenv("EMS_PG_APP_DSN", live["app"])
    with pytest.raises(GroundTruthRefused):
        open_source(cfg, Path("."), set(), frozenset())


@pytest.fixture(scope="module")
def live_data(live):
    os.environ["EMS_PG_APP_DSN"] = live["app"]
    os.environ.pop("EMS_OVERLAY_DIR", None)
    cfg = _live_cfg()
    csv_cfg = load_dataset_config(str(Path(__file__).resolve().parents[1] / "configs" / "dataset_v4.yaml"))
    try:
        pg, csv = FeederData.load(cfg), FeederData.load(csv_cfg)
    except Exception as exc:                          # noqa: BLE001
        pytest.skip(f"v4 files (inventory, CSV houses) not available for the comparison: {type(exc).__name__}")
    yield pg, csv
    os.environ.pop("EMS_PG_APP_DSN", None)


def _removed_fault_rows(index, house, v4_root) -> np.ndarray:
    """Rows of `house` inside a background fault the testbed removed (replaced by v4's clean rows): manifest.cleaned_events."""
    from energymind_services.data import testbed as tb
    gone = set(tb.read(Path(v4_root).parent / "testbed").manifest["cleaned_events"]["removed_event_ids"])
    ev = pd.read_csv(Path(v4_root) / "2_labels" / "anomaly_events.csv", parse_dates=["start", "end"])
    m = np.zeros(len(index), bool)
    naive = index.tz_localize(None)
    for r in ev[ev["event_id"].isin(gone)].itertuples():
        if house in r.houses.split(";"):
            m |= (naive >= r.start) & (naive < r.end)
    return m


def test_live_feeder_data_over_the_database_equals_the_csv_source_on_the_held_steps(live_data):
    pg, csv = live_data
    assert isinstance(pg.source, PostgresSource) and pg.nodes == csv.nodes and len(pg.nodes) == 13
    differ = {}
    for n in ("house_01", "house_02", "house_09"):          # grid-only, solar, solar: none carries an injected replay
        a, b = pg.frame(n), csv.frame(n)
        raw = pg.source.raw(n)
        held = a.index[raw.notna().any(axis=1).to_numpy()]
        assert len(held) == 16128
        x, y = a.loc[held], b.loc[held]
        assert list(x.columns) == list(y.columns)
        keep = ~_removed_fault_rows(x.index, n, csv.root)       # the testbed replaces these rows by v4's clean ones
        pd.testing.assert_frame_equal(x[keep], y[keep], check_freq=False, check_exact=False, rtol=0, atol=0)
        assert str(a.index.tz) == "Africa/Tunis" and a.index.is_monotonic_increasing and a.index.is_unique
        assert pd.Series(a.index).diff().dropna().eq(STEP).all()
        differ[n] = 0
    assert differ


def test_live_boundary_and_references_equal_the_csv_source(live_data):
    pg, csv = live_data
    p, q = pg.boundary("p"), csv.boundary("p")
    held = p.dropna().index
    assert len(held) == 16128
    pd.testing.assert_series_equal(p.loc[held], q.loc[held], check_freq=False)
    ref = pg.source.references("house_02")
    assert list(ref.columns) == ["check_meter_energy_kwh", "irradiance_w_m2", "module_temp_c"]
    cs = pd.read_csv(Path(csv.root) / csv.cfg["layout"]["references_dir"] / "house_02.csv", parse_dates=["timestamp"])
    cs.index = pd.DatetimeIndex(cs.pop("timestamp")).tz_localize("Africa/Tunis")
    pd.testing.assert_frame_equal(ref, cs.loc[ref.index], check_freq=False)


def test_live_the_replay_injection_changes_the_meter_but_not_the_check_meter(live_data):
    pg, csv = live_data
    a, b = pg.source.raw("house_13"), csv.source.raw("house_13")
    w = slice(pd.Timestamp("2018-08-20 22:15", tz=TZ), pd.Timestamp("2018-08-21 22:00", tz=TZ))
    assert not np.allclose(a.loc[w, "P_TOT"], b.loc[w, "P_TOT"])
    np.testing.assert_allclose(a.loc[w, "check_meter_energy_kwh"], b.loc[w, "check_meter_energy_kwh"])
    before = slice(pd.Timestamp("2018-08-19 22:15", tz=TZ), pd.Timestamp("2018-08-20 22:00", tz=TZ))
    np.testing.assert_allclose(a.loc[before, "P_TOT"], b.loc[before, "P_TOT"])


def test_an_unreadable_calendar_table_means_no_calendar_not_a_broken_feeder(monkeypatch, caplog):
    """A testbed database without testbed.maintenance_calendar (or any read error): no calendar is known (None), loudly."""
    reader = FakeReader()
    def table(relation):
        raise RuntimeError(f'relation "{relation}" does not exist')
    reader.table = table
    monkeypatch.setattr(testbed_db, "PgReader", lambda *a, **k: reader)
    monkeypatch.setattr(testbed_db, "role_dsn", lambda role: "postgresql://unused")
    cfg = copy.deepcopy(CFG)
    cfg["channels"] = {"map": MAP, "derived": {}, "net_of_pv": ["p"], "unused_prefixes": [], "unused": []}
    cfg["boundary"] = {"simulated": [], "map": {}}
    cfg["measured"] = {"format": "postgres", "postgres": {}}
    fd = FeederData(cfg, Path("."), pd.DataFrame({"house_id": ["n1", "n2"], "has_pv": [0, 1]}))
    at = pd.Timestamp(T0).tz_convert(TZ)
    with caplog.at_level("WARNING"):
        assert fd.calendar is None and fd.maintenance("n1", at, at + STEP) is None
    assert "maintenance_calendar" in caplog.text


def test_the_calendar_relation_is_still_refused_by_r10_not_swallowed():
    cfg = cfg_for()
    cfg["never_read"] = [*cfg["never_read"], "*maintenance_calendar*"]
    src = PostgresSource(cfg, Path("."), {"U_1"}, reader=FakeReader())
    with pytest.raises(GroundTruthRefused):
        src.maintenance_calendar()
