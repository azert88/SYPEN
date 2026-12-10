"""Measured sources: where the houses' readings come from. The dataset config names the format
(`measured.format`): one CSV per house (the published dataset), one wide table with a node column (any other source,
e.g. the ML owner's injected table), or PostgreSQL (the jury testbed). All give `FeederData` the same thing: per node,
the dataset's own columns on a tz-aware, sorted, regular index. Renaming to contract channels is the registry's job, not
the source's.

Anything that looks like a label, an event or a physical state is refused at the door (`never_read`, rule R10).
"""
from __future__ import annotations

import fnmatch
import logging
from pathlib import Path
from typing import Protocol

import pandas as pd

from .overlay import overlay_store

from ..settings import measured_path

log = logging.getLogger(__name__)


class GroundTruthRefused(PermissionError):
    """A check or a detector tried to open the ground-truth view (R10)."""


class SourceError(ValueError):
    """The measurement source cannot be served as declared: start-up refuses, naming what is wrong."""


def guard_path(path: Path, cfg: dict) -> None:
    """Refuse a path that matches `never_read`. A pattern with a `/` is matched on the whole path; any other on the file
    name and its folder's name only (a test or user directory called "labels" must not block an honest file)."""
    p = Path(path)
    if "ground_truth" in p.as_posix().lower():       # R10 floor: refused whatever the config says (or fails to say)
        raise GroundTruthRefused(f"{path}: the ground-truth view is never opened by a measurement source")
    whole = p.as_posix().lower()
    short = [p.name.lower(), p.parent.name.lower()]
    for pattern in cfg.get("never_read") or ():
        pat = pattern.lower()
        if any(fnmatch.fnmatchcase(x, pat) for x in ([whole] if "/" in pat else short)):
            raise GroundTruthRefused(f"{path} matches never_read pattern {pattern!r}")


def guard_relation(relation: str, cfg: dict) -> str:
    """The database's `guard_path`: refuse a relation that holds the truth (rule R10), whatever the config says. A
    relation is `schema.table`, always qualified (an unqualified name would follow the search path). The floor: anything
    naming `testbed_truth` or `ground_truth`; then the config's `never_read` patterns, matched on the whole name."""
    low = str(relation).lower().replace('"', "")
    if "testbed_truth" in low or "ground_truth" in low:        # R10 floor
        raise GroundTruthRefused(f"{relation}: the ground-truth relations are never opened by a measurement source")
    for pattern in cfg.get("never_read") or ():
        if fnmatch.fnmatchcase(low, pattern.lower()):
            raise GroundTruthRefused(f"{relation} matches never_read pattern {pattern!r}")
    if low.count(".") != 1 or not all(low.split(".")):
        raise SourceError(f"relation {relation!r} must be schema.table")
    return str(relation)


class MeasuredSource(Protocol):
    opened: list[Path]

    def nodes(self) -> list[str]: ...
    def raw(self, node: str) -> pd.DataFrame: ...
    def boundary_raw(self) -> pd.DataFrame | None: ...
    def overlay_version(self) -> str: ...


def read_timed_csv(path: Path, cfg: dict, opened: list[Path]) -> pd.DataFrame:
    """A CSV with a `timestamp` column -> its columns on a tz-aware index (the grid's timezone)."""
    guard_path(path, cfg)
    opened.append(path)
    raw = pd.read_csv(path)
    raw.index = _localize(pd.to_datetime(raw.pop("timestamp")), cfg["grid"]["timezone"])
    return raw


def _localize(times: pd.Series, tz: str) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(times)
    return idx.tz_localize(tz) if idx.tz is None else idx.tz_convert(tz)


class CsvPerNodeSource:
    """`layout.measured_dir/<node>.csv`; the boundary (transformer) meter, when `boundary.map` declares columns, in its
    own file `layout.boundary_file` (one row per step, same timestamps)."""

    def __init__(self, cfg: dict, root: Path, columns: set[str], boundary_columns: frozenset[str] = frozenset()):
        self.cfg, self.root = cfg, Path(root)
        self.opened: list[Path] = []
        self.dir = self.root / cfg["layout"]["measured_dir"]
        self._boundary: pd.DataFrame | None = None
        if boundary_columns:
            rel = cfg["layout"].get("boundary_file")
            if not rel:
                raise SourceError("csv_per_node holds the boundary meter in layout.boundary_file, which is not set "
                                  "(or use a wide_table for boundary.map)")
            raw = read_timed_csv(self.root / rel, cfg, self.opened)
            missing = sorted(set(boundary_columns) - set(raw.columns))
            if missing:
                raise SourceError(f"{rel}: boundary column(s) {', '.join(missing)} not in the file")
            self._boundary = raw[sorted(boundary_columns)]

    def nodes(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.csv"))

    def raw(self, node: str) -> pd.DataFrame:
        raw = read_timed_csv(self.dir / f"{node}.csv", self.cfg, self.opened)
        refs = self.cfg["layout"].get("references_dir")
        if refs and (self.root / refs / f"{node}.csv").exists():
            # v4's reference readings of the house (a second, check meter; a roof sensor on PV houses): other
            # instruments at the same place, read on the meter's own timestamps (a missing step stays NaN)
            ref = read_timed_csv(self.root / refs / f"{node}.csv", self.cfg, self.opened)
            raw = raw.join(ref[[c for c in ref.columns if c not in raw.columns]], how="left")
        store = overlay_store(self.cfg)       # a visitor's injected fault, when one touches this house (data/overlay.py)
        return store.apply(node, raw) if store else raw

    def overlay_version(self) -> str:
        store = overlay_store(self.cfg)
        return store.version() if store else ""

    def boundary_raw(self) -> pd.DataFrame | None:
        return self._boundary


class WideTableSource:
    """One table (parquet or csv), a node column and a time column. Only the mapped columns are read."""

    def __init__(self, cfg: dict, root: Path, columns: set[str], boundary_columns: frozenset[str] = frozenset()):
        m = cfg["measured"]
        columns = set(columns) | set(boundary_columns)
        self.cfg, self.opened = cfg, []
        self.path = measured_path(cfg)
        guard_path(self.path, cfg)
        if not self.path.exists():
            raise SourceError(f"measurement table not found: {self.path}")
        self.node_col, self.time_col = m["node_column"], m["time_column"]
        have = self._columns_of(self.path)
        for col in (self.node_col, self.time_col, *sorted(columns)):
            if col not in have:
                raise SourceError(f"{self.path.name}: mapped column {col!r} is not in the table")
        df = self._read([self.node_col, self.time_col, *sorted(columns)])
        self.opened.append(self.path)
        for col in sorted(columns):
            if not pd.api.types.is_numeric_dtype(df[col]):
                raise SourceError(f"{self.path.name}: column {col!r} is not numeric ({df[col].dtype}); "
                                  "a status code must be mapped through a numeric column")
        df[self.time_col] = _localize(df[self.time_col], cfg["grid"]["timezone"])
        dup = int(df.duplicated([self.node_col, self.time_col]).sum())
        if dup:
            raise SourceError(f"{self.path.name}: {dup} duplicate (node, time) rows")
        step = pd.Timedelta(minutes=int(cfg["grid"]["step_minutes"]))
        self._index = pd.date_range(df[self.time_col].min(), df[self.time_col].max(), freq=step)
        off = int((~df[self.time_col].isin(self._index)).sum())
        if off:           # a wrong cadence or a clock offset would otherwise serve nulls and silently drop rows
            raise SourceError(f"{self.path.name}: {off} rows are off the {int(step.total_seconds() // 60)}-minute grid "
                              f"(grid.step_minutes) anchored at the first timestamp {self._index[0]}")
        self._frames = {str(n): part.drop(columns=[self.node_col, *sorted(boundary_columns)])
                        .set_index(self.time_col).sort_index() for n, part in df.groupby(self.node_col)}
        # the boundary meter is one per feeder: its column repeats on every node's row, so take the first reading per time
        self._boundary = (df.groupby(self.time_col)[sorted(boundary_columns)].first().reindex(self._index)
                          if boundary_columns else None)

    def _columns_of(self, path: Path) -> set[str]:
        if path.suffix == ".csv":
            return set(pd.read_csv(path, nrows=0).columns)
        import pyarrow.parquet as pq
        return set(pq.ParquetFile(path).schema.names)

    def _read(self, columns: list[str]) -> pd.DataFrame:
        if self.path.suffix == ".csv":
            return pd.read_csv(self.path, usecols=columns)
        return pd.read_parquet(self.path, columns=columns)

    def nodes(self) -> list[str]:
        return sorted(self._frames)

    def raw(self, node: str) -> pd.DataFrame:
        if node not in self._frames:
            raise KeyError(f"unknown node {node!r}")
        return self._frames[node].reindex(self._index)         # a skipped step is a row of NaN at its own time

    def boundary_raw(self) -> pd.DataFrame | None:
        return self._boundary


class PostgresSource:
    """The jury testbed in PostgreSQL (`measured.format: postgres`): one `readings` relation (house_id, ts, the dataset's
    own columns), one `boundary` (the transformer meter), one `houses`. Read as role em_app, which the database refuses
    anything in `testbed_truth` (scripts/db/testbed.sql); this class refuses it too (`guard_relation`, rule R10).

    Gives FeederData what CsvPerNodeSource gives: per node the dataset's columns (the reference readings joined, a
    column the house does not have absent, not NaN) on a tz-aware regular index, the visitor's overlay applied. The
    testbed holds only the test blocks and their history, so the steps between them are rows of NaN at their own time,
    exactly as WideTableSource serves a skipped step."""

    def __init__(self, cfg: dict, root: Path, columns: set[str], boundary_columns: frozenset[str] = frozenset(),
                 reader=None):
        pg = (cfg.get("measured") or {}).get("postgres") or {}
        self.cfg, self.opened = cfg, []
        rel = {k: guard_relation(pg.get(k) or f"testbed.{k}", cfg) for k in ("readings", "boundary", "houses")}
        self.relations = rel
        self.reference_columns = list(pg.get("reference_columns") or ())
        if reader is None:
            from .testbed_db import PgReader, role_dsn
            reader = PgReader(role_dsn(pg.get("dsn_role", "em_app")), rel["readings"], rel["boundary"], rel["houses"])
        self.reader, self._nodes = reader, None
        self.tz = cfg["grid"]["timezone"]
        bounds = reader.bounds()
        if bounds is None:
            raise SourceError(f"{rel['readings']} holds no readings: load the testbed (scripts/db/load_testbed.py)")
        step = pd.Timedelta(minutes=int(cfg["grid"]["step_minutes"]))
        lo, hi = (pd.Timestamp(t).tz_convert(self.tz) for t in bounds)
        self._index = pd.date_range(lo, hi, freq=step)
        off = reader.off_grid(lo, int(step.total_seconds()))
        if off:
            raise SourceError(f"{rel['readings']}: {off} rows are off the {int(step.total_seconds() // 60)}-minute grid "
                              f"anchored at the first timestamp {lo}")
        self._boundary_columns = frozenset(boundary_columns)
        self._boundary_full: pd.DataFrame | None = None
        self._boundary: pd.DataFrame | None = None
        if boundary_columns:
            full = self.boundary_table()
            missing = sorted(set(boundary_columns) - set(full.columns))
            if missing:
                raise SourceError(f"{rel['boundary']}: boundary column(s) {', '.join(missing)} not in the relation")
            self._boundary = full[sorted(boundary_columns)].reindex(self._index)

    def nodes(self) -> list[str]:
        if self._nodes is None:
            self._nodes = list(self.reader.nodes())
        return list(self._nodes)

    def _localized(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.index = pd.DatetimeIndex(df.index).tz_convert(self.tz)
        return df

    def raw(self, node: str) -> pd.DataFrame:
        if node not in self.nodes():
            raise KeyError(f"unknown node {node!r}")
        df = self._localized(self.reader.house(node)).dropna(axis=1, how="all")    # a column the house lacks is NULL
        df = df.reindex(self._index)
        store = overlay_store(self.cfg)       # a visitor's injected fault, when one touches this house (data/overlay.py)
        return store.apply(node, df) if store else df

    def references(self, node: str) -> pd.DataFrame:
        """The house's reference readings (check meter, roof sensor) as stored, on the timestamps the testbed holds."""
        df = self._localized(self.reader.house(node))
        return df[[c for c in self.reference_columns if c in df.columns]].dropna(axis=1, how="all")

    def overlay_version(self) -> str:
        store = overlay_store(self.cfg)
        return store.version() if store else ""

    def boundary_table(self) -> pd.DataFrame:
        """The whole transformer meter as stored (every column, only the steps the testbed holds)."""
        if self._boundary_full is None:
            self._boundary_full = self._localized(self.reader.boundary())
        return self._boundary_full

    def boundary_raw(self) -> pd.DataFrame | None:
        return self._boundary

    def span(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        return self._index[0], self._index[-1]

    def maintenance_calendar(self) -> pd.DataFrame | None:
        """The testbed's planned-maintenance calendar (an operational record in schema `testbed`), in the grid's
        timezone; None for any other schema (an upload has no calendar)."""
        from .testbed_db import serves_testbed
        if not serves_testbed(self.cfg):
            return None
        rel = guard_relation("testbed.maintenance_calendar", self.cfg)       # R10 stays loud: outside the catch
        try:
            df = self.reader.table(rel)
        except Exception as exc:     # a missing table or a read error: no calendar known, never "nothing planned"
            log.warning("%s cannot be read (%s): the site has no maintenance calendar", rel, exc)
            return None
        df = df.rename(columns={"start_ts": "start", "end_ts": "end"})[["ref", "house_id", "start", "end", "kind"]]
        for c in ("start", "end"):
            df[c] = pd.to_datetime(df[c], utc=True).dt.tz_convert(self.tz)
        return df


_FORMATS = {"csv_per_node": CsvPerNodeSource, "wide_table": WideTableSource, "postgres": PostgresSource}


def open_source(cfg: dict, root: Path, columns: set[str], boundary_columns: frozenset[str] = frozenset()) -> MeasuredSource:
    fmt = (cfg.get("measured") or {}).get("format", "csv_per_node")
    if fmt not in _FORMATS:
        raise SourceError(f"measured.format {fmt!r} is not one of {sorted(_FORMATS)}")
    return _FORMATS[fmt](cfg, Path(root), columns, frozenset(boundary_columns))


__all__ = ["CsvPerNodeSource", "GroundTruthRefused", "MeasuredSource", "PostgresSource", "SourceError",
           "WideTableSource", "guard_path", "guard_relation", "open_source", "read_timed_csv"]
