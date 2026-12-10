"""Where the detector's feature rows come from (spec 4.2): a precomputed table now, the ML owner's feature builder once
it is delivered. The runtime does not know which one it has. Times are the table's own (naive data time); the
plugin tags them with the dataset's timezone."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Callable, Protocol

import pandas as pd

from ...data.sources import SourceError, guard_path
from ...settings import ROOT


class FeatureSource(Protocol):
    def nodes(self) -> list[str]: ...
    def span(self) -> tuple[pd.Timestamp, pd.Timestamp]: ...
    def rows(self, start, end, nodes: list[str] | None = None) -> pd.DataFrame: ...


def _naive(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize(None) if t.tz is not None else t


class TableFeatureSource:
    """One parquet/csv of feature rows: a node column, a time column and the detector's feature columns (read only)."""

    def __init__(self, path: Path, node_col: str, time_col: str, columns: list[str], cfg: dict):
        self.path, self.node_col, self.time_col = Path(path), node_col, time_col
        guard_path(self.path, cfg)
        if not self.path.exists():
            raise SourceError(f"feature table not found: {self.path}")
        cols = [node_col, time_col, *[c for c in columns if c not in (node_col, time_col)]]
        have = set(pd.read_csv(self.path, nrows=0).columns) if self.path.suffix.lower() == ".csv" else             set(__import__("pyarrow.parquet", fromlist=["ParquetFile"]).ParquetFile(self.path).schema.names)
        missing = [c for c in cols if c not in have]
        if missing:
            raise SourceError(f"{self.path.name} lacks {len(missing)} feature columns of the detector, "
                              f"e.g. {', '.join(missing[:5])}")
        df = pd.read_csv(self.path, usecols=cols) if self.path.suffix.lower() == ".csv" else \
            pd.read_parquet(self.path, columns=cols)
        df[time_col] = pd.to_datetime(df[time_col])
        if df[time_col].dt.tz is not None:
            df[time_col] = df[time_col].dt.tz_localize(None)
        dup = int(df.duplicated([node_col, time_col]).sum())
        if dup:
            raise SourceError(f"{self.path.name}: {dup} duplicate (node, time) feature rows")
        self._df = df.sort_values([time_col, node_col], kind="stable").reset_index(drop=True)
        self._t = self._df[time_col].to_numpy()

    def nodes(self) -> list[str]:
        return sorted(self._df[self.node_col].astype(str).unique())

    def span(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        return pd.Timestamp(self._t[0]), pd.Timestamp(self._t[-1])

    def rows(self, start, end, nodes: list[str] | None = None) -> pd.DataFrame:
        a = self._t.searchsorted(_naive(start).to_datetime64(), "left")
        b = self._t.searchsorted(_naive(end).to_datetime64(), "left")
        part = self._df.iloc[a:b]
        if nodes is not None:
            part = part[part[self.node_col].isin(nodes)]
        return part.reset_index(drop=True)


class BuilderFeatureSource:
    """The ML owner's feature builder over our measured source: `builder(raw)` gets each node's raw measured rows over
    [start - history, end) with the id columns, and returns feature rows; only [start, end) is kept."""

    def __init__(self, builder: Callable[[pd.DataFrame], pd.DataFrame], measured, history: pd.Timedelta,
                 node_col: str, time_col: str):
        self.builder, self.measured, self.history = builder, measured, history
        self.node_col, self.time_col = node_col, time_col

    def nodes(self) -> list[str]:
        return list(self.measured.nodes)

    def span(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        idx = self.measured.source.raw(self.measured.nodes[0]).index
        return _naive(idx[0]), _naive(idx[-1])

    def rows(self, start, end, nodes: list[str] | None = None) -> pd.DataFrame:
        a, b = _naive(start), _naive(end)
        parts = []
        for n in nodes or self.nodes():
            raw = self.measured.source.raw(n)
            t = raw.index.tz_localize(None) if raw.index.tz is not None else raw.index
            keep = (t >= a - self.history) & (t < b)
            part = raw[keep].copy()
            part.insert(0, self.time_col, t[keep])
            part.insert(0, self.node_col, n)
            parts.append(part.reset_index(drop=True))
        if not parts:
            return pd.DataFrame(columns=[self.node_col, self.time_col])
        out = self.builder(pd.concat(parts, ignore_index=True))
        out = out[(out[self.time_col] >= a) & (out[self.time_col] < b)]
        return out.sort_values([self.time_col, self.node_col], kind="stable").reset_index(drop=True)


def _function(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(f"emd_builder_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, name)


def open_feature_source(cfg_runtime: dict, plugin, dataset_cfg: dict, measured=None) -> FeatureSource:
    f = cfg_runtime["features"]
    ids = cfg_runtime["plugin"]["id_columns"]
    if f["kind"] == "table":
        p = Path(os.environ.get("EMS_FEATURES_PATH") or f["table"]["path"])
        return TableFeatureSource(p if p.is_absolute() else ROOT / p, ids["node"], ids["time"],
                                  plugin.feature_columns, dataset_cfg)
    if f["kind"] == "builder":
        b = f.get("builder") or {}
        if not b.get("file") or not b.get("function"):
            raise SourceError("features.kind is builder but features.builder declares no file/function "
                              "(the ML owner's feature builder has not been delivered)")
        if measured is None:
            from ...data.feeder_data import FeederData
            measured = FeederData.load(dataset_cfg)
        return BuilderFeatureSource(_function(plugin.folder / b["file"], b["function"]), measured,
                                    pd.Timedelta(hours=float(b["history_hours"])), ids["node"], ids["time"])
    raise SourceError(f"features.kind {f['kind']!r} is not table or builder")


__all__ = ["BuilderFeatureSource", "FeatureSource", "TableFeatureSource", "open_feature_source"]
