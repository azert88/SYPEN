"""The feeder as the checks see it: the MEASURED view of each house, plus an upstream meter built with the published
meter model. The ground-truth view is refused here (rule R10); only the benchmark generator may read it.
"""
from __future__ import annotations

import copy
import dataclasses
import functools
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from .channels import ChannelRegistry, parse_entry
from .meter import MeterModel
from .sources import GroundTruthRefused, SourceError, guard_path, open_source, read_timed_csv
from ..settings import ROOT


log = logging.getLogger(__name__)
UPSTREAM_CHANNELS = ("v", "p", "q")      # what the upstream checks need from the boundary meter


class ChannelUnavailable(KeyError):
    """The boundary meter declares no such channel: whatever asked for it cannot be evaluated."""


class FeederData:
    def __init__(self, cfg: dict, root: Path, inventory: pd.DataFrame):
        self.cfg, self.root, self.inventory = cfg, root, inventory
        self.tz = cfg["grid"]["timezone"]
        self.nodes: list[str] = sorted(inventory["house_id"])
        self.opened_files: list[Path] = []
        self.registry = ChannelRegistry.from_config(cfg)
        self._simulated, self.boundary_channels = self._declare_boundary(cfg)
        held = frozenset(sp.column for sp in self.boundary_channels.values() if sp.column) |             frozenset(self._boundary_minus.values())
        self.source = open_source(cfg, root, self.registry.columns(), held)
        self.source.opened = self.opened_files
        have = set(self.source.nodes())
        lacking = sorted(set(self.nodes) - have)
        if lacking:
            raise SourceError(f"the inventory lists houses the measurement source does not hold: {', '.join(lacking)}")
        ignored = sorted(have - set(self.nodes))
        if ignored:
            log.warning("measurement source holds nodes the inventory does not list, ignored: %s", ", ".join(ignored))
        self._frames: dict[str, pd.DataFrame] = {}
        self._overrides: dict[str, pd.DataFrame] = {}
        # the published meter model turns power-flow values into a simulated meter; a measured boundary meter needs none
        self._meter = MeterModel.from_calibration(cfg) if cfg["layout"].get("meter_calibration") else None
        self._upstream: dict[str, pd.Series] = {}

    def _declare_boundary(self, cfg: dict) -> tuple[list[str], dict]:
        """The channels of the boundary (transformer) meter, as configs/dataset.yaml `boundary` declares them: `simulated`
        = values of the power flow through the published meter model, `map` = columns the source itself holds."""
        decl = cfg.get("boundary") or {}
        simulated = list(decl.get("simulated") or [])
        npv = set((cfg.get("channels") or {}).get("net_of_pv") or [])
        out: dict = {}
        # `minus`: a column the source holds whose reading is subtracted (a transformer that also feeds other feeders:
        # this zone's boundary power is the transformer's minus theirs)
        self._boundary_minus: dict[str, str] = {}
        for ch in simulated:
            spec = self.registry.spec_of(ch)
            if spec is None:
                raise SourceError(f"boundary.simulated names {ch!r}, which the channel map does not define")
            out[ch] = dataclasses.replace(spec, column="")
        for name, entry in (decl.get("map") or {}).items():
            if isinstance(entry, dict) and entry.get("minus"):
                entry = dict(entry)
                self._boundary_minus[name] = str(entry.pop("minus"))
            out[name] = parse_entry(name, entry, npv)
        return simulated, out

    @property
    def has_upstream(self) -> bool:
        return all(ch in self.boundary_channels for ch in UPSTREAM_CHANNELS)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, cfg: dict, view: str = "measured", *, root: str | Path | None = None) -> "FeederData":
        if view != "measured":
            raise GroundTruthRefused(f"view {view!r} refused: checks and detectors read the measured view only")
        base = Path(root or cfg["layout"]["root_abs"])
        inv_path = base / cfg["layout"]["inventory"]
        fd = cls(cfg, base, pd.read_csv(inv_path))
        fd.opened_files.append(inv_path)
        return fd

    @staticmethod
    def measured_path(cfg: dict, node: str, root: Path | None = None) -> Path:
        base = Path(root or cfg["layout"]["root_abs"])
        return base / cfg["layout"]["measured_dir"] / f"{node}.csv"

    def _read_csv(self, path: Path) -> pd.DataFrame:
        return read_timed_csv(path, self.cfg, self.opened_files)

    def frame(self, node: str) -> pd.DataFrame:
        """Canonical channels of one house (v, i, p, q, s, pf, per-phase, pv), indexed by local time."""
        if node in self._overrides:
            return self._overrides[node]
        version = getattr(self.source, "overlay_version", lambda: "")()
        if version != getattr(self, "_overlay_version", ""):       # an overlay was written: re-read the houses
            self._frames, self._overlay_version = {}, version
        if node not in self._frames:
            if node not in self.nodes:
                raise KeyError(f"unknown node {node!r}")
            self._frames[node] = self.registry.frame(self.source.raw(node))
        return self._frames[node]

    def window(self, node: str, start: datetime, end: datetime) -> pd.DataFrame:
        """Rows with start <= t < end."""
        f = self.frame(node)
        a, b = f.index.searchsorted(pd.Timestamp(start), "left"), f.index.searchsorted(pd.Timestamp(end), "left")
        return f.iloc[a:b]

    # ------------------------------------------------------------------ grid facts (not house measurements)
    def house(self, node: str) -> dict:
        row = self.inventory[self.inventory["house_id"] == node]
        if row.empty:
            raise KeyError(node)
        return row.iloc[0].to_dict()

    def _grid_csv(self, key: str) -> pd.DataFrame:
        path = self.root / self.cfg["layout"][key]
        return self._read_csv(path)

    def true_transformer_voltage_v(self) -> pd.Series:
        bus = self._grid_csv("bus_voltage")[self.cfg["grid"]["transformer_bus_column"]]
        return bus * self.cfg["grid"]["nominal_phase_voltage_v"]

    def _true_transformer_power(self, quantity: str) -> pd.Series:
        t = self._grid_csv("transformer")
        col = {"p": "transformer_active_power_LV_side_MW_negative_means_supplying_houses",
               "q": "transformer_reactive_power_LV_side_Mvar"}[quantity]
        return -t[col] * 1e6    # W / var, positive = supplied to the houses

    def upstream(self, channel: str) -> pd.Series:
        """The upstream (transformer LV side) meter: power-flow values through the published meter model.
        The dataset publishes no measured view of this meter; this is documented as a simulated meter."""
        if channel not in self._simulated:
            return self.boundary(channel)
        if channel not in self._upstream:
            true = self.true_transformer_voltage_v() if channel == "v" else self._true_transformer_power(channel)
            self._upstream[channel] = self._meter.apply(true, meter_id=self.upstream_meter_id, quantity=channel).rename(channel)
        return self._upstream[channel]

    def boundary(self, channel: str) -> pd.Series:
        """A channel of the boundary meter: simulated from the power flow, or the source's own column (scaled)."""
        if channel in self._simulated:
            return self.upstream(channel)
        spec = self.boundary_channels.get(channel)
        raw = self.source.boundary_raw() if spec else None
        if spec is None or raw is None:
            raise ChannelUnavailable(f"the boundary meter {self.upstream_meter_id} declares no channel {channel!r}")
        series = raw[spec.column].astype(float)
        if channel in self._boundary_minus:
            series = series - raw[self._boundary_minus[channel]].astype(float)
        return (series * spec.scale if spec.scale != 1.0 else series).rename(channel)

    @property
    def upstream_meter_id(self) -> str:
        return self.cfg["grid"]["upstream_meter_id"]

    # ------------------------------------------------------------------ operational records (not measurements)
    @functools.cached_property
    def calendar(self) -> pd.DataFrame | None:
        """The planned-maintenance calendar (ref, house_id, start, end, kind; `end` exclusive), None when the site
        has none: the database's own table for the testbed, else the CSV `operations.maintenance_calendar` names."""
        if hasattr(self.source, "maintenance_calendar"):
            return self.source.maintenance_calendar()
        rel = (self.cfg.get("operations") or {}).get("maintenance_calendar")
        if not rel:
            return None
        path = Path(rel) if Path(rel).is_absolute() else ROOT / rel
        if not path.exists():
            log.warning("operations.maintenance_calendar %s is not built (services/scripts/build_maintenance_calendar.py)"
                        ": no calendar", path)
            return None
        guard_path(path, self.cfg)
        self.opened_files.append(path)
        cal = pd.read_csv(path, parse_dates=["start", "end"])
        for c in ("start", "end"):          # the file holds naive local time: the same tz-aware rows as the database
            cal[c] = cal[c].dt.tz_localize(self.tz)
        return cal

    def maintenance(self, house: str, start: pd.Timestamp, end: pd.Timestamp) -> list[dict] | None:
        """The calendar rows of `house` overlapping [start, end) (tz-aware), compared in the grid's timezone. None: no
        calendar is known for this site (not "nothing planned")."""
        cal = self.calendar
        if cal is None:
            return None
        def local(s: pd.Series) -> pd.Series:
            return s.dt.tz_localize(self.tz) if s.dt.tz is None else s.dt.tz_convert(self.tz)
        a, b = pd.Timestamp(start).tz_convert(self.tz), pd.Timestamp(end).tz_convert(self.tz)   # naive: TypeError
        hit = cal[(cal["house_id"] == house) & (local(cal["start"]) < b) & (local(cal["end"]) > a)]
        return hit.to_dict("records")

    # ------------------------------------------------------------------ tests and the benchmark
    def with_edit(self, node: str, channel: str, at: datetime, factor: float) -> "FeederData":
        """A copy in which one value is multiplied (tests of window hashing)."""
        other = copy.copy(self)
        other._overrides = dict(self._overrides)
        f = self.frame(node).copy()
        f.loc[pd.Timestamp(at), channel] *= factor
        other._overrides[node] = f
        return other

    def with_frames(self, frames: dict[str, pd.DataFrame], upstream: dict[str, pd.Series] | None = None) -> "FeederData":
        """A copy whose measured view is replaced (the benchmark's faulted measured view)."""
        other = copy.copy(self)
        other._overrides = {**self._overrides, **frames}
        other._upstream = {**self._upstream, **(upstream or {})}
        return other
