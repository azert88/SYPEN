"""The checks on ANY topology (batch 2, A2): the same check statistics, fed by the measurement store and the node context
named in the contract instead of the SimBench files.

`StoreData` answers what the checks ask of FeederData (`frame`, `window`, `upstream`, `upstream_meter_id`, the step)
from POST /v1/measurements:query over a bounded history; `ContextTopology` answers what they ask of the SimBench topology
(`context(node).neighbours`, `houses`) from a NodeContext. Nothing about a particular grid is assumed.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

import energymind_contracts as c
from energymind_physics.series import SeriesSet

from ..data.channels import DERIVED
from .topology import HouseContext, Neighbour

_PHASE = {"L1": "l1", "L2": "l2", "L3": "l3"}
_TOTALS = ("p", "q", "s", "pf", "pv")
_PER_PHASE = ("v", "i", "p", "q", "s", "pf")


def _asset_of(meter_id: str, ctx: c.NodeContext) -> str | None:
    m = next((x for x in ctx.meters if x.meter_id == meter_id), None)
    return m.location.asset_id if m else None


class ContextTopology:
    """The topology questions the checks ask, answered from the contract's NodeContext."""

    def __init__(self, ctx: c.NodeContext):
        self.ctx = ctx
        self.houses = list(ctx.boundary.zone_members) if ctx.boundary and ctx.boundary.zone_members else \
            [ctx.asset.asset_id, *[n.asset_id for n in ctx.neighbours]]

    def context(self, node: str) -> HouseContext:
        if node != self.ctx.asset.asset_id:
            raise KeyError(node)               # a context describes its own node; others need their own context
        a, ctx = self.ctx.asset, self.ctx
        own = next((m.meter_id for m in ctx.meters if m.location.asset_id == node), f"meter:{node}")
        trafo = next((b.branch_id for b in ctx.supply_path if b.type == "trafo"), "")
        up = ctx.boundary.meter_id if ctx.boundary else ""
        return HouseContext(
            asset_id=node, feeder_id=a.feeder_id or "", transformer_id=trafo, section_id=a.zone_id or "",
            bus_id=a.bus_id or "", meter_id=own, upstream_meter_id=up.split(":", 1)[-1], pv_kwp=a.pv_kwp or 0.0,
            neighbours=tuple(Neighbour(
                asset_id=n.asset_id, meter_id=n.meter_id or "", relation=str(n.relation.value if hasattr(n.relation, "value")
                                                                            else n.relation),
                phase=n.phase, has_independent_meter=bool(n.has_independent_meter and n.meter_id and not n.inferred),
                electrical_distance_ohm=float(n.electrical_distance_ohm or 0.0), inferred=n.inferred,
                has_pv=n.has_pv) for n in ctx.neighbours))


class StoreData:
    """The FeederData questions the checks ask, answered from the measurement store over [start - history, end)."""

    def __init__(self, source, ctx: c.NodeContext, *, start, end, history: timedelta, step_minutes: float,
                 tz: str | None = None, others: timedelta | None = None, pv_neighbours: timedelta | None = None,
                 meters: set[str] | None = None):
        """`history`: how far back the node's own meter is read (its checks compare with past days); `others`: the
        neighbours and the boundary meter (their checks compare with a baseline only); `pv_neighbours`: neighbours
        with PV (the PV check compares with their past days). None = the node's span for everyone."""
        self.ctx, self.cfg = ctx, {"grid": {"step_minutes": step_minutes}}
        boundary = ctx.boundary.meter_id if ctx.boundary else None
        self.upstream_meter_id = boundary.split(":", 1)[-1] if boundary else None
        pv = {n.meter_id for n in ctx.neighbours if n.has_pv and n.meter_id}
        own = {m.meter_id for m in ctx.meters if m.location.asset_id == ctx.asset.asset_id}
        series, unavailable = {}, []
        for m in ctx.meters:
            if meters is not None and m.meter_id not in meters:
                continue                       # this check never reads that meter: not fetched
            back = history if m.meter_id in own else \
                ((pv_neighbours if m.meter_id in pv and pv_neighbours is not None else others) or history)
            part = source.series([m.meter_id], pd.Timestamp(start) - back, pd.Timestamp(end))
            series.update(part._s)
            unavailable += part.unavailable
        S = SeriesSet(series, unavailable)
        self.unavailable = unavailable
        self._frames, self._upstream = {}, {}
        for m in ctx.meters:
            asset = m.location.asset_id
            if asset is None:
                continue
            self._frames[asset] = self._frame(S, m.meter_id, tz)
        if boundary:
            for ch in ("v", "p", "q"):
                s = S.total(boundary, ch)
                if s is not None:
                    self._upstream[ch] = s.tz_convert(tz) if tz else s
        self.nodes = list(self._frames)

    @staticmethod
    def _frame(S: SeriesSet, meter: str, tz: str | None) -> pd.DataFrame:
        cols = {}
        for q in _PER_PHASE:
            for ph, suffix in _PHASE.items():
                s = S.get(meter, q, ph)
                if s is not None:
                    cols[f"{q}_{suffix}"] = s
        for q in _TOTALS:
            s = S.get(meter, q, "total")
            if s is not None:
                cols[q] = s
        f = pd.DataFrame(cols).sort_index()
        if tz and len(f):
            f.index = f.index.tz_convert(tz)
        # the same derived channels as the dataset's canonical frame (mean phase voltage, sum of phase currents)
        for name, parts in DERIVED.items():
            if all(p in f.columns for p in parts):
                f[name] = f[list(parts)].mean(axis=1) if name == "v" else f[list(parts)].sum(axis=1)
        return f

    def frame(self, node: str) -> pd.DataFrame:
        if node not in self._frames:
            raise KeyError(f"no measurements received for {node}")
        return self._frames[node]

    def window(self, node: str, start, end) -> pd.DataFrame:
        f = self.frame(node)
        a, b = f.index.searchsorted(pd.Timestamp(start), "left"), f.index.searchsorted(pd.Timestamp(end), "left")
        return f.iloc[a:b]

    def upstream(self, channel: str) -> pd.Series:
        if channel not in self._upstream:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        return self._upstream[channel]

    def maintenance(self, house: str, start, end) -> None:
        # shortcut: the measurement store carries no planned-work calendar; serve one when the backbone exposes it
        return None


def step_minutes_of(ctx: c.NodeContext) -> float | None:
    node = next((m for m in ctx.meters if m.location.asset_id == ctx.asset.asset_id), None)
    return node.cadence_s / 60.0 if node and node.cadence_s else None


__all__ = ["ContextTopology", "StoreData", "step_minutes_of"]
