"""Adapters from the published SimBench feeder + dataset to the 2.2.0 contract (services for the GraphRAG/backbone
owner's services). The law engine never sees SimBench or a CSV: it sees a NodeContext and measured series, exactly what
the real graph service and measurement store will send. Everything here is read from the network and the inventory;
what the dataset does not publish (phases, breaker ratings, contracted power, load model) is left out, never invented.
"""
from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import pandas as pd

import energymind_contracts as c

from ..data.channels import ChannelSpec
from ..data.feeder_data import FeederData
from ..feeder.calibrate import build_topology
from energymind_physics.series import PHASES, SeriesSet

INVENTORY = c.Provenance(source="inventory")


def meter_of(asset_id: str) -> str:
    return f"meter:{asset_id}"


def declared_channels(data: FeederData, house: str) -> list[ChannelSpec]:
    """The channels a house's meter really reports: mapped, declared, and with at least one non-missing value
    (a house without a battery declares no battery channel; one without PV declares no PV channel)."""
    frame = data.frame(house)
    has_pv = bool(data.house(house)["has_pv"])
    out = []
    for name in frame.columns:
        spec = data.registry.spec_of(name)
        if spec is None or not spec.declared or (spec.channel == "pv" and not has_pv) or not frame[name].notna().any():
            continue
        out.append(spec)
    return out


class SimbenchContextSource:
    """NodeContext for every metered asset of the published feeder (any node of it, one snapshot)."""

    def __init__(self, data: FeederData, cfg: dict, *, to_live=None):
        self.data, self.cfg = data, cfg
        self.topo = build_topology(data)
        self.to_live = to_live or (lambda t: t)
        g = cfg["grid"]
        self.step_s = int(g["step_minutes"]) * 60
        self.boundary_id = meter_of(g["upstream_meter_id"])
        self.snapshot_id = "G-" + c.sha256_of({"net": self.topo.code, "inv": data.inventory.to_dict()})[7:17]
        self.snapshot_hash = c.sha256_of({"snapshot": self.snapshot_id})
        self.zone = self._zone()
        self.derived = self._measure_derivations()
        self._cache: dict[str, c.NodeContext] = {}

    def _measure_derivations(self) -> dict[str, list[str]]:
        """Which channels the published measured view COMPUTES from others. The dataset does not document it, so it is
        measured: a relation that holds on clean data far tighter than the dataset's own meter noise (meter model sigma)
        is not a measurement but a computation, and a law on it could never fail (Phase 1 report 4.1)."""
        m = self.data._meter
        limit = min(m.sigma_u, m.sigma_i) / 10
        n = self.data.nodes[0]
        f = self.data.frame(n).iloc[: min(len(self.data.frame(n)), 5000)]
        out: dict[str, list[str]] = {}
        r_pq = float(np.nanmedian(((np.sqrt(f.p_l1 ** 2 + f.q_l1 ** 2) - f.s_l1) / (f.s_l1.abs() + 1)).abs()))
        r_vi = float(np.nanmedian(((f.s_l1 - f.v_l1 * f.i_l1) / (f.s_l1.abs() + 1)).abs()))
        if r_pq < limit:
            out["s"] = ["p", "q"]
        if r_vi < limit:
            out["i"] = ["s", "v"]           # the direction cannot be told from data; the relation is what matters
        return out

    # ------------------------------------------------------------------ the network as a contract subgraph
    def _zone(self) -> c.ZoneSubgraph:
        net = self.topo.net
        branches = []
        for i, l in net.line.iterrows():
            par = float(l.get("parallel", 1) or 1)
            branches.append(c.Branch(
                branch_id=f"line-{i}", type="line", from_bus=f"b{int(l.from_bus)}", to_bus=f"b{int(l.to_bus)}",
                r_ohm=round(float(l.r_ohm_per_km) * float(l.length_km) / par, 6),
                x_ohm=round(float(l.x_ohm_per_km) * float(l.length_km) / par, 6),
                length_km=round(float(l.length_km), 4), max_i_a=float(l.max_i_ka) * 1000 * par,
                in_service=bool(l.in_service), provenance=INVENTORY))
        for i, t in net.trafo.iterrows():
            z = float(t.vk_percent) / 100 * float(t.vn_lv_kv) ** 2 / float(t.sn_mva)       # ohm, LV side
            r = float(t.vkr_percent) / 100 * float(t.vn_lv_kv) ** 2 / float(t.sn_mva)
            branches.append(c.Branch(
                branch_id=f"trafo-{i}", type="trafo", from_bus=f"b{int(t.hv_bus)}", to_bus=f"b{int(t.lv_bus)}",
                r_ohm=round(r, 6), x_ohm=round(math.sqrt(max(z * z - r * r, 0.0)), 6),
                sn_kva=float(t.sn_mva) * 1000, in_service=bool(t.in_service), provenance=INVENTORY))
        return c.ZoneSubgraph(
            buses=[c.BusRef(bus_id=f"b{int(i)}", vn_kv=float(b.vn_kv)) for i, b in net.bus.iterrows()],
            branches=branches,
            ext_grids=[c.ExternalGrid(bus_id=f"b{int(e.bus)}", vm_pu=float(e.vm_pu)) for _, e in net.ext_grid.iterrows()],
            asset_buses={h: f"b{self.topo.bus(h)}" for h in self.topo.houses})

    def declared(self, house: str) -> list[ChannelSpec]:
        return declared_channels(self.data, house)

    def _house_meter(self, house: str) -> c.NodeMeter:
        return c.NodeMeter(
            meter_id=meter_of(house), location=c.MeterLocation(asset_id=house), role="customer",
            channels=[c.MeasuredChannel(channel=sp.channel, phase=sp.phase, unit=sp.unit, kind=sp.kind,
                                        net_of_pv=sp.net_of_pv, derived_from=self.derived.get(sp.channel, []))
                      for sp in self.declared(house)],
            cadence_s=self.step_s, meter_class=c.MeterClass(q_pf_usable=True), provenance=INVENTORY)

    def _boundary_meter(self) -> c.NodeMeter:
        lv = f"b{self.topo.trafo_bus}"
        trafo = next(b.branch_id for b in self.zone.branches if b.type == "trafo" and lv in (b.from_bus, b.to_bus))
        return c.NodeMeter(
            meter_id=self.boundary_id, location=c.MeterLocation(bus_id=lv, branch_id=trafo), role="transformer",
            channels=[c.MeasuredChannel(channel=sp.channel, phase=sp.phase, unit=sp.unit, kind=sp.kind)
                      for sp in self.data.boundary_channels.values()],
            cadence_s=self.step_s, provenance=c.Provenance(source="derived"))

    def context(self, house: str) -> c.NodeContext:
        if house in self._cache:
            return self._cache[house]
        if house not in self.topo.houses:
            raise KeyError(house)
        inv = self.data.house(house)
        hc = self.topo.context(house)
        net = self.topo.net
        members = list(self.topo.houses)
        fully = len(net.load) == len(members)          # every load of the network has its own meter
        ext = {e.bus_id for e in self.zone.ext_grids}
        path = c.path_to_source(self.zone, self.zone.asset_buses[house], ext) or []
        g = self.cfg["grid"]
        asset = c.NodeAsset(
            asset_id=house, asset_type="house", bus_id=self.zone.asset_buses[house], phase_connection="3PH",
            feeder_id=g["feeder_id"], zone_id=f"Z-{self.boundary_id}", equipment_class="smart-3ph",
            pv_kwp=float(inv["pv_kwp"]) if bool(inv["has_pv"]) else None,
            latitude=g.get("site_latitude"), longitude=g.get("site_longitude"), provenance=INVENTORY)
        own = self._house_meter(house)
        # the inventory states each house's battery when the source has one (v3: 10.24 or 5.12 kWh); else the source's
        # config states one size for every house that reports a battery
        own_kwh = float(inv["battery_kwh"]) if "battery_kwh" in inv and pd.notna(inv["battery_kwh"]) else None
        battery = own_kwh if own_kwh else (self.cfg.get("assets") or {}).get("battery_kwh")
        if battery and any(ch.channel == "soc" for ch in own.channels):   # declared by the source's config (an assumption)
            asset = asset.model_copy(update={"battery_kwh": float(battery)})
        probe = c.NodeContext(asset=asset, zone=self.zone)
        neighbours = []
        for n in hc.neighbours:
            rx = c.shared_path_impedance(probe, n.asset_id)
            neighbours.append(c.NodeNeighbour(
                asset_id=n.asset_id, meter_id=meter_of(n.asset_id), relation=n.relation, same_zone=True,
                r_common_ohm=rx[0] if rx else None, x_common_ohm=rx[1] if rx else None,
                electrical_distance_ohm=n.electrical_distance_ohm, has_independent_meter=True,
                has_pv=bool(n.has_pv), inferred=False,
                pv_kwp=float(self.data.house(n.asset_id)["pv_kwp"]) if bool(n.has_pv) else None))
        first = pd.Timestamp(self.data.frame(self.data.nodes[0]).index[0]).to_pydatetime()
        ctx = c.NodeContext(
            asset=asset, meters=[self._house_meter(h) for h in members] + [self._boundary_meter()],
            boundary=c.Boundary(meter_id=self.boundary_id, zone_members=members, fully_metered=fully),
            supply_path=path, neighbours=neighbours, zone=self.zone, topology_snapshot_id=self.snapshot_id,
            snapshot_hash=self.snapshot_hash, valid_from=self.to_live(first))
        self._cache[house] = ctx
        return ctx


class DatasetSeriesSource:
    """Measured series of the published dataset, by meter id (the stand-in for the measurement store).
    `offset` maps dataset time to live time (replay); 0 for learning on the dataset's own clock."""

    def __init__(self, data: FeederData, cfg: dict, *, offset: timedelta = timedelta(0), upstream: bool = True):
        self.data, self.cfg, self.offset, self.upstream = data, cfg, offset, upstream
        self.boundary_id = meter_of(cfg["grid"]["upstream_meter_id"])
        self._decl: dict[str, list[ChannelSpec]] = {}

    def _house_series(self, house: str, start, end) -> dict:
        w = self.data.window(house, pd.Timestamp(start) - self.offset, pd.Timestamp(end) - self.offset)
        out = {}
        for sp in self._declared(house):
            s = w[sp.name].astype(float)
            s.index = s.index + self.offset
            out[(meter_of(house), sp.channel, sp.phase)] = s
        return out

    def _declared(self, house: str) -> list[ChannelSpec]:
        if house not in self._decl:
            self._decl[house] = declared_channels(self.data, house)
        return self._decl[house]

    def _upstream_series(self, start, end) -> dict:
        out = {}
        for name, sp in self.data.boundary_channels.items():
            if not sp.column and not self.upstream:
                continue                       # a simulated meter that is switched off; the source's own columns stay
            s = self.data.boundary(name)
            a = s.index.searchsorted(pd.Timestamp(start) - self.offset, "left")
            b = s.index.searchsorted(pd.Timestamp(end) - self.offset, "left")
            part = s.iloc[a:b].astype(float)
            part.index = part.index + self.offset
            out[(self.boundary_id, sp.channel, sp.phase)] = part
        return out

    def series(self, meter_ids, start, end) -> SeriesSet:
        out, unavailable = {}, []
        for m in dict.fromkeys(meter_ids):
            house = m.split(":", 1)[1] if m.startswith("meter:") else m
            if m == self.boundary_id:
                got = self._upstream_series(start, end)
                out.update(got)
                if not got:                      # switched off, or the source declares no channel for it
                    unavailable.append(f"{m}/*")
            elif house in self.data.nodes:
                out.update(self._house_series(house, start, end))
            else:
                unavailable.append(f"{m}/*")
        return SeriesSet(out, unavailable)

    def batch(self, query: c.MeasurementQuery) -> c.MeasurementBatch:
        """The HTTP form (POST /v1/measurements:query): quality per value, a missing value is null, never 0."""
        s = self.series(query.meter_ids, query.start, query.end)
        reg = self.data.registry
        specs = {(sp.channel, sp.phase): sp for sp in [*reg.specs.values(), *reg._derived_specs.values()]}
        bspecs = {(sp.channel, sp.phase): sp for sp in self.data.boundary_channels.values()}
        series, unavailable = [], list(s.unavailable)
        wanted = set(query.channels)
        found = set()
        points = 0
        for (meter, ch, ph), ser in sorted(s._s.items()):
            if wanted and ch not in wanted:
                continue
            found.add((meter, ch))
            if points + len(ser) > query.max_points:
                unavailable.append(f"{meter}/{ch}: max_points reached")
                continue
            points += len(ser)
            sp = (bspecs if meter == self.boundary_id else specs)[(ch, ph)]
            vals = [None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v) for v in ser.to_list()]
            series.append(c.MeasurementSeries(
                meter_id=meter, channel=ch, phase=ph, unit=sp.unit, kind=sp.kind,
                cadence_s=int(self.cfg["grid"]["step_minutes"]) * 60,
                timestamps=[t.to_pydatetime() for t in ser.index], values=vals,
                quality=["missing" if v is None else "measured" for v in vals]))
        for meter in query.meter_ids:
            for ch in query.channels:
                if (meter, ch) not in found and not any(u.startswith(f"{meter}/") for u in unavailable):
                    unavailable.append(f"{meter}/{ch}")
        return c.MeasurementBatch(series=series, unavailable=unavailable)


__all__ = ["DatasetSeriesSource", "SimbenchContextSource", "meter_of", "PHASES"]
