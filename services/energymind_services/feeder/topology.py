"""Grid context of a house from the published SimBench network: feeder, section, neighbours, meters, distances.

This is the stand-in for the graph service (teammate D, Neo4j). It answers the GridContext contract; every edge is
read from the network model, so none is `inferred`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import re

import networkx as nx
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Neighbour:
    asset_id: str
    meter_id: str
    relation: str
    phase: str | None
    has_independent_meter: bool
    electrical_distance_ohm: float
    inferred: bool = False
    has_pv: bool = False


@dataclass(frozen=True)
class HouseContext:
    asset_id: str
    feeder_id: str
    transformer_id: str
    section_id: str
    bus_id: str
    meter_id: str
    upstream_meter_id: str
    pv_kwp: float
    neighbours: tuple[Neighbour, ...] = field(default_factory=tuple)


class Topology:
    """Built once from the network: who is behind which line, how far apart houses are electrically."""

    def __init__(self, simbench_code: str, inventory: pd.DataFrame, *, feeder_id: str, upstream_meter_id: str):
        import simbench as sb
        self.code, self.feeder_id, self.upstream_meter_id = simbench_code, feeder_id, upstream_meter_id
        self.net = sb.get_simbench_net(simbench_code)
        self.inv = inventory.set_index("house_id")
        t = self.net.trafo.iloc[0]
        self.trafo_bus = int(t.lv_bus)
        raw_name = t["name"] if "name" in t and isinstance(t["name"], str) else "1"
        self.transformer_id = "TR-" + re.sub(r"[^A-Za-z0-9_.:-]+", "-", raw_name).strip("-")
        z_base = t.vn_lv_kv ** 2 / t.sn_mva
        self._zt = (t.vkr_percent / 100 * z_base,
                    np.sqrt(max((t.vk_percent / 100 * z_base) ** 2 - (t.vkr_percent / 100 * z_base) ** 2, 0)))
        self.g = nx.Graph()
        for i, l in self.net.line[self.net.line.in_service].iterrows():
            self.g.add_edge(int(l.from_bus), int(l.to_bus), idx=int(i),
                            r=l.r_ohm_per_km * l.length_km / l.parallel, x=l.x_ohm_per_km * l.length_km / l.parallel)

    @cached_property
    def houses(self) -> list[str]:
        return sorted(self.inv.index)

    def bus(self, house: str) -> int:
        return int(self.inv.loc[house, "bus"])

    def path(self, house: str) -> list[int]:
        return nx.shortest_path(self.g, self.trafo_bus, self.bus(house))

    def section_of(self, house: str) -> str:
        """The first line out of the transformer on the house's path: houses sharing it share an outage scope."""
        p = self.path(house)
        if len(p) < 2:
            return f"{self.feeder_id}-S0"
        return f"{self.feeder_id}-S{self.g[p[0]][p[1]]['idx']}"

    def distance_ohm(self, a: str, b: str) -> float:
        """Impedance magnitude of the electrical path between two houses' buses."""
        p = nx.shortest_path(self.g, self.bus(a), self.bus(b))
        r = sum(self.g[u][v]["r"] for u, v in zip(p[:-1], p[1:]))
        x = sum(self.g[u][v]["x"] for u, v in zip(p[:-1], p[1:]))
        return float(np.hypot(r, x))

    def context(self, house: str) -> HouseContext:
        if house not in self.inv.index:
            raise KeyError(house)
        sec = self.section_of(house)
        nbs = []
        for other in self.houses:
            if other == house:
                continue
            rel = "SAME_SECTION" if self.section_of(other) == sec else "SAME_FEEDER"
            nbs.append(Neighbour(asset_id=other, meter_id=f"meter:{other}", relation=rel, phase=None,
                                 has_independent_meter=True, electrical_distance_ohm=round(self.distance_ohm(house, other), 5),
                                 has_pv=bool(self.inv.loc[other, "has_pv"])))
        nbs.sort(key=lambda n: n.electrical_distance_ohm)
        return HouseContext(asset_id=house, feeder_id=self.feeder_id, transformer_id=self.transformer_id,
                            section_id=sec, bus_id=f"bus-{self.bus(house)}", meter_id=f"meter:{house}",
                            upstream_meter_id=f"meter:{self.upstream_meter_id}",
                            pv_kwp=float(self.inv.loc[house, "pv_kwp"]), neighbours=tuple(nbs))
