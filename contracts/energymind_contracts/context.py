"""Node context from the approved graph (contract 2.2.0, additive). Owner: GraphRAG/backbone service (Neo4j).

`GET /v1/nodes/{asset_id}/context?snapshot=` returns what the grid IS around one node, with everything the physical laws
of the investigation need: the node's ratings, its meters and what they measure, the boundary meter whose zone it belongs
to, the supply path with impedances, its neighbours, and the zone subgraph for simulation.

This is the BEST case. Only the node's identity is required: every other part is optional, and the agent decides which
laws it can check from what is present. Send what the graph knows; never invent a value to fill a field. An edge that is
not verified is marked `inferred` and never rules a cause out.
"""
from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from .common import AwareDatetime, ContractModel, Identifier, Sha256
from .grid import Relation


class AssetType(str, Enum):
    HOUSE = "house"
    FACTORY = "factory"
    FARM = "farm"
    PV = "pv"
    STORAGE = "storage"
    EV_CHARGER = "ev_charger"
    LOAD = "load"
    OTHER = "other"


class PhaseConnection(str, Enum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    THREE_PHASE = "3PH"


class Phase(str, Enum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    TOTAL = "total"


class Unit(str, Enum):
    VOLT = "V"
    AMPERE = "A"
    WATT = "W"
    VAR = "var"
    VOLT_AMPERE = "VA"
    HERTZ = "Hz"
    WATT_HOUR = "Wh"
    VAR_HOUR = "varh"
    DIMENSIONLESS = "1"


class ChannelKind(str, Enum):
    INSTANTANEOUS = "instantaneous"
    MEAN = "mean"
    MIN = "min"
    MAX = "max"
    REGISTER = "register"


class Provenance(ContractModel):
    source: str = Field(default="inventory", pattern="^(survey|inventory|measured|inferred|derived)$")
    inferred: bool = False
    uncertainty: float | None = Field(default=None, ge=0, description="relative, 0.05 = 5 %; None = unknown")

    @model_validator(mode="after")
    def _inferred_is_declared(self) -> "Provenance":
        if self.inferred and self.source != "inferred":
            raise ValueError("an inferred element must have source='inferred'")
        return self


class LoadModel(ContractModel):
    """ZIP load: shares of constant impedance, current and power (law L9)."""

    z_percent: float = Field(ge=0, le=100)
    i_percent: float = Field(ge=0, le=100)
    p_percent: float = Field(ge=0, le=100)

    @model_validator(mode="after")
    def _sums_to_100(self) -> "LoadModel":
        if abs(self.z_percent + self.i_percent + self.p_percent - 100.0) > 0.5:
            raise ValueError("z_percent + i_percent + p_percent must equal 100")
        return self


class NodeAsset(ContractModel):
    """The node itself. Only `asset_id` and `asset_type` are required."""

    asset_id: Identifier
    asset_type: AssetType
    bus_id: Identifier | None = None
    phase_connection: PhaseConnection | None = None
    feeder_id: Identifier | None = None
    zone_id: Identifier | None = Field(default=None, description="zone of its boundary meter")
    equipment_class: str = Field(default="", description="for case retrieval compatibility, e.g. smart-3ph")
    contracted_kw: float | None = Field(default=None, ge=0)
    breaker_a: float | None = Field(default=None, ge=0)
    pv_kwp: float | None = Field(default=None, ge=0)
    inverter_kva: float | None = Field(default=None, ge=0)
    battery_kwh: float | None = Field(default=None, gt=0, description="2.4.0: usable battery capacity, kWh")
    load_model: LoadModel | None = None
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    provenance: Provenance = Provenance()


class MeasuredChannel(ContractModel):
    """One quantity a meter reports. Units and kind are declared, never guessed."""

    channel: str = Field(pattern=r"^[a-z][a-z0-9_]*$", description="v, i, p, q, s, pf, f, e_import, e_export, pv")
    phase: Phase
    unit: Unit
    kind: ChannelKind = ChannelKind.MEAN
    net_of_pv: bool = Field(default=False, description="True if the value already subtracts PV generation")
    derived_from: list[str] = Field(
        default_factory=list, description="channels the meter COMPUTES this one from (e.g. s from p, q); a law between a "
                                          "channel and its own sources can never fail and is not evaluated")


class MeterLocation(ContractModel):
    """Where a meter measures: at an asset (customer meter) or on a bus/branch (junction, feeder head, transformer)."""

    asset_id: Identifier | None = None
    bus_id: Identifier | None = None
    branch_id: Identifier | None = None

    @model_validator(mode="after")
    def _one_place(self) -> "MeterLocation":
        if (self.asset_id is None) == (self.bus_id is None):
            raise ValueError("a meter location is exactly one of asset_id or bus_id (branch_id goes with bus_id)")
        if self.branch_id is not None and self.bus_id is None:
            raise ValueError("branch_id needs the bus_id the meter sits on")
        return self


class MeterClass(ContractModel):
    accuracy_percent: float | None = Field(default=None, gt=0)
    q_pf_usable: bool | None = Field(default=None, description="False = reactive power / power factor not trustworthy")


class NodeMeter(ContractModel):
    meter_id: Identifier = Field(description="lineage token, e.g. 'meter:H12'; independence is judged on meters")
    location: MeterLocation
    role: str = Field(default="customer", pattern="^(customer|junction|feeder_head|transformer|pv|other)$")
    direction: str = Field(default="import_positive", pattern="^(import_positive|export_positive)$")
    channels: list[MeasuredChannel] = Field(default_factory=list)
    cadence_s: int | None = Field(default=None, gt=0)
    meter_class: MeterClass | None = None
    gateway_id: Identifier | None = Field(default=None, description="meters on one gateway are one source")
    clock_source: Identifier | None = None
    firmware: str | None = None
    provenance: Provenance = Provenance()


class Branch(ContractModel):
    """A line, transformer or switch. Impedances in ohm, referred to the node's voltage level."""

    branch_id: Identifier
    type: str = Field(pattern="^(line|trafo|switch)$")
    from_bus: Identifier
    to_bus: Identifier
    r_ohm: float | None = Field(default=None, ge=0)
    x_ohm: float | None = Field(default=None, ge=0)
    length_km: float | None = Field(default=None, ge=0)
    max_i_a: float | None = Field(default=None, gt=0, description="thermal rating (lines)")
    sn_kva: float | None = Field(default=None, gt=0, description="rating (transformers)")
    in_service: bool = True
    closed: bool | None = Field(default=None, description="switches only")
    provenance: Provenance = Provenance()


class Boundary(ContractModel):
    """The nearest upstream measuring point and the assets it fully covers (laws L4, L5)."""

    meter_id: Identifier
    zone_members: list[Identifier] = Field(default_factory=list)
    fully_metered: bool | None = Field(default=None, description="True = every zone member has its own meter")


class NodeNeighbour(ContractModel):
    asset_id: Identifier
    meter_id: Identifier | None = None
    relation: Relation
    phase: PhaseConnection | None = None
    same_zone: bool | None = None
    r_common_ohm: float | None = Field(default=None, ge=0, description="resistance of the supply path shared with the node")
    x_common_ohm: float | None = Field(default=None, ge=0, description="reactance of the supply path shared with the node")
    electrical_distance_ohm: float | None = Field(default=None, ge=0)
    has_independent_meter: bool | None = None
    has_pv: bool = False
    pv_kwp: float | None = Field(default=None, ge=0, description="2.4.0: the neighbour's PV rating (L17)")
    gateway_id: Identifier | None = None
    inferred: bool = Field(default=False, description="True = edge not verified; evidence resting on it never rules out")


class BusRef(ContractModel):
    bus_id: Identifier
    vn_kv: float | None = Field(default=None, gt=0)


class ExternalGrid(ContractModel):
    bus_id: Identifier
    vm_pu: float | None = Field(default=None, gt=0)


class ZoneSubgraph(ContractModel):
    """The node's zone as a small network, enough for a bounded what-if power flow."""

    buses: list[BusRef] = Field(default_factory=list)
    branches: list[Branch] = Field(default_factory=list)
    ext_grids: list[ExternalGrid] = Field(default_factory=list)
    asset_buses: dict[str, Identifier] = Field(default_factory=dict, description="asset_id -> bus_id")


class NodeContext(ContractModel):
    """Everything the graph knows around one node. Only `asset` is required (see the module docstring)."""

    asset: NodeAsset
    meters: list[NodeMeter] = Field(default_factory=list, description="the node's meters and every meter it refers to")
    boundary: Boundary | None = None
    supply_path: list[Branch] = Field(default_factory=list, description="ordered: node -> boundary meter -> transformer")
    neighbours: list[NodeNeighbour] = Field(default_factory=list, description="same zone and phase first")
    zone: ZoneSubgraph | None = None
    topology_snapshot_id: Identifier | None = None
    snapshot_hash: Sha256 | None = None
    valid_from: AwareDatetime | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "NodeContext":
        ids = [m.meter_id for m in self.meters]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate meter_id in meters")
        if self.boundary is not None and self.boundary.meter_id not in ids:
            raise ValueError("the boundary meter must be listed in meters")
        nb = [n.asset_id for n in self.neighbours]
        if self.asset.asset_id in nb:
            raise ValueError("the node cannot be its own neighbour (it lists itself)")
        if len(nb) != len(set(nb)):
            raise ValueError("duplicate neighbour asset_id")
        for a, b in zip(self.supply_path, self.supply_path[1:]):
            if not {a.from_bus, a.to_bus} & {b.from_bus, b.to_bus}:
                raise ValueError(f"supply_path is not connected between {a.branch_id} and {b.branch_id}")
        return self


def path_to_source(zone: ZoneSubgraph, start: str, sources: set[str]) -> list[Branch] | None:
    """Branches from bus `start` to the nearest bus in `sources`, through in-service branches and closed switches (BFS).
    [] when `start` is itself a source; None when no such path exists."""
    adj: dict[str, list[tuple[str, Branch]]] = {}
    for br in zone.branches:
        if not br.in_service or (br.type == "switch" and br.closed is False):
            continue
        adj.setdefault(br.from_bus, []).append((br.to_bus, br))
        adj.setdefault(br.to_bus, []).append((br.from_bus, br))
    prev: dict[str, tuple[str, Branch] | None] = {start: None}
    queue = [start]
    while queue:
        bus = queue.pop(0)
        if bus in sources:
            path = []
            while prev[bus] is not None:
                bus, br = prev[bus][0], prev[bus][1]
                path.append(br)
            return path[::-1]            # ordered from `start` towards the source
        for nxt, br in adj.get(bus, []):
            if nxt not in prev:
                prev[nxt] = (bus, br)
                queue.append(nxt)
    return None


def shared_path_impedance(ctx: NodeContext, other_asset_id: str) -> tuple[float, float] | None:
    """(R, X) in ohm of the supply path the node shares with `other_asset_id`, from the source (LinDistFlow R_common).

    Computed from `ctx.zone`; the source is the zone's external-grid buses. None when the zone, a bus, a path or an
    impedance is missing: a value that cannot be computed is never guessed.
    """
    z = ctx.zone
    if z is None or not z.ext_grids:
        return None
    a, b = z.asset_buses.get(ctx.asset.asset_id) or ctx.asset.bus_id, z.asset_buses.get(other_asset_id)
    if a is None or b is None:
        return None
    sources = {e.bus_id for e in z.ext_grids}
    pa, pb = path_to_source(z, a, sources), path_to_source(z, b, sources)
    if pa is None or pb is None:
        return None
    shared = {br.branch_id for br in pa} & {br.branch_id for br in pb}
    common = [br for br in pa if br.branch_id in shared]
    if any(br.r_ohm is None or br.x_ohm is None for br in common):
        return None
    return round(sum(br.r_ohm for br in common), 6), round(sum(br.x_ohm for br in common), 6)


__all__ = ["path_to_source", "shared_path_impedance", "AssetType", "Boundary", "Branch", "BusRef", "ChannelKind", "ExternalGrid", "LoadModel", "MeasuredChannel",
           "MeterClass", "MeterLocation", "NodeAsset", "NodeContext", "NodeMeter", "NodeNeighbour", "Phase",
           "PhaseConnection", "Provenance", "Unit", "ZoneSubgraph"]
