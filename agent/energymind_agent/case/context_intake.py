"""Tolerant intake of the node context (plan 2026-11-10, section 2: strict producer, tolerant consumer).

The graph service is checked against the contract by the conformance suite; here the agent takes whatever arrives and
keeps every part that is valid on its own. A broken part is dropped and recorded as a gap; nothing is repaired by guessing.
Fallbacks, best first: NodeContext -> GridContext (2.1.0) -> the verdict's own node id.
"""
from __future__ import annotations

from typing import Any

from pydantic import ValidationError

import energymind_contracts as c

from .inquiry import Primary

_ASSET_TYPES = {t.value for t in c.AssetType}
_PHASES = {p.value for p in c.PhaseConnection}


def _why(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        e = exc.errors()[0]
        return f"{'.'.join(str(x) for x in e.get('loc', ()))}: {e.get('msg', '')}"[:160]
    return f"{type(exc).__name__}: {exc}"[:160]


def _one(model, data: Any, label: str, gaps: list[str]):
    try:
        return model.model_validate(data)
    except Exception as exc:  # noqa: BLE001 - a broken part is dropped and named, never fatal
        gaps.append(f"node context: {label} dropped ({_why(exc)})")
        return None


def parse_node_context(raw: Any) -> tuple[c.NodeContext | None, list[str]]:
    """(context, gaps). None only when the node itself cannot be identified."""
    if isinstance(raw, c.NodeContext):
        return raw, []
    if not isinstance(raw, dict):
        return None, [f"node context: not an object ({type(raw).__name__})"]
    try:
        return c.NodeContext.model_validate(raw), []
    except ValidationError:
        pass
    gaps: list[str] = []
    asset = _one(c.NodeAsset, raw.get("asset"), "asset", gaps)
    if asset is None:
        a = raw.get("asset") if isinstance(raw.get("asset"), dict) else {}
        if not a.get("asset_id"):
            return None, gaps + ["node context: no asset identity"]
        asset = _one(c.NodeAsset, {"asset_id": a["asset_id"], "asset_type": a.get("asset_type") if a.get(
            "asset_type") in _ASSET_TYPES else "other"}, "asset identity", gaps)
        if asset is None:
            return None, gaps
        gaps.append("node context: asset reduced to its identity")
    meters, seen = [], set()
    for i, m in enumerate(raw.get("meters") or []):
        got = _one(c.NodeMeter, m, f"meter #{i}", gaps)
        if got is not None and got.meter_id not in seen:
            meters.append(got)
            seen.add(got.meter_id)
    boundary = _one(c.Boundary, raw["boundary"], "boundary", gaps) if raw.get("boundary") else None
    if boundary is not None and boundary.meter_id not in seen:
        gaps.append(f"node context: boundary dropped (its meter {boundary.meter_id} is not usable)")
        boundary = None
    path: list[c.Branch] = []
    for i, b in enumerate(raw.get("supply_path") or []):
        got = _one(c.Branch, b, f"supply_path branch #{i}", gaps)
        if got is None or (path and not {path[-1].from_bus, path[-1].to_bus} & {got.from_bus, got.to_bus}):
            if got is not None:
                gaps.append(f"node context: supply_path cut before branch #{i} (not connected)")
            break
        path.append(got)
    neighbours, nseen = [], {asset.asset_id}
    for i, n in enumerate(raw.get("neighbours") or []):
        got = _one(c.NodeNeighbour, n, f"neighbour #{i}", gaps)
        if got is None:
            continue
        if got.asset_id in nseen:
            gaps.append(f"node context: neighbour {got.asset_id} dropped (self or duplicate)")
            continue
        neighbours.append(got)
        nseen.add(got.asset_id)
    zone = _one(c.ZoneSubgraph, raw["zone"], "zone subgraph", gaps) if raw.get("zone") else None
    parts = dict(asset=asset, meters=meters, boundary=boundary, supply_path=path, neighbours=neighbours, zone=zone)
    snap = {k: raw.get(k) for k in ("topology_snapshot_id", "snapshot_hash", "valid_from") if raw.get(k) is not None}
    try:
        return c.NodeContext(**parts, **snap), gaps
    except ValidationError as exc:
        gaps.append(f"node context: snapshot fields dropped ({_why(exc)})")
    try:
        return c.NodeContext(**parts), gaps
    except ValidationError as exc:      # cannot happen with the checks above; identity is still usable
        return c.NodeContext(asset=asset), gaps + [f"node context: reduced to identity ({_why(exc)})"]


def from_grid_context(g: c.GridContext) -> c.NodeContext:
    """2.1.0 GridContext -> NodeContext. Only what the grid context states: no channel, path or impedance is guessed."""
    derived = c.Provenance(source="derived")
    asset = c.NodeAsset(
        asset_id=g.asset_id, asset_type=g.asset_type if g.asset_type in _ASSET_TYPES else "other",
        bus_id=g.bus_id, feeder_id=g.feeder_id, zone_id=g.section_id, equipment_class=g.equipment_class,
        pv_kwp=g.pv_kwp or None, provenance=derived)
    meters = [c.NodeMeter(meter_id=m, location=c.MeterLocation(asset_id=g.asset_id), provenance=derived)
              for m in dict.fromkeys(g.meter_ids)]
    neighbours = [c.NodeNeighbour(
        asset_id=n.asset_id, meter_id=n.meter_id, relation=n.relation,
        phase=n.phase if n.phase in _PHASES else None,
        same_zone=True if n.relation == c.Relation.SAME_SECTION.value else None,
        electrical_distance_ohm=n.electrical_distance_ohm, has_independent_meter=n.has_independent_meter,
        has_pv=n.has_pv, inferred=n.inferred) for n in g.neighbours if n.asset_id != g.asset_id]
    return c.NodeContext(asset=asset, meters=meters, neighbours=neighbours, topology_snapshot_id=g.topology_snapshot_id,
                         snapshot_hash=g.snapshot_hash, valid_from=g.valid_from)


def from_verdict(v: Primary | c.VerdictV1) -> c.NodeContext:
    """Nothing but the node's identity (the graph is unreachable): every law that needs more is not checkable."""
    return c.NodeContext(asset=c.NodeAsset(asset_id=v.node_id, asset_type="other",
                                           provenance=c.Provenance(source="derived")))


__all__ = ["from_grid_context", "from_verdict", "parse_node_context"]
