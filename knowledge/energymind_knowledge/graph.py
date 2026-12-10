"""The grid graph in Neo4j (sypen design 5.5): load node contexts, serve them back, let the agent explore.

Model (every node carries `snapshot_id`; one snapshot = one topology version):
  (:Snapshot) (:Bus) -[:BRANCH {type line|trafo|switch, r_ohm, x_ohm, ...}]-> (:Bus)   (:ExternalGrid)-[:AT]->(:Bus)
  (:Asset)-[:CONNECTED_AT]->(:Bus)   (:Meter)-[:MEASURES]->(:Asset|:Bus)   (:Meter)-[:HAS_CHANNEL]->(:Channel)
  (:Boundary)-[:METERED_BY]->(:Meter)   (:Boundary)-[:COVERS]->(:Asset)
Neighbours are ELECTRICAL: the other assets behind the node's boundary meter, ranked by the impedance of the cable
path between their buses (computed here by Cypher over the stored lines), tagged SAME_SECTION when they hang off the
same first line out of the transformer. Every query is parameterised; nothing the LLM writes becomes Cypher.
"""
from __future__ import annotations

import json
import math
from datetime import datetime

import energymind_contracts as c

RELATIONS = ("supply_path", "zone", "same_bus", "meters", "equipment")
MAX_HOPS = 64           # longest cable path searched between two buses of one LV zone (radial feeders: tens of buses)


class GraphUnavailable(RuntimeError):
    """Neo4j cannot be reached or read: the caller answers 503, never an empty context."""


def _j(model) -> str:
    return model.model_dump_json()


# ---------------------------------------------------------------------------------------------------------- loading
def load_contexts(driver, contexts: list[c.NodeContext], *, wipe: bool = False) -> str:
    """Write the topology the contexts describe (one snapshot). Idempotent: MERGE on (snapshot_id, id)."""
    if not contexts:
        raise ValueError("no context to load")
    snap = contexts[0].topology_snapshot_id
    if not snap or any(x.topology_snapshot_id != snap for x in contexts):
        raise ValueError("every context must carry the same topology_snapshot_id")
    zone = next((x.zone for x in contexts if x.zone is not None), None)
    if zone is None:
        raise ValueError("the contexts carry no zone subgraph: nothing to load")
    meters: dict[str, tuple[int, c.NodeMeter]] = {}
    for ctx in contexts:
        for m in ctx.meters:
            meters.setdefault(m.meter_id, (len(meters), m))
    first = contexts[0]
    with driver.session() as s:
        if wipe:
            s.run("MATCH (n {snapshot_id: $s}) DETACH DELETE n", s=snap)
        for label, key in (("Bus", "bus_id"), ("Asset", "asset_id"), ("Meter", "meter_id")):
            s.run(f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS FOR (n:{label}) "
                  f"REQUIRE (n.snapshot_id, n.{key}) IS UNIQUE")
        s.run("MERGE (n:Snapshot {snapshot_id: $s}) SET n.snapshot_hash = $h, n.valid_from = $v",
              s=snap, h=first.snapshot_hash, v=first.valid_from.isoformat() if first.valid_from else None)
        s.run("UNWIND $rows AS r MERGE (b:Bus {snapshot_id: $s, bus_id: r.bus_id}) SET b.vn_kv = r.vn_kv",
              s=snap, rows=[b.model_dump(mode="json") for b in zone.buses])
        s.run("""UNWIND $rows AS r
                 MATCH (a:Bus {snapshot_id: $s, bus_id: r.from_bus}), (b:Bus {snapshot_id: $s, bus_id: r.to_bus})
                 MERGE (a)-[e:BRANCH {snapshot_id: $s, branch_id: r.branch_id}]->(b)
                 SET e.type = r.type, e.r_ohm = r.r_ohm, e.x_ohm = r.x_ohm, e.length_km = r.length_km,
                     e.max_i_a = r.max_i_a, e.sn_kva = r.sn_kva, e.in_service = r.in_service, e.closed = r.closed,
                     e.json = r.json""",
              s=snap, rows=[{**b.model_dump(mode="json"), "json": _j(b)} for b in zone.branches])
        s.run("""UNWIND $rows AS r MATCH (b:Bus {snapshot_id: $s, bus_id: r.bus_id})
                 MERGE (g:ExternalGrid {snapshot_id: $s, bus_id: r.bus_id}) SET g.vm_pu = r.vm_pu
                 MERGE (g)-[:AT]->(b)""", s=snap, rows=[e.model_dump(mode="json") for e in zone.ext_grids])
        s.run("""UNWIND $rows AS r MATCH (b:Bus {snapshot_id: $s, bus_id: r.bus_id})
                 MERGE (a:Asset {snapshot_id: $s, asset_id: r.asset_id})
                 SET a.asset_type = r.asset_type, a.feeder_id = r.feeder_id, a.zone_id = r.zone_id,
                     a.equipment_class = r.equipment_class, a.pv_kwp = r.pv_kwp, a.battery_kwh = r.battery_kwh,
                     a.json = r.json
                 MERGE (a)-[:CONNECTED_AT]->(b)""",
              s=snap, rows=[{"asset_id": aid, "bus_id": bus, "asset_type": None, "feeder_id": None, "zone_id": None,
                             "equipment_class": None, "pv_kwp": None, "battery_kwh": None, "json": None}
                            for aid, bus in zone.asset_buses.items()])
        s.run("""UNWIND $rows AS r MATCH (a:Asset {snapshot_id: $s, asset_id: r.asset_id})
                 SET a.asset_type = r.asset_type, a.feeder_id = r.feeder_id, a.zone_id = r.zone_id,
                     a.equipment_class = r.equipment_class, a.pv_kwp = r.pv_kwp, a.battery_kwh = r.battery_kwh,
                     a.json = r.json""",
              s=snap, rows=[{**ctx.asset.model_dump(mode="json"), "json": _j(ctx.asset)} for ctx in contexts])
        s.run("""UNWIND $rows AS r
                 MERGE (m:Meter {snapshot_id: $s, meter_id: r.meter_id})
                 SET m.idx = r.idx, m.role = r.role, m.gateway_id = r.gateway_id, m.cadence_s = r.cadence_s,
                     m.json = r.json
                 WITH m, r
                 OPTIONAL MATCH (a:Asset {snapshot_id: $s, asset_id: r.asset_id})
                 OPTIONAL MATCH (b:Bus {snapshot_id: $s, bus_id: r.bus_id})
                 FOREACH (_ IN CASE WHEN a IS NULL THEN [] ELSE [1] END | MERGE (m)-[:MEASURES]->(a))
                 FOREACH (_ IN CASE WHEN a IS NULL AND b IS NOT NULL THEN [1] ELSE [] END | MERGE (m)-[:MEASURES]->(b))
                 WITH m, r UNWIND r.channels AS ch
                 MERGE (k:Channel {snapshot_id: $s, meter_id: r.meter_id, channel: ch.channel, phase: ch.phase})
                 SET k.unit = ch.unit, k.kind = ch.kind, k.derived_from = ch.derived_from, k.idx = ch.idx
                 MERGE (m)-[:HAS_CHANNEL]->(k)""",
              s=snap, rows=[{"meter_id": m.meter_id, "idx": i, "role": m.role, "gateway_id": m.gateway_id,
                             "cadence_s": m.cadence_s, "json": _j(m), "asset_id": m.location.asset_id,
                             "bus_id": m.location.bus_id,
                             "channels": [{**ch.model_dump(mode="json"), "idx": k} for k, ch in enumerate(m.channels)]}
                            for i, m in meters.values()])
        for b in {x.boundary.meter_id: x.boundary for x in contexts if x.boundary}.values():
            s.run("""MATCH (m:Meter {snapshot_id: $s, meter_id: $mid})
                     MERGE (z:Boundary {snapshot_id: $s, meter_id: $mid}) SET z.fully_metered = $full
                     MERGE (z)-[:METERED_BY]->(m)
                     WITH z UNWIND range(0, size($members) - 1) AS i
                     MATCH (a:Asset {snapshot_id: $s, asset_id: $members[i]})
                     MERGE (z)-[cv:COVERS]->(a) SET cv.idx = i""",
                  s=snap, mid=b.meter_id, full=b.fully_metered, members=b.zone_members)
    return snap


# ---------------------------------------------------------------------------------------------------------- reading
class GraphContextSource:
    def __init__(self, driver, snapshot_id: str | None = None):
        self.driver, self._snapshot = driver, snapshot_id

    def _run(self, query: str, **params) -> list:
        try:
            with self.driver.session() as s:
                return list(s.run(query, **params))
        except Exception as exc:  # noqa: BLE001 - any driver/transport failure means the graph is unavailable
            if isinstance(exc, KeyError):
                raise
            raise GraphUnavailable(f"grid graph unreachable: {type(exc).__name__}: {str(exc)[:200]}") from exc

    def snapshot(self) -> str:
        if self._snapshot:
            return self._snapshot
        rows = self._run("MATCH (n:Snapshot) RETURN n.snapshot_id AS s ORDER BY n.valid_from DESC, s DESC LIMIT 1")
        if not rows:
            raise KeyError("no snapshot loaded")
        return rows[0]["s"]

    def _zone(self, snap: str) -> c.ZoneSubgraph:
        buses = self._run("MATCH (b:Bus {snapshot_id: $s}) RETURN b.bus_id AS id, b.vn_kv AS vn", s=snap)
        branches = self._run("MATCH (:Bus {snapshot_id: $s})-[e:BRANCH]->(:Bus) RETURN e.json AS j", s=snap)
        ext = self._run("MATCH (g:ExternalGrid {snapshot_id: $s}) RETURN g.bus_id AS b, g.vm_pu AS v", s=snap)
        at = self._run("MATCH (a:Asset {snapshot_id: $s})-[:CONNECTED_AT]->(b:Bus) RETURN a.asset_id AS a, b.bus_id AS b",
                       s=snap)
        return c.ZoneSubgraph(
            buses=sorted((c.BusRef(bus_id=r["id"], vn_kv=r["vn"]) for r in buses), key=lambda b: _bus_key(b.bus_id)),
            branches=sorted((c.Branch.model_validate_json(r["j"]) for r in branches), key=lambda b: _branch_key(b.branch_id)),
            ext_grids=[c.ExternalGrid(bus_id=r["b"], vm_pu=r["v"]) for r in sorted(ext, key=lambda r: r["b"])],
            asset_buses={r["a"]: r["b"] for r in sorted(at, key=lambda r: r["a"])})

    def _neighbours(self, snap: str, asset_id: str, members: list[str], lv_bus: str | None) -> list[dict]:
        """Cable path between the node's bus and each other member's bus (lines only), and the first line out of the
        transformer on each path (the section)."""
        rows = self._run(f"""
            MATCH (a:Asset {{snapshot_id: $s, asset_id: $id}})-[:CONNECTED_AT]->(b:Bus)
            MATCH (o:Asset {{snapshot_id: $s}})-[:CONNECTED_AT]->(ob:Bus)
            WHERE o.asset_id IN $members AND o.asset_id <> $id
            OPTIONAL MATCH p = shortestPath((b)-[:BRANCH*0..{MAX_HOPS}]-(ob))
            WHERE all(e IN relationships(p) WHERE e.type = 'line' AND e.in_service)
            OPTIONAL MATCH (m:Meter {{snapshot_id: $s}})-[:MEASURES]->(o)
            RETURN o.asset_id AS id, o.pv_kwp AS pv_kwp, m.meter_id AS meter, m.json AS mjson,
                   reduce(r = 0.0, e IN coalesce(relationships(p), []) | r + coalesce(e.r_ohm, 0.0)) AS r,
                   reduce(x = 0.0, e IN coalesce(relationships(p), []) | x + coalesce(e.x_ohm, 0.0)) AS x,
                   p IS NOT NULL AS connected""", s=snap, id=asset_id, members=members)
        sections = self._sections(snap, [asset_id, *members], lv_bus)
        out = []
        for r in sorted(rows, key=lambda r: r["id"]):
            out.append({**dict(r), "same_section": sections.get(r["id"]) is not None
                        and sections.get(r["id"]) == sections.get(asset_id)})
        return out

    def _sections(self, snap: str, assets: list[str], lv_bus: str | None) -> dict[str, str | None]:
        if lv_bus is None:
            return {}
        rows = self._run(f"""
            MATCH (lv:Bus {{snapshot_id: $s, bus_id: $lv}})
            MATCH (o:Asset {{snapshot_id: $s}})-[:CONNECTED_AT]->(ob:Bus) WHERE o.asset_id IN $assets
            OPTIONAL MATCH p = shortestPath((lv)-[:BRANCH*0..{MAX_HOPS}]-(ob))
            WHERE all(e IN relationships(p) WHERE e.type = 'line' AND e.in_service)
            RETURN o.asset_id AS id, CASE WHEN p IS NULL OR length(p) = 0 THEN 'S0'
                                          ELSE relationships(p)[0].branch_id END AS section""",
                         s=snap, lv=lv_bus, assets=assets)
        return {r["id"]: r["section"] for r in rows}

    def context(self, asset_id: str) -> c.NodeContext:
        snap = self.snapshot()
        head = self._run("""MATCH (a:Asset {snapshot_id: $s, asset_id: $id})
                            OPTIONAL MATCH (z:Boundary {snapshot_id: $s})-[:COVERS]->(a)
                            OPTIONAL MATCH (z)-[cv:COVERS]->(mem:Asset)
                            OPTIONAL MATCH (z)-[:METERED_BY]->(bm:Meter)
                            OPTIONAL MATCH (n:Snapshot {snapshot_id: $s})
                            RETURN a.json AS asset, z.meter_id AS boundary, z.fully_metered AS full,
                                   collect(DISTINCT {id: mem.asset_id, idx: cv.idx}) AS members, bm.json AS bmeter,
                                   n.snapshot_hash AS hash, n.valid_from AS valid""", s=snap, id=asset_id)
        if not head or head[0]["asset"] is None:
            raise KeyError(asset_id)
        h = head[0]
        asset = c.NodeAsset.model_validate_json(h["asset"])
        members = [m["id"] for m in sorted((m for m in h["members"] if m["id"]), key=lambda m: m["idx"])]
        meters = self._run("""MATCH (m:Meter {snapshot_id: $s}) RETURN m.json AS j, m.idx AS i ORDER BY i""", s=snap)
        meter_models = [c.NodeMeter.model_validate_json(r["j"]) for r in meters]
        bmeter = c.NodeMeter.model_validate_json(h["bmeter"]) if h["bmeter"] else None
        zone = self._zone(snap)
        lv = bmeter.location.bus_id if bmeter else None
        probe = c.NodeContext(asset=asset, zone=zone)
        neighbours = []
        for n in sorted(self._neighbours(snap, asset_id, members, lv),
                        key=lambda n: round(math.hypot(n["r"], n["x"]), 5) if n["connected"] else math.inf):
            rx = c.shared_path_impedance(probe, n["id"])
            neighbours.append(c.NodeNeighbour(
                asset_id=n["id"], meter_id=n["meter"], relation="SAME_SECTION" if n["same_section"] else "SAME_FEEDER",
                same_zone=True, r_common_ohm=rx[0] if rx else None, x_common_ohm=rx[1] if rx else None,
                electrical_distance_ohm=round(math.hypot(n["r"], n["x"]), 5) if n["connected"] else None,
                has_independent_meter=n["meter"] is not None, has_pv=n["pv_kwp"] is not None, pv_kwp=n["pv_kwp"],
                gateway_id=json.loads(n["mjson"]).get("gateway_id") if n["mjson"] else None, inferred=False))
        ext = {e.bus_id for e in zone.ext_grids}
        path = (c.path_to_source(zone, zone.asset_buses[asset_id], ext) or []) if asset_id in zone.asset_buses else []
        return c.NodeContext(
            asset=asset, meters=meter_models,
            boundary=c.Boundary(meter_id=h["boundary"], zone_members=members, fully_metered=h["full"])
            if h["boundary"] else None,
            supply_path=path, neighbours=neighbours, zone=zone, topology_snapshot_id=snap, snapshot_hash=h["hash"],
            valid_from=datetime.fromisoformat(h["valid"]) if h["valid"] else None)

    # ------------------------------------------------------------------ the agent's explorer
    def explore(self, asset_id: str, relation: str, depth: int) -> dict:
        if relation not in RELATIONS:
            raise ValueError(f"relation must be one of {', '.join(RELATIONS)}")
        if not 1 <= depth <= 3:
            raise ValueError("depth must be 1 to 3")
        snap = self.snapshot()
        if not self._run("MATCH (a:Asset {snapshot_id: $s, asset_id: $id}) RETURN a.asset_id AS a", s=snap, id=asset_id):
            raise KeyError(asset_id)
        if relation == "supply_path":
            ctx = self.context(asset_id)
            return {"node": asset_id, "relation": relation, "path": [
                {"branch": b.branch_id, "type": b.type, "from": b.from_bus, "to": b.to_bus, "r_ohm": b.r_ohm,
                 "x_ohm": b.x_ohm, "length_km": b.length_km, "max_i_a": b.max_i_a, "sn_kva": b.sn_kva}
                for b in ctx.supply_path], "boundary_meter": ctx.boundary.meter_id if ctx.boundary else None}
        if relation in ("same_bus", "zone"):
            hops = 0 if relation == "same_bus" else depth * 4      # zone: a few cable sections around the node
            rows = self._run(f"""
                MATCH (a:Asset {{snapshot_id: $s, asset_id: $id}})-[:CONNECTED_AT]->(b:Bus)
                MATCH p = (b)-[:BRANCH*0..{hops}]-(ob:Bus)<-[:CONNECTED_AT]-(o:Asset)
                WHERE o.asset_id <> $id AND all(e IN relationships(p) WHERE e.in_service)
                WITH o, min(length(p)) AS hops
                OPTIONAL MATCH (m:Meter {{snapshot_id: $s}})-[:MEASURES]->(o)
                RETURN o.asset_id AS asset, hops, m.meter_id AS meter, o.pv_kwp AS pv_kwp ORDER BY hops, asset
                LIMIT 20""", s=snap, id=asset_id)
            return {"node": asset_id, "relation": relation, "within_branch_hops": hops,
                    "assets": [dict(r) for r in rows]}
        if relation == "meters":
            rows = self._run("""
                MATCH (a:Asset {snapshot_id: $s, asset_id: $id})
                OPTIONAL MATCH (m:Meter {snapshot_id: $s})-[:MEASURES]->(a)
                OPTIONAL MATCH (z:Boundary {snapshot_id: $s})-[:COVERS]->(a)
                OPTIONAL MATCH (z)-[:METERED_BY]->(bm:Meter)
                WITH [x IN collect(DISTINCT m) + collect(DISTINCT bm) WHERE x IS NOT NULL] AS ms
                UNWIND ms AS mm
                OPTIONAL MATCH (mm)-[:HAS_CHANNEL]->(k:Channel)
                RETURN mm.meter_id AS meter, mm.role AS role, mm.gateway_id AS gateway, mm.cadence_s AS cadence_s,
                       collect(k.channel + '/' + k.phase + CASE WHEN size(coalesce(k.derived_from, [])) > 0
                               THEN ' (computed)' ELSE '' END) AS channels ORDER BY meter""", s=snap, id=asset_id)
            return {"node": asset_id, "relation": relation, "meters": [dict(r) for r in rows]}
        asset = c.NodeAsset.model_validate_json(self._run(
            "MATCH (a:Asset {snapshot_id: $s, asset_id: $id}) RETURN a.json AS j", s=snap, id=asset_id)[0]["j"])
        keep = ("asset_type", "equipment_class", "contracted_kw", "breaker_a", "pv_kwp", "inverter_kva", "battery_kwh",
                "phase_connection", "feeder_id", "zone_id")
        return {"node": asset_id, "relation": relation,
                "equipment": {k: v for k, v in asset.model_dump(mode="json").items() if k in keep and v is not None}}


def _bus_key(bus_id: str):
    tail = bus_id.lstrip("b")
    return (0, int(tail), "") if tail.isdigit() else (1, 0, bus_id)


def _branch_key(branch_id: str):
    kind, _, tail = branch_id.partition("-")
    return (kind != "line", int(tail) if tail.isdigit() else 0, branch_id)
