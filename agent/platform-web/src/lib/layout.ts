import type { Feeder } from "./types";

// The neighbourhood drawn from the feeder's own graph (buses, branches, houses on their buses). Metres, x east, z south.
export type V2 = [number, number];
export type Placed = { house: string; pos: V2; bus: string | null; path: V2[]; len: number[]; total: number; has_pv: boolean; has_battery: boolean };
export type Layout = {
  trafo: V2; houses: Placed[]; segments: [V2, V2][]; poles: V2[]; radius: number;
  /** false when the graph does not answer: houses stand on a circle and no line is drawn (never a made-up network) */
  graph: boolean;
};

const STEP = 20, SIDE = 13;

export function layoutFeeder(f: Feeder): Layout {
  const houses = f.houses;
  const edges = f.branches.filter((b) => b.from && b.to);
  if (!edges.length || !f.buses.length) {
    const r = Math.max(28, houses.length * 5.2);
    const placed = houses.map((h, i): Placed => {
      const a = (i / Math.max(1, houses.length)) * Math.PI * 2;
      const pos: V2 = [Math.cos(a) * r, Math.sin(a) * r];
      return { house: h.house, pos, bus: h.bus, path: [[0, 0], pos], len: [0, Math.hypot(...pos)], total: Math.hypot(...pos), has_pv: !!h.has_pv, has_battery: !!h.has_battery };
    });
    return { trafo: [0, 0], houses: placed, segments: [], poles: [], radius: r + 20, graph: false };
  }
  const adj = new Map<string, string[]>();
  for (const b of edges) {
    adj.set(b.from, [...(adj.get(b.from) || []), b.to]);
    adj.set(b.to, [...(adj.get(b.to) || []), b.from]);
  }
  const root = f.trafo_bus && adj.has(f.trafo_bus) ? f.trafo_bus : f.buses[0];
  const pos = new Map<string, V2>(), heading = new Map<string, number>(), parent = new Map<string, string | null>();
  const segments: [V2, V2][] = [];
  const queue: string[] = [];
  const start = (id: string, at: V2, h: number) => { pos.set(id, at); heading.set(id, h); parent.set(id, null); queue.push(id); };
  start(root, [0, 0], 0);
  let island = 0;
  const flush = () => {
    while (queue.length) {
      const id = queue.shift()!;
      const kids = (adj.get(id) || []).filter((k) => !pos.has(k));
      const base = heading.get(id)!, p = pos.get(id)!;
      kids.forEach((k, i) => {
        // the root fans out evenly; deeper buses continue roughly straight and branch to the sides
        const h = parent.get(id) == null ? base + (i / kids.length) * Math.PI * 2 : base + (kids.length === 1 ? 0 : (i - (kids.length - 1) / 2) * 0.9);
        const q: V2 = [p[0] + Math.cos(h) * STEP, p[1] + Math.sin(h) * STEP];
        pos.set(k, q); heading.set(k, h); parent.set(k, id); queue.push(k);
        segments.push([p, q]);
      });
    }
  };
  flush();
  for (const b of f.buses) if (!pos.has(b)) { island += 1; start(b, [-110 - island * 30, 60], 0); flush(); }

  const onBus = new Map<string, number>();
  const placed = houses.map((h): Placed => {
    const busPos = (h.bus ? pos.get(h.bus) : undefined) ?? pos.get(root)!;
    const k = onBus.get(h.bus || "") || 0;
    onBus.set(h.bus || "", k + 1);
    const hd = (h.bus ? heading.get(h.bus) : undefined) ?? 0;
    const side = (k % 2 === 0 ? 1 : -1) * SIDE;
    const along = Math.floor(k / 2) * 11;
    const at: V2 = [busPos[0] - Math.sin(hd) * side + Math.cos(hd) * along, busPos[1] + Math.cos(hd) * side + Math.sin(hd) * along];
    const chain: V2[] = [];
    for (let b = h.bus; b; b = parent.get(b) ?? null) chain.unshift(pos.get(b)!);
    const path: V2[] = [...chain, at];
    const len = [0];
    for (let i = 1; i < path.length; i++) len.push(len[i - 1] + Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]));
    return { house: h.house, pos: at, bus: h.bus, path, len, total: Math.max(len.at(-1) || 1, 1), has_pv: !!h.has_pv, has_battery: !!h.has_battery };
  });
  const all = [...placed.map((p) => p.pos), ...segments.flat()];
  const radius = Math.max(40, ...all.map((p) => Math.hypot(p[0], p[1]))) + 22;
  return { trafo: pos.get(root)!, houses: placed, segments, poles: [...pos.values()], radius, graph: true };
}
