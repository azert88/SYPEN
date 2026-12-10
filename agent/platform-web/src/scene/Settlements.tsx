"use client";
import { useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { GOVERNORATES, project, type Pt } from "@/lib/geo";

// Frontend only: a picture of where people live, not data. Towns stand around each governorate seat (bigger for the big
// cities), villages are scattered inside the outline, denser near the seats. A fixed seed: the same map on every visit.
const DEPTH = 0.6;
const SIZE: Record<string, number> = { Tunis: 2.6, Sfax: 2.1, Sousse: 1.8, Ariana: 1.4, "Ben Arous": 1.4, Nabeul: 1.4, Monastir: 1.3, Bizerte: 1.3, Kairouan: 1.3, Gabes: 1.2 };

function rng(seed: number) {
  return () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32; };
}

function inside([x, y]: Pt, rings: Pt[][]): boolean {
  let n = 0;
  for (const r of rings) for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
    const [xi, yi] = r[i], [xj, yj] = r[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) n++;
  }
  return n % 2 === 1;
}

type Item = { x: number; y: number; w: number; h: number; d: number; turn: number };

export function placeSettlements(rings: Pt[][]): { houses: Item[]; blocks: Item[] } {
  const r = rng(20180101), houses: Item[] = [], blocks: Item[] = [];
  const seats = GOVERNORATES.map((g) => ({ p: project(g.lon, g.lat) as Pt, k: SIZE[g.name] ?? 1 }));
  const add = (list: Item[], p: Pt, w: number, h: number) => {
    if (inside(p, rings)) list.push({ x: p[0], y: p[1], w, h, d: w * (0.8 + r() * 0.4), turn: r() * Math.PI });
  };
  for (const { p, k } of seats) {
    for (let i = 0; i < Math.round(7 * k); i++) {                    // the centre: taller blocks
      const a = r() * 2 * Math.PI, d = Math.sqrt(r()) * 0.8 * k;
      add(blocks, [p[0] + Math.cos(a) * d, p[1] + Math.sin(a) * d], 0.34 + r() * 0.16, 0.6 + r() * 0.9 * k);
    }
    for (let i = 0; i < Math.round(22 * k); i++) {                   // the suburbs: houses
      const a = r() * 2 * Math.PI, d = 0.6 + Math.sqrt(r()) * 1.9 * k;
      add(houses, [p[0] + Math.cos(a) * d, p[1] + Math.sin(a) * d], 0.24 + r() * 0.08, 0.2);
    }
  }
  const all = rings.flat(), xs = all.map((q) => q[0]), ys = all.map((q) => q[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  for (let tries = 0, made = 0; tries < 6000 && made < 90; tries++) {      // villages of a few houses
    const p: Pt = [x0 + r() * (x1 - x0), y0 + r() * (y1 - y0)];
    const near = Math.min(...seats.map((s) => Math.hypot(s.p[0] - p[0], s.p[1] - p[1])));
    if (r() > Math.exp(-near / 3.5) || !inside(p, rings)) continue;
    made++;
    for (let i = 0, n = 2 + Math.floor(r() * 4); i < n; i++) add(houses, [p[0] + (r() - 0.5) * 1.2, p[1] + (r() - 0.5) * 1.2], 0.22 + r() * 0.06, 0.18);
  }
  return { houses, blocks };
}

function Instances({ items, color, roof }: { items: Item[]; color: string; roof?: string }) {
  const body = useRef<THREE.InstancedMesh>(null), top = useRef<THREE.InstancedMesh>(null);
  useLayoutEffect(() => {
    const m = new THREE.Object3D();
    items.forEach((it, i) => {
      m.position.set(it.x, DEPTH + it.h / 2, -it.y); m.rotation.set(0, it.turn, 0); m.scale.set(it.w, it.h, it.d); m.updateMatrix();
      body.current?.setMatrixAt(i, m.matrix);
      if (top.current) {
        m.position.set(it.x, DEPTH + it.h + it.w * 0.3, -it.y); m.rotation.set(0, it.turn + Math.PI / 4, 0);
        m.scale.set(it.w * 0.78, it.w * 0.6, it.d * 0.78); m.updateMatrix(); top.current.setMatrixAt(i, m.matrix);
      }
    });
    if (body.current) body.current.instanceMatrix.needsUpdate = true;
    if (top.current) top.current.instanceMatrix.needsUpdate = true;
  }, [items]);
  return (
    <>
      <instancedMesh ref={body} args={[undefined, undefined, items.length]} raycast={() => null}>
        <boxGeometry /><meshStandardMaterial color={color} roughness={0.9} />
      </instancedMesh>
      {roof && (
        <instancedMesh ref={top} args={[undefined, undefined, items.length]} raycast={() => null}>
          <coneGeometry args={[1, 1, 4]} /><meshStandardMaterial color={roof} roughness={0.9} />
        </instancedMesh>
      )}
    </>
  );
}

export default function Settlements({ rings }: { rings: Pt[][] }) {
  const { houses, blocks } = useMemo(() => placeSettlements(rings), [rings]);
  return (
    <group>
      <Instances items={houses} color="#fff6e6" roof="#ef8f1c" />
      <Instances items={blocks} color="#f3e6cc" roof="#d9772a" />
    </group>
  );
}
