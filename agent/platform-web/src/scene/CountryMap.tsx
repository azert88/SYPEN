"use client";
import { Html, Line } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { CITIES, FEEDER_GOV, GOVERNORATES, govAreas, project, type Gov, type Pt } from "@/lib/geo";
import { cx } from "@/components/ui";
import { C } from "./palette";
import Settlements from "./Settlements";

type Geo = { features: { geometry: { type: string; coordinates: number[][][][] | number[][][] } }[] };
const DEPTH = 0.6;

async function loadGeo(): Promise<Geo> {
  const r = await fetch("/platform/tunisia.geojson");
  if (!r.ok) throw new Error(`the outline of Tunisia did not load (${r.status})`);
  return r.json();
}

export type CellProps = {
  interactive: boolean; hover: Gov | null; focus: Gov | null;
  onHover: (g: Gov | null, at?: { x: number; y: number }) => void; onPick: (g: Gov) => void;
};

/** The 24 governorates as approximate areas (nearest seat, cut to the outline): hoverable at country level, one click picks. */
function Cells({ rings, interactive, hover, focus, onHover, onPick }: CellProps & { rings: Pt[][] }) {
  const cells = useMemo(() => govAreas(rings).map((a) => ({
    gov: a.gov,
    geo: new THREE.ShapeGeometry(a.polys.map((p) => new THREE.Shape(p.map(([x, y]) => new THREE.Vector2(x, y))))),
    lines: a.polys.map((p) => [...p, p[0]].map(([x, y]) => new THREE.Vector3(x, DEPTH + 0.015, -y))),
  })), [rings]);
  useEffect(() => () => cells.forEach((c) => c.geo.dispose()), [cells]);
  return (
    <group>
      {cells.map(({ gov, geo, lines }) => {
        const on = hover?.name === gov.name, sel = focus?.name === gov.name, live = gov.name === FEEDER_GOV.name;
        return (
          <group key={gov.name}>
            <mesh geometry={geo} rotation={[-Math.PI / 2, 0, 0]} position={[0, DEPTH + 0.012, 0]}
              raycast={interactive ? undefined : () => null}
              onPointerMove={(e) => { e.stopPropagation(); onHover(gov, { x: e.nativeEvent.offsetX, y: e.nativeEvent.offsetY }); }}
              onPointerOut={() => onHover(null)} onClick={(e) => { e.stopPropagation(); onPick(gov); }}>
              <meshBasicMaterial color={live ? C.line : on || sel ? "#f5a524" : C.line} transparent depthWrite={false} opacity={on ? 0.34 : sel ? 0.26 : live ? 0.1 : 0} />
            </mesh>
            {lines.map((pts, i) => <Line key={i} points={pts} color={on || sel ? "#6b5434" : "#c8b28c"} lineWidth={on || sel ? 1.5 : 0.6} />)}
          </group>
        );
      })}
    </group>
  );
}

/** Tunis's colour is the live feeder's real state; Sfax and Djerba are Noosphere sites (they share cards, no health is
 * known); every other city has no live data and stays neutral. No status is ever invented for a city. */
export type TunisState = "red" | "amber" | "ok";
export const PEER_CITIES: Record<string, string> = { Sfax: "Sfax factory", Djerba: "Djerba microgrid" };
export const DOT: Record<string, string> = { red: "#d92d20", amber: "#f08c00", ok: "#16a34a", peer: "#0e9aa7", none: "#8a8f98" };
// labels set to the west of their dot, as on a printed map, so the coastal cities do not collide
const LEFT = new Set(["Kairouan", "Kasserine", "Gafsa", "Tozeur", "Gabes"]);
const govOf = (city: string) => GOVERNORATES.find((g) => g.name === city) ?? (city === "Djerba" ? GOVERNORATES.find((g) => g.name === "Medenine") : undefined);

/** Thin arcs from Tunis to the Noosphere sites, a card travelling along each. */
function Links({ reduced }: { reduced: boolean }) {
  const [tx, ty] = project(10.18, 36.81);
  const arcs = useMemo(() => CITIES.filter((c) => PEER_CITIES[c.name]).map((c) => {
    const [x, y] = project(c.lon, c.lat);
    const curve = new THREE.QuadraticBezierCurve3(new THREE.Vector3(tx, DEPTH + 0.05, -ty),
      new THREE.Vector3((tx + x) / 2 + 4.5, DEPTH + 1.2, -(ty + y) / 2), new THREE.Vector3(x, DEPTH + 0.05, -y));
    return { name: c.name, curve, pts: curve.getPoints(48) };
  }), [tx, ty]);
  const dots = useRef<(THREE.Mesh | null)[]>([]);
  useFrame(({ clock }) => arcs.forEach((a, i) => {
    const m = dots.current[i];
    if (m) m.position.copy(a.curve.getPoint(reduced ? 0.5 : (clock.elapsedTime * 0.22 + i * 0.5) % 1));
  }));
  return (
    <group>
      {arcs.map((a, i) => (
        <group key={a.name}>
          <Line points={a.pts} color={DOT.peer} lineWidth={1.2} transparent opacity={0.55} />
          <mesh ref={(m) => { dots.current[i] = m; }}><sphereGeometry args={[0.16, 12, 12]} /><meshBasicMaterial color={DOT.peer} /></mesh>
        </group>
      ))}
    </group>
  );
}

function CityMarker({ name, tone, title, left, onPick }: { name: string; tone: string; title: string; left?: boolean; onPick?: () => void }) {
  return (
    <button type="button" onClick={onPick} title={title} aria-label={`${name}: ${title}`}
      className={cx("group pointer-events-auto flex items-center gap-1.5 whitespace-nowrap", left && "flex-row-reverse")}>
      <span className="relative grid h-4 w-4 place-items-center">
        <span aria-hidden className={cx("absolute inset-[-5px] rounded-full opacity-30", tone === "red" && "motion-safe:animate-ping")} style={{ background: DOT[tone] }} />
        <span aria-hidden className="relative h-3 w-3 rounded-full border-2 border-white shadow-[0_1px_3px_rgba(60,40,10,0.45)]" style={{ background: DOT[tone] }} />
      </span>
      <span className="rounded-md bg-white/75 px-1 text-[11.5px] font-semibold text-[#2b2418] shadow-[0_1px_2px_rgba(60,40,10,0.15)] group-hover:bg-white">{name}</span>
    </button>
  );
}

/** The country, extruded a little, with its outline and the cities. `towns`: houses and buildings over the whole country
 * (frontend only) and the Noosphere links, at country level. `tunis`: the live feeder's state. */
export default function CountryMap({ labels, cells, towns = false, tunis = "ok", reduced = false }: { labels: boolean; cells?: CellProps; towns?: boolean; tunis?: TunisState; reduced?: boolean }) {
  const q = useQuery({ queryKey: ["tunisia"], queryFn: loadGeo, staleTime: Infinity, retry: 1 });
  const parts = useMemo(() => {
    const g = q.data;
    if (!g) return null;
    const geom = g.features[0].geometry;
    const polys = (geom.type === "Polygon" ? [geom.coordinates] : geom.coordinates) as number[][][][];
    const shapes = polys.map((rings) => {
      const sh = new THREE.Shape(rings[0].map(([lo, la]) => new THREE.Vector2(...project(lo, la))));
      for (const hole of rings.slice(1)) sh.holes.push(new THREE.Path(hole.map(([lo, la]) => new THREE.Vector2(...project(lo, la)))));
      return sh;
    });
    const geometry = new THREE.ExtrudeGeometry(shapes, { depth: DEPTH, bevelEnabled: false });
    const lines = polys.map((rings) => rings[0].map(([lo, la]) => { const [x, y] = project(lo, la); return new THREE.Vector3(x, DEPTH + 0.02, -y); }));
    const rings = polys.map((r) => r[0].map(([lo, la]) => project(lo, la) as Pt));
    return { geometry, lines, rings };
  }, [q.data]);

  if (!parts) return null;
  return (
    <group>
      {/* shape y is north: rotating -90 deg about x makes north -z and the extrusion height */}
      <mesh geometry={parts.geometry} rotation={[-Math.PI / 2, 0, 0]}>
        <meshStandardMaterial attach="material-0" color={C.land} roughness={1} />
        <meshStandardMaterial attach="material-1" color={C.landSide} roughness={1} />
      </mesh>
      {/* a screen-width outline would cross the houses once zoomed in: drawn only at country / region level */}
      {labels && parts.lines.map((pts, i) => <Line key={i} points={pts} color={C.outline} lineWidth={1.1} />)}
      {towns && <Links reduced={reduced} />}
      {labels && cells && <Cells rings={parts.rings} {...cells} />}
      {towns && <Settlements rings={parts.rings} />}
      {labels && CITIES.map((c) => {
        const [x, y] = project(c.lon, c.lat);
        const live = c.name === FEEDER_GOV.name, peer = PEER_CITIES[c.name];
        const tone = live ? tunis : peer ? "peer" : "none";
        const title = live ? (tunis === "red" ? "live, an emergency is open" : tunis === "amber" ? "live, a case waits for a decision" : "live, no emergency")
          : peer ? `${peer}: a Noosphere site, shares case cards` : "no live data in this demo";
        const g = govOf(c.name);
        return (
          <group key={c.name} position={[x, DEPTH + 0.05, -y]}>
            <Html zIndexRange={[6, 0]} style={{ transform: LEFT.has(c.name) ? "translate(calc(-100% + 8px), -50%)" : "translate(-8px, -50%)" }}>
              <CityMarker name={c.name} tone={tone} title={title} left={LEFT.has(c.name)} onPick={g && cells ? () => cells.onPick(g) : undefined} />
            </Html>
          </group>
        );
      })}
    </group>
  );
}
