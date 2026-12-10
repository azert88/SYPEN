"use client";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import * as THREE from "three";
import { Chip, Dot, cx } from "@/components/ui";
import { CENTRE, FEEDER_GOV, project, TUNIS, type Gov } from "@/lib/geo";
import { useOnScreen, useReducedMotion } from "@/lib/hooks";
import { layoutFeeder, type Layout } from "@/lib/layout";
import type { Feeder } from "@/lib/types";
import { kw as _kw } from "@/lib/domain";
import { houseName } from "@/lib/words";
import CountryMap, { DOT } from "./CountryMap";
import RegionSearch from "./RegionSearch";
import Neighbourhood from "./Neighbourhood";
import { houseShort } from "@/lib/words";
import { C, type Status } from "./palette";

export type Level = "tunisia" | "region" | "neighbourhood" | "house";
export type HouseInfo = { status: Status; caseText?: string; kw?: number | null };
const S = 0.02, DEPTH = 0.6;
const TUNIS_W = new THREE.Vector3(TUNIS[0], DEPTH, -TUNIS[1]);

type Goal = { pos: [number, number, number]; look: [number, number, number] };

/** Where a region's neighbourhood stands: FDR-1 at Tunis, any other one at its governorate seat. */
// the neighbourhood ground must not sit on the land top face, or the two flicker (z-fighting)
const LIFT = 0.03; // above the region overlay (+0.012) and the outline (+0.02)
function seatOf(g: Gov): [number, number, number] {
  if (g.name === FEEDER_GOV.name) return [TUNIS_W.x, DEPTH + LIFT, TUNIS_W.z];
  const [x, y] = project(g.lon, g.lat);
  return [x, DEPTH + LIFT, -y];
}

function goalFor(level: Level, layout: Layout | null, house: string | null, focus: Gov): Goal {
  if (level === "tunisia") return { look: [CENTRE[0], 0, -CENTRE[1]], pos: [CENTRE[0], 112, -CENTRE[1] + 48] };
  const base = seatOf(focus);
  if (level === "region") return { look: base, pos: [base[0], 11, base[2] + 6.5] };
  if (!layout) return { look: base, pos: [base[0], 11, base[2] + 6.5] };
  const R = layout.radius * S;
  if (level === "neighbourhood") return { look: base, pos: [base[0], R * 1.75 + 0.7, base[2] + R * 1.2 + 0.4] };
  const h = layout.houses.find((x) => x.house === house) ?? layout.houses[0];
  const p: [number, number, number] = [base[0] + h.pos[0] * S, DEPTH + 0.14, base[2] + h.pos[1] * S];
  return { look: p, pos: [p[0] + 0.42, p[1] + 0.34, p[2] + 0.55] };
}

/** Flies the camera to the pose of the current level (an exponential glide; one step when motion is reduced). */
function Rig({ goal, reduced }: { goal: Goal; reduced: boolean }) {
  const { camera, invalidate } = useThree();
  const look = useRef(new THREE.Vector3(goal.look[0], goal.look[1], goal.look[2]));
  const gp = useMemo(() => new THREE.Vector3(), []), gl = useMemo(() => new THREE.Vector3(), []);
  useEffect(() => { invalidate(); }, [goal, invalidate]);
  useFrame((_, dt) => {
    gp.set(...goal.pos); gl.set(...goal.look);
    const k = reduced ? 1 : 1 - Math.exp(-Math.min(dt, 0.1) * 2.6);
    camera.position.lerp(gp, k); look.current.lerp(gl, k); camera.lookAt(look.current);
    if (!reduced && (camera.position.distanceToSquared(gp) > 1e-5 || look.current.distanceToSquared(gl) > 1e-5)) invalidate();
  });
  return null;
}

function Redraw({ deps }: { deps: unknown[] }) {
  const invalidate = useThree((s) => s.invalidate);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { invalidate(); }, deps);
  return null;
}

/** The feeder marker at region level: a pulsing ring where FDR-1 stands. */
function Marker({ visible, reduced, size, onHover, onPick }: { visible: boolean; reduced: boolean; size: number; onHover: (g: Gov | null, at?: { x: number; y: number }) => void; onPick: (g: Gov) => void }) {
  const ring = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => { if (ring.current) ring.current.scale.setScalar(reduced ? 1.3 : 1 + ((clock.elapsedTime * 0.6) % 1) * 1.6); });
  if (!visible) return null;
  return (
    <group position={[TUNIS_W.x, TUNIS_W.y + 0.05, TUNIS_W.z]} scale={size}
      onPointerMove={(e) => { e.stopPropagation(); onHover(FEEDER_GOV, { x: e.nativeEvent.offsetX, y: e.nativeEvent.offsetY }); }}
      onPointerOut={() => onHover(null)} onClick={(e) => { e.stopPropagation(); onPick(FEEDER_GOV); }}>
      <mesh rotation={[-Math.PI / 2, 0, 0]}><circleGeometry args={[0.16, 24]} /><meshBasicMaterial color={C.line} /></mesh>
      <mesh ref={ring} rotation={[-Math.PI / 2, 0, 0]}><ringGeometry args={[0.2, 0.26, 40]} /><meshBasicMaterial color={C.line} transparent opacity={0.5} /></mesh>
    </group>
  );
}

export const LEVELS: [Level, string][] = [["tunisia", "Tunisia"], ["region", "Region"], ["neighbourhood", "Neighbourhood"], ["house", "House"]];

type Props = {
  feeder: Feeder | null; feederError: string | null; power: Record<string, number>; info: Record<string, HouseInfo>;
  level: Level; onLevel: (l: Level) => void; selected: string | null; onSelect: (h: string | null) => void; onOpen: (h: string) => void;
  /** the region the operator works on (FDR-1's own, Tunis, when the page opens) */
  region: Gov; onRegion: (g: Gov) => void;
  feederName?: string; height?: number; onReady?: () => void;
};

export default function LiveScene({ feeder, feederError, power, info, level, onLevel, selected, onSelect, onOpen, region, onRegion, feederName = "FDR-1", height = 560, onReady }: Props) {
  const reduced = useReducedMotion();
  const [wrap, active] = useOnScreen<HTMLDivElement>();
  const [hovered, setHovered] = useState<string | null>(null);
  const layout = useMemo(() => (feeder && feeder.houses.length ? layoutFeeder(feeder) : null), [feeder]);
  const powerRef = useRef<Record<string, number>>({});
  useEffect(() => { powerRef.current = power; }, [power]);
  const live = region.name === FEEDER_GOV.name;
  // another region has no data: its neighbourhood is FDR-1's drawing, every house grey, never FDR-1's statuses or power
  // only an emergency is coloured on the map; a house being checked keeps the normal look (its tooltip still says so)
  const status = useMemo(() => (live ? Object.fromEntries(Object.entries(info).filter(([, i]) => i.status === "red").map(([h]) => [h, "red"]))
    : Object.fromEntries((layout?.houses ?? []).map((h) => [h.house, "off"]))) as Record<string, Status>, [info, live, layout]);
  const noPower = useRef<Record<string, number>>({});
  const near = level === "neighbourhood" || level === "house";
  const [overGov, setOverGov] = useState<{ gov: Gov; x: number; y: number } | null>(null);
  const focus = region;
  const goal = useMemo(() => goalFor(level, layout, selected, focus), [level, layout, selected, focus]);
  const far = level === "tunisia" || level === "region";
  const onHoverGov = (g: Gov | null, at?: { x: number; y: number }) => setOverGov(g && at ? { gov: g, ...at } : null);
  // the operator chooses the region to work on and flies into its neighbourhood; only FDR-1's, in Tunis, is live
  const pickGov = (g: Gov) => { setOverGov(null); onSelect(null); onRegion(g); onLevel("neighbourhood"); };

  const tip = (h: string): ReactNode => {
    const i = info[h];
    const p = power[h];
    return (
      <>
        <p className="text-[13px] font-semibold">{houseName(h)}</p>
        <p className="mt-1"><Chip tone={i?.status === "red" ? "danger" : i?.status === "amber" ? "warn" : "ok"}>
          {i?.status === "red" ? "Real grid event" : i?.status === "amber" ? "Being checked" : "Normal"}</Chip></p>
        <p className="num mt-1.5 text-muted">{p == null ? "No live reading yet" : `${_kw(p)} now`}</p>
        {i?.caseText && <p className="mt-1 text-ink">{i.caseText}</p>}
        <p className="mt-1.5 text-[11px] text-brand">Click to open</p>
      </>
    );
  };

  return (
    <div ref={wrap} className="relative overflow-hidden rounded-2xl border border-[#c9dbea] bg-[#cfe0ee] shadow-card" style={{ height, cursor: overGov ? "pointer" : undefined }}>
      <Canvas dpr={[1, 1.75]} frameloop={!active ? "never" : reduced ? "demand" : "always"} camera={{ fov: 38, near: 0.05, far: 500, position: [CENTRE[0], 150, 80] }}
        gl={{ antialias: true, powerPreference: "high-performance" }} onCreated={({ scene }) => { scene.background = new THREE.Color(C.sea); onReady?.(); }}>
        <hemisphereLight args={["#ffffff", "#b9c8dc", 1.35]} />
        <directionalLight position={[30, 60, 20]} intensity={1.6} />
        <Rig goal={goal} reduced={reduced} />
        <Redraw deps={[power, info, hovered, level, selected, active, overGov?.gov.name, region]} />
        <CountryMap labels={far} towns={level === "tunisia"} reduced={reduced}
          tunis={Object.values(info).some((i) => i.status === "red") ? "red" : Object.values(info).some((i) => i.status === "amber") ? "amber" : "ok"} cells={{ interactive: level === "tunisia", hover: overGov?.gov ?? null, focus: level === "region" ? focus : null, onHover: onHoverGov, onPick: pickGov }} />
        <Marker visible={level === "region"} reduced={reduced} size={level === "tunisia" ? 6 : 1} onHover={onHoverGov} onPick={pickGov} />
        {layout && (
          <group key={region.name} position={seatOf(region)} scale={S} visible={level !== "tunisia"}>
            <Neighbourhood layout={layout} status={status} power={live ? powerRef : noPower} hovered={live ? hovered : null} selected={live ? selected : null}
              detail={live && level === "house" ? selected : null} reduced={reduced} showLabels={near && live} onHover={live ? setHovered : () => {}} pv={{}}
              onPick={(h) => { if (live) { onSelect(h); onLevel("house"); } }} tip={tip} />
          </group>
        )}
      </Canvas>

      {/* the level switch and the way in */}
      <div className="absolute left-3 top-3 flex items-center gap-2">
        <div role="group" aria-label="Zoom level" className="flex rounded-full border border-white/80 bg-white/90 p-1 text-[12.5px] shadow-[0_4px_14px_rgba(40,60,90,0.14)] backdrop-blur">
          {LEVELS.map(([l, text]) => (
            <button key={l} type="button" disabled={l === "house" && (!selected || !live)} aria-pressed={level === l} onClick={() => onLevel(l)}
              className={cx("rounded-full px-4 py-1.5 font-semibold transition-colors", level === l ? "bg-brand text-white shadow-[0_2px_6px_rgba(29,95,209,0.35)]" : "text-slate-600 hover:bg-slate-100 hover:text-ink", "disabled:text-slate-300 disabled:hover:bg-transparent")}>{text}</button>
          ))}
        </div>
      </div>
      <div className="absolute right-3 top-3"><RegionSearch onPick={pickGov} /></div>
      {level === "house" && selected && (
        <button type="button" onClick={() => onOpen(selected)} className="absolute right-3 top-14 rounded-lg bg-brand px-3.5 py-2 text-[13px] font-semibold text-white shadow-card hover:bg-[#174fb0]">
          Open {houseName(selected)} &rarr;
        </button>
      )}
      {overGov && level === "tunisia" && (
        <div role="tooltip" className="pointer-events-none absolute z-10 rounded-lg bg-white px-3 py-2 text-[12px] shadow-pop" style={{ left: Math.min(overGov.x + 14, 9999), top: overGov.y + 14 }}>
          <p className="text-[13px] font-semibold">{overGov.gov.name}</p>
          <p className="text-muted">{overGov.gov.name === FEEDER_GOV.name ? `Live: feeder ${feederName}. Click to work here.` : "No live data in this demo: click to see its neighbourhood, greyed."}</p>
        </div>
      )}
      {far && (
        <p className="absolute bottom-3 right-3 max-w-[260px] rounded-xl bg-white/80 px-3 py-1.5 text-right text-[11px] leading-snug text-slate-600 backdrop-blur">
          Governorate boundaries are approximate: the area nearest each governorate seat, cut to the country outline.
        </p>
      )}
      {level === "region" && (
        <button type="button" onClick={() => onLevel("neighbourhood")}
          className="absolute left-1/2 top-1/2 mt-9 -translate-x-1/2 rounded-lg bg-brand px-3 py-1.5 text-[12.5px] font-semibold text-white shadow-pop hover:bg-[#174fb0]">
          {live ? `Feeder ${feederName}${feeder ? ` · ${feeder.houses.length} houses` : ""}` : `${focus.name} neighbourhood · no live data`}
        </button>
      )}
      {!live && near && (
        <div role="status" className="absolute inset-x-3 top-14 mx-auto max-w-md rounded-xl border border-line bg-white/95 p-3.5 text-[12.5px] shadow-pop">
          <p className="font-semibold text-ink">{focus.name}: no live data in this demo</p>
          <p className="mt-1 text-muted">Frontend only: an illustration drawn with FDR-1&rsquo;s layout, every house greyed. No meter, case or reading of {focus.name} reaches the platform. The stream runs on one feeder, {feederName}, in {FEEDER_GOV.name}.</p>
          <button type="button" onClick={() => pickGov(FEEDER_GOV)} className="mt-2.5 rounded-lg bg-brand px-3 py-1.5 text-[12.5px] font-semibold text-white hover:bg-[#174fb0]">Back to {FEEDER_GOV.name}, live</button>
        </div>
      )}
      {near && layout && !layout.graph && (
        <p className="absolute bottom-12 left-3 max-w-sm rounded-lg bg-white/95 px-3 py-2 text-[12px] text-muted shadow-card">
          <b className="text-ink">Unavailable: the grid graph.</b> The houses are listed around the transformer; no line is drawn because the network is not known.
        </p>
      )}
      {(feederError || (feeder && !feeder.houses.length)) && near && (
        <p role="status" className="absolute inset-x-3 top-14 mx-auto max-w-md rounded-lg border border-dashed border-slate-300 bg-white/95 px-3 py-2 text-[12.5px] text-slate-600 shadow-card">
          <b className="text-slate-700">Unavailable: the feeder.</b> {feederError ?? "The service lists no houses."}
        </p>
      )}
      <ul className="absolute bottom-3 left-3 flex flex-wrap items-center gap-x-4 gap-y-1 rounded-full bg-white/90 px-4 py-1.5 text-[12px] text-slate-600 shadow-[0_4px_14px_rgba(40,60,90,0.12)] backdrop-blur" aria-label="Legend">
        {level === "tunisia" ? (
          <>
            <li className="flex items-center gap-1.5"><span aria-hidden className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: DOT[Object.values(info).some((i) => i.status === "red") ? "red" : "ok"] }} />Tunis, live</li>
            <li className="flex items-center gap-1.5"><span aria-hidden className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: DOT.peer }} />Noosphere site, shares case cards</li>
            <li className="flex items-center gap-1.5"><span aria-hidden className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: DOT.none }} />No live data</li>
            <li className="flex items-center gap-1.5"><span aria-hidden className="inline-block h-2 w-2 rounded-sm bg-[#ef8f1c]" />Homes and buildings (illustration)</li>
          </>
        ) : (
          <>
            {!live && <li className="flex items-center gap-1.5"><span aria-hidden className="inline-block h-2 w-2 rounded-full bg-slate-300" />No live data</li>}
            <li className="flex items-center gap-1.5"><span aria-hidden className="inline-block h-2 w-2 rounded-full bg-slate-400" />No emergency</li>
            <li className="flex items-center gap-1.5"><Dot tone="danger" />Emergency</li>
            <li className="flex items-center gap-1.5"><span aria-hidden className="inline-block h-2 w-2 rounded-full" style={{ background: C.flowIn }} />Power flowing now</li>
            {live && <li className="flex items-center gap-1.5"><span aria-hidden className="inline-block h-2 w-3 rounded-[2px]" style={{ background: C.panel }} />Solar panels{layout ? ` (${layout.houses.filter((h) => h.has_pv).map((h) => houseShort(h.house)).join(", ")})` : ""}</li>}
          </>
        )}
      </ul>
    </div>
  );
}
