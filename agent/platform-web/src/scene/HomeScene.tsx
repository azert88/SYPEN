"use client";
import { Canvas } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { useOnScreen, useReducedMotion } from "@/lib/hooks";
import type { V2 } from "@/lib/layout";
import Flow from "./Flow";
import HomeModel from "./HomeModel";
import { C } from "./palette";

const PATH: V2[] = [[-62, -26], [-38, -14], [-20, -6], [-7, 2]];
const len = PATH.reduce<number[]>((a, p, i) => (i ? [...a, a[i - 1] + Math.hypot(p[0] - PATH[i - 1][0], p[1] - PATH[i - 1][1])] : [0]), []);
const ROUTE = [{ key: "home", path: PATH, len, total: len.at(-1) ?? 1 }];

/** The customer's own home in 3D: roof solar, battery, the line to the pole. Power flows with the live kW of THIS meter. */
export default function HomeScene({ kw, pv, battery, height = 380 }: { kw: number | null; pv: boolean; battery: boolean; height?: number }) {
  const reduced = useReducedMotion();
  const [wrap, active] = useOnScreen<HTMLDivElement>();
  const power = useRef<Record<string, number>>({});
  useEffect(() => { power.current = kw == null ? {} : { home: kw }; }, [kw]);
  const pts = useMemo(() => PATH.map(([x, z]) => new THREE.Vector3(x, 6, z)), []);
  return (
    <div ref={wrap} className="relative overflow-hidden rounded-xl border border-line bg-gradient-to-b from-[#e6eef8] to-[#f3f6fb] shadow-card" style={{ height }}>
      <Canvas dpr={[1, 1.75]} frameloop={!active ? "never" : reduced ? "demand" : "always"} camera={{ fov: 36, near: 1, far: 600, position: [34, 30, 52] }} gl={{ antialias: true }}>
        <hemisphereLight args={["#ffffff", "#b9c8dc", 1.4]} />
        <directionalLight position={[30, 60, 25]} intensity={1.5} />
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.02, 0]}><circleGeometry args={[110, 64]} /><meshStandardMaterial color="#eef2f8" roughness={1} /></mesh>
        <HomeModel pv={pv} battery={battery} />
        {PATH.slice(1).map(([x, z], i) => (
          <mesh key={i} position={[x, 3.1, z]}><cylinderGeometry args={[0.4, 0.5, 6.2, 8]} /><meshStandardMaterial color={C.pole} /></mesh>
        ))}
        <Line points={pts} color={C.line} lineWidth={2.2} />
        <Line points={[new THREE.Vector3(-7, 6, 2), new THREE.Vector3(-4.2, 2.2, 5.2)]} color="#6f93d9" lineWidth={1.6} />
        <mesh position={[PATH[0][0], 3, PATH[0][1]]}><boxGeometry args={[6, 6, 6]} /><meshStandardMaterial color={C.trafo} /></mesh>
        <Flow routes={ROUTE} power={power} y={6.1} size={0.9} per={7} reduced={reduced} />
        <OrbitControls enablePan={false} enableZoom={false} minPolarAngle={0.5} maxPolarAngle={1.35} autoRotate={!reduced} autoRotateSpeed={0.5} target={[-14, 3, -4]} />
      </Canvas>
    </div>
  );
}
