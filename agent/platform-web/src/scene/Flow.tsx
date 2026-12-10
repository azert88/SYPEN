"use client";
import { useFrame } from "@react-three/fiber";
import { useMemo, useRef, type RefObject } from "react";
import * as THREE from "three";
import type { V2 } from "@/lib/layout";
import { C } from "./palette";

export type Route = { key: string; path: V2[]; len: number[]; total: number };

/**
 * Power flowing along the lines: a few particles per route, their speed following the live kW of that route
 * (toward the house when it draws, back toward the pole when it exports). One InstancedMesh, no allocation per frame;
 * a route without a reading shows no particles (nothing is made up). Reduced motion: still dots, no movement.
 */
export default function Flow({ routes, power, y, size = 0.85, per = 5, reduced }: {
  routes: Route[]; power: RefObject<Record<string, number>>; y: number; size?: number; per?: number; reduced: boolean;
}) {
  const mesh = useRef<THREE.InstancedMesh>(null);
  const dummy = useRef(new THREE.Object3D());
  const st = useRef({ n: -1, phase: new Float32Array(0), sign: new Int8Array(0) });
  const colIn = useMemo(() => new THREE.Color(C.flowIn), []);
  const colOut = useMemo(() => new THREE.Color(C.flowOut), []);
  const count = routes.length * per;

  useFrame((_, dt) => {
    const m = mesh.current;
    if (!m || !routes.length) return;
    const p = power.current || {};
    const S = st.current, dm = dummy.current;
    if (S.n !== routes.length) { S.n = routes.length; S.phase = new Float32Array(routes.length); S.sign = new Int8Array(routes.length).fill(2); }   // 2 = colour not set yet
    const { phase, sign } = S;
    for (let i = 0; i < routes.length; i++) {
      const r = routes[i], kw = p[r.key];
      const s = kw == null || Math.abs(kw) < 0.005 ? 0 : kw > 0 ? 1 : -1;
      if (s !== sign[i]) {
        sign[i] = s;
        for (let k = 0; k < per; k++) m.setColorAt(i * per + k, s < 0 ? colOut : colIn);
        if (m.instanceColor) m.instanceColor.needsUpdate = true;
      }
      if (s !== 0 && !reduced) phase[i] = (phase[i] + (dt * (5 + 9 * Math.min(Math.abs(kw), 6) / 6)) / r.total) % 1;
      for (let k = 0; k < per; k++) {
        const idx = i * per + k;
        if (s === 0) { dm.scale.setScalar(0); dm.position.set(0, -50, 0); dm.updateMatrix(); m.setMatrixAt(idx, dm.matrix); continue; }
        let u = (phase[i] + k / per) % 1;
        if (s < 0) u = 1 - u;
        const d = u * r.total;
        let j = 1;
        while (j < r.len.length - 1 && r.len[j] < d) j++;
        const a = r.path[j - 1], b = r.path[j], seg = r.len[j] - r.len[j - 1] || 1, t = (d - r.len[j - 1]) / seg;
        dm.position.set(a[0] + (b[0] - a[0]) * t, y, a[1] + (b[1] - a[1]) * t);
        dm.scale.setScalar(1);
        dm.updateMatrix();
        m.setMatrixAt(idx, dm.matrix);
      }
    }
    m.instanceMatrix.needsUpdate = true;
  });

  if (!count) return null;
  return (
    <instancedMesh ref={mesh} args={[undefined, undefined, count]} frustumCulled={false}>
      <sphereGeometry args={[size, 10, 8]} />
      <meshBasicMaterial toneMapped={false} />
    </instancedMesh>
  );
}
