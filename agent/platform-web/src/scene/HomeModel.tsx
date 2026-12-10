"use client";
import { useMemo } from "react";
import * as THREE from "three";
import { C } from "./palette";

// One house, detailed: walls, a gable roof, solar panels on the south slope, a battery cabinet, the meter and the
// service line to the pole. Shared by the operator's "House" level and the customer's own home. Units: metres.
export default function HomeModel({ pv, battery, tint = "#f6dccd", ground = true }: { pv: boolean; battery: boolean; tint?: string; ground?: boolean }) {
  const roof = useMemo(() => {
    const s = new THREE.Shape();
    s.moveTo(-5.4, 0); s.lineTo(0, 3.6); s.lineTo(5.4, 0); s.closePath();
    const g = new THREE.ExtrudeGeometry(s, { depth: 10.6, bevelEnabled: false });
    g.translate(0, 0, -5.3);
    return g;
  }, []);
  const tilt = Math.atan2(3.6, 5.4);
  return (
    <group>
      {ground && <mesh position={[0, 0.05, 0]} rotation={[-Math.PI / 2, 0, 0]}><planeGeometry args={[24, 20]} /><meshStandardMaterial color={tint} roughness={1} /></mesh>}
      <mesh position={[0, 2.8, 0]}><boxGeometry args={[10, 5.6, 10]} /><meshStandardMaterial color={C.wall} roughness={0.9} /></mesh>
      <mesh geometry={roof} position={[0, 5.6, 0]}><meshStandardMaterial color={C.roof} roughness={0.85} /></mesh>
      {pv && (
        <mesh position={[2.7, 7.42, 0]} rotation={[0, 0, -tilt]}>
          <boxGeometry args={[4.9, 0.12, 10]} /><meshStandardMaterial color={C.panelFrame} roughness={0.4} metalness={0.6} />
        </mesh>
      )}
      {pv && [-3.2, 0, 3.2].map((z) => (
        <mesh key={z} position={[2.78, 7.5, z]} rotation={[0, 0, -tilt]}>
          <boxGeometry args={[4.4, 0.18, 2.9]} /><meshStandardMaterial color={C.panel} emissive={C.panel} emissiveIntensity={0.35} roughness={0.25} metalness={0.45} />
        </mesh>
      ))}
      <mesh position={[0, 1.4, 5.05]}><boxGeometry args={[1.5, 2.8, 0.15]} /><meshStandardMaterial color={C.door} /></mesh>
      {[-3.3, 3.3].map((x) => <mesh key={x} position={[x, 3, 5.05]}><boxGeometry args={[1.8, 1.6, 0.12]} /><meshStandardMaterial color={C.glass} /></mesh>)}
      {battery && (
        <group position={[8.2, 0, 1.5]}>
          <mesh position={[0, 1.4, 0]}><boxGeometry args={[2.2, 2.8, 1.4]} /><meshStandardMaterial color="#e8edf5" roughness={0.6} /></mesh>
          <mesh position={[0, 2.2, 0.72]}><boxGeometry args={[0.9, 0.18, 0.05]} /><meshStandardMaterial color={C.flowOut} emissive={C.flowOut} emissiveIntensity={0.7} /></mesh>
        </group>
      )}
      <mesh position={[-4.2, 1.6, 5.15]}><boxGeometry args={[0.9, 1.2, 0.35]} /><meshStandardMaterial color="#59677c" /></mesh>
    </group>
  );
}
