"use client";
import { useSyncExternalStore } from "react";
import { getKey, setSession, storedMe, whoAmI, type Me } from "./api";

// The signed-in person lives in sessionStorage (this tab only); components read it through useSyncExternalStore.
let cache: Me | null | undefined;
const listeners = new Set<() => void>();
const emit = () => listeners.forEach((l) => l());

function snapshot(): Me | null {
  if (cache === undefined) cache = getKey() ? storedMe() : null;
  return cache;
}
export const useMe = () => useSyncExternalStore((l) => { listeners.add(l); return () => listeners.delete(l); }, snapshot, () => null);

export async function signIn(key: string): Promise<Me> {
  const me = await whoAmI(key.trim());
  setSession(key.trim(), me);
  cache = me;
  emit();
  return me;
}
export function signOut() {
  setSession("", null);
  cache = null;
  emit();
}

export type Space = "steg" | "manager" | "customer";
/** Which space a role lands in. The admin (ops) may open all three. */
export function spaceOf(role: string): Space {
  if (role === "client") return "customer";
  if (role === "tech_manager") return "manager";
  return "steg";
}
export const SPACE_HOME: Record<Space, string> = { steg: "/steg/", manager: "/manager/", customer: "/customer/" };
export const isAdmin = (me: Me | null) => me?.role === "ops" || me?.role === "admin";
export const spacesOf = (me: Me | null): Space[] => (isAdmin(me) ? ["steg", "manager", "customer"] : me ? [spaceOf(me.role)] : []);
