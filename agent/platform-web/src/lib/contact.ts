"use client";
import { useSyncExternalStore } from "react";
import type { Msg } from "./customer";
import { tr } from "./i18n";

// DEMO ONLY: the client's contact details and their notifications live in this browser (localStorage). Nothing is sent:
// an SMS or an e-mail is shown as it would be delivered. The alerts themselves are real (/v1/customer/messages).
export type Contact = { name: string; email: string; phone: string; sms: boolean; mail: boolean };
const EMPTY: Contact = { name: "", email: "", phone: "", sms: true, mail: true };
const listeners = new Set<() => void>();
const sub = (f: () => void) => { listeners.add(f); return () => listeners.delete(f); };
const ping = () => listeners.forEach((f) => f());
const cache = new Map<string, { raw: string | null; v: unknown }>();

function load<T>(key: string, fallback: T): T {
  const raw = window.localStorage.getItem(key);
  const hit = cache.get(key);
  if (hit && hit.raw === raw) return hit.v as T;          // a stable object for useSyncExternalStore
  let v: T = fallback;
  try {
    const p = raw ? JSON.parse(raw) : null;
    v = p == null ? fallback : Array.isArray(fallback) ? p : { ...fallback, ...p };
  } catch { /* a broken entry reads as empty */ }
  cache.set(key, { raw, v });
  return v;
}

export const contactKey = (house: string) => `em.contact.${house}`;
export const readKey = (house: string) => `em.notif.read.${house}`;

export function useContact(house: string): Contact {
  return useSyncExternalStore(sub, () => load(contactKey(house), EMPTY), () => EMPTY);
}
export function saveContact(house: string, c: Contact) { window.localStorage.setItem(contactKey(house), JSON.stringify(c)); ping(); }

export function useRead(house: string): string[] {
  return useSyncExternalStore(sub, () => load<string[]>(readKey(house), []), () => []);
}
export function markRead(house: string, ids: string[]) {
  const cur = new Set(load<string[]>(readKey(house), []));
  ids.forEach((i) => cur.add(i));
  window.localStorage.setItem(readKey(house), JSON.stringify([...cur])); ping();
}

export const maskPhone = (p: string) => (p.replace(/\D/g, "").length > 4 ? `${p.slice(0, 4)} ••• ${p.slice(-3)}` : p);

/** What would be delivered for one alert, on each channel the client chose. */
export function deliveries(m: Msg, c: Contact) {
  const out: { channel: "sms" | "email"; to: string; subject?: string; text: string }[] = [];
  if (c.sms && c.phone) out.push({ channel: "sms", to: maskPhone(c.phone), text: `STEG · SYPEN: ${tr(m.title)}. ${tr("Details in your customer space.")}` });
  if (c.mail && c.email) out.push({ channel: "email", to: c.email, subject: `[STEG] ${tr(m.title)}`, text: `${c.name ? `${tr("Hello")} ${c.name},\n\n` : ""}${tr(m.what_happened)}\n\n${tr("Open your customer space to see what the AI agent found and to answer.")}\n\nSTEG` });
  return out;
}
