"use client";
import { useSyncExternalStore } from "react";
import { FR, AR } from "./i18n-dict";

// The client space in English, French or Arabic. The English text is the key: a phrase missing from a dictionary
// shows in English, never as a key. The agent's own explanations are written by the agent (configs/locales).
export type Lang = "en" | "fr" | "ar";
export const LANGS: [Lang, string][] = [["en", "English"], ["fr", "Français"], ["ar", "العربية"]];
const KEY = "em.lang";
const listeners = new Set<() => void>();

function read(): Lang {
  const v = typeof window === "undefined" ? null : window.localStorage.getItem(KEY);
  return v === "fr" || v === "ar" ? v : "en";
}
/** A language change reloads the page: Next keeps a rendered page across a remount, so reloading is what reliably
 * re-renders every text. The consent window is not asked again for that reload (Consent.tsx reads the flag). */
export function setLang(l: Lang) {
  if (read() === l) return;
  window.localStorage.setItem(KEY, l);
  window.sessionStorage.setItem("em.langReload", "1");
  window.location.reload();
}
export function useLang(): Lang {
  return useSyncExternalStore((f) => { listeners.add(f); return () => listeners.delete(f); }, read, () => "en");
}

const DICT: Record<Lang, Record<string, string>> = { en: {}, fr: FR, ar: AR };

/** t("You have {n} alerts", { n: 3 }): translated, then the {names} filled in. */
export function translate(lang: Lang, s: string, vars?: Record<string, string | number>): string {
  let out = DICT[lang][s] ?? s;
  if (vars) for (const [k, v] of Object.entries(vars)) out = out.split(`{${k}}`).join(String(v));
  return out;
}
export function useT() {
  const lang = useLang();
  return Object.assign((s: string, vars?: Record<string, string | number>) => translate(lang, s, vars), { lang, dir: lang === "ar" ? "rtl" as const : "ltr" as const });
}

/** For the client space's components: a language change reloads the page (setLang), so a plain call
 * during render is enough. Only rendered after hydration (the Shell waits for the session). */
let scoped = false;
/** Only the customer space is translated: the Shell says which space renders. */
export const setI18nScope = (customer: boolean) => { scoped = customer; };
export const tr = (s: string, vars?: Record<string, string | number>) => translate(scoped ? read() : "en", s, vars);
