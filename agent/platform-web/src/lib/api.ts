// Talking to the agent service. The key lives in this tab's sessionStorage only; it is sent as X-API-Key.
// Same origin in production; in dev NEXT_PUBLIC_API points at the running service.

export const API = (process.env.NEXT_PUBLIC_API ?? "").replace(/\/$/, "");
const KEY = "em.key";
const ME = "em.me";
let memory = "";

export type Me = { role: string; house: string | null; display: string };

export function getKey(): string {
  try { return sessionStorage.getItem(KEY) || memory; } catch { return memory; }
}
export function setSession(key: string, me: Me | null) {
  memory = key;
  try {
    if (key) sessionStorage.setItem(KEY, key); else sessionStorage.removeItem(KEY);
    if (me) sessionStorage.setItem(ME, JSON.stringify(me)); else sessionStorage.removeItem(ME);
  } catch { /* private mode: the key lives in memory for this page */ }
}
export function storedMe(): Me | null {
  try { const s = sessionStorage.getItem(ME); return s ? (JSON.parse(s) as Me) : null; } catch { return null; }
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) { super(message); this.status = status; }
}

async function call<T>(method: string, path: string, body?: unknown, key?: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API}${path}`, {
      method,
      headers: { "X-API-Key": key ?? getKey(), ...(body !== undefined ? { "Content-Type": "application/json" } : {}) },
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError(0, "the agent service does not answer");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const j = await res.json();
      detail = j.detail || j.error?.message || detail;
    } catch { /* not JSON */ }
    throw new ApiError(res.status, typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return (res.status === 204 ? null : await res.json()) as T;
}

export const get = <T,>(path: string) => call<T>("GET", path);
export const post = <T,>(path: string, body: unknown = {}) => call<T>("POST", path, body);
export const del = (path: string) => call<null>("DELETE", path);
export const whoAmI = (key: string) => call<Me>("GET", "/v1/me", undefined, key);

/** EventSource cannot send headers: the key goes in the query. */
export const streamUrl = (path: string) => `${API}${path}${path.includes("?") ? "&" : "?"}key=${encodeURIComponent(getKey())}`;

/** Why a call failed, in one sentence for the "unavailable" state. */
export function why(e: unknown): string {
  if (e instanceof ApiError) {
    if (e.status === 404) return "this service does not offer it yet (404)";
    if (e.status === 403) return "this key may not read it (403)";
    if (e.status === 401) return "the key is not known to the service (401)";
    return e.message;
  }
  return e instanceof Error ? e.message : String(e);
}
