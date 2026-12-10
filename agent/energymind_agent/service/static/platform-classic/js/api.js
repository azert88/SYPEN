// Talking to the agent service. The key lives in this tab's sessionStorage only.

const KEY = "em.key";

export function key() {
  try { return sessionStorage.getItem(KEY) || ""; } catch { return ""; }
}

export function setKey(k) {
  try { sessionStorage.setItem(KEY, k); } catch { /* private mode: the key lives in memory for this page */ }
  memory = k;
}

let memory = "";
const current = () => key() || memory;

export class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function call(method, path, body) {
  const res = await fetch(path, {
    method,
    headers: { "X-API-Key": current(), ...(body ? { "Content-Type": "application/json" } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const j = await res.json();
      detail = j.detail || (j.error && j.error.message) || detail;
    } catch { /* not JSON */ }
    throw new ApiError(res.status, typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}

export const get = (path) => call("GET", path);
export const post = (path, body) => call("POST", path, body);
export const streamUrl = () => `/v1/platform/stream?key=${encodeURIComponent(current())}`;
