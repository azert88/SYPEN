// The live stream: audit entries pushed by the agent service as they are written (server-sent events).
// The browser's EventSource reconnects by itself and sends Last-Event-ID, so nothing is missed or repeated.

import { streamUrl } from "./api.js";

export function openStream({ onAudit, onBudget, onState }) {
  let es = null;
  let lastSeq = -1;

  const connect = () => {
    onState("connecting");
    es = new EventSource(streamUrl());
    es.onopen = () => onState("live");
    es.onerror = () => onState(es.readyState === EventSource.CLOSED ? "down" : "connecting");
    es.addEventListener("audit", (m) => {
      const e = JSON.parse(m.data);
      if (e.seq <= lastSeq) return;            // a reconnect can resend the last one
      lastSeq = e.seq;
      onAudit(e);
    });
    es.addEventListener("budget", (m) => onBudget(JSON.parse(m.data)));
  };

  connect();
  return { close: () => es && es.close() };
}
