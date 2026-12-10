"use client";
import { useQueryClient } from "@tanstack/react-query";
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { streamUrl } from "./api";
import { useMe } from "./session";

export type LinkState = "connecting" | "live" | "down" | "off";
type Live = { link: LinkState; budget: { tokens_remaining?: number; tokens_limit?: number; model?: string } | null };
const Ctx = createContext<Live>({ link: "off", budget: null });
export const useLive = () => useContext(Ctx);

const REFRESH = new Set(["agent_turn", "proposal", "policy_decision", "superseded", "agent_finished", "context",
  "hypotheses_initial", "execution_result", "action_rejected", "action_approved", "customer_reply", "outcome_reviewed", "workorder_opened"]);

/** The agent's audit trail as server-sent events: new entries refresh what is on screen (EventSource reconnects by itself). */
export function LiveProvider({ children }: { children: ReactNode }) {
  const me = useMe();
  const qc = useQueryClient();
  const canRead = me?.role === "operator" || me?.role === "ops" || me?.role === "admin";
  const [link, setLink] = useState<LinkState>("connecting");
  const [budget, setBudget] = useState<Live["budget"]>(null);

  useEffect(() => {
    if (!canRead) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const es = new EventSource(streamUrl("/v1/platform/stream"));
    es.onopen = () => setLink("live");
    es.onerror = () => setLink(es.readyState === EventSource.CLOSED ? "down" : "connecting");
    es.addEventListener("audit", (m) => {
      let e: { type?: string; incident_id?: string };
      try { e = JSON.parse((m as MessageEvent).data); } catch { return; }
      if (!e.type || !REFRESH.has(e.type)) return;
      clearTimeout(timer);          // a burst of turns refreshes once
      timer = setTimeout(() => {
        qc.invalidateQueries({ predicate: (q) => String(q.queryKey[0]).startsWith("/v1/platform/incidents") || String(q.queryKey[0]).startsWith("/v1/platform/actions")
          || String(q.queryKey[0]).startsWith("/v1/investigations") });
      }, 500);
    });
    es.addEventListener("budget", (m) => { try { setBudget(JSON.parse((m as MessageEvent).data)); } catch { /* keep the last */ } });
    return () => { clearTimeout(timer); es.close(); };
  }, [canRead, qc]);

  const value = useMemo<Live>(() => ({ link: canRead ? link : "off", budget }), [canRead, link, budget]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
