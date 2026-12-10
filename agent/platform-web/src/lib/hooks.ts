"use client";
import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { get } from "./api";
import type { Replay } from "./types";

export function useGet<T>(path: string | null, opts: { refetchMs?: number } = {}): UseQueryResult<T, Error> {
  return useQuery<T, Error>({
    queryKey: [path], queryFn: () => get<T>(path as string), enabled: path != null,
    refetchInterval: opts.refetchMs, retry: false, staleTime: 2000,
  });
}

/** The live feeder clock and per-house power (the replay service's latest scored step), polled. */
export const useReplay = () => useGet<Replay>("/v1/platform/replay", { refetchMs: 3000 });

/** True while the element is on screen and the tab is visible: three.js pauses rendering otherwise. */
export function useOnScreen<T extends Element>() {
  const ref = useRef<T>(null);
  const [on, setOn] = useState(true);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let inView = true, shown = !document.hidden;
    const update = () => setOn(inView && shown);
    const io = new IntersectionObserver(([e]) => { inView = e.isIntersecting; update(); });
    const vis = () => { shown = !document.hidden; update(); };
    io.observe(el);
    document.addEventListener("visibilitychange", vis);
    return () => { io.disconnect(); document.removeEventListener("visibilitychange", vis); };
  }, []);
  return [ref, on] as const;
}

export function useReducedMotion() {
  const [r, setR] = useState(false);
  useEffect(() => {
    const m = window.matchMedia("(prefers-reduced-motion: reduce)");
    const f = () => setR(m.matches);
    f();
    m.addEventListener("change", f);
    return () => m.removeEventListener("change", f);
  }, []);
  return r;
}
