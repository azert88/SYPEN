"use client";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { post, why } from "@/lib/api";
import { useGet, useReplay } from "@/lib/hooks";
import { Btn, Card, CardHead, Chip, type Tone } from "@/components/ui";

type Scenario = { id: string; tier: string; house: string; title: string; description: string };
const TIER: Record<string, Tone> = { easy: "ok", medium: "warn", hard: "danger" };
const BUSY = new Set(["starting", "running", "stopping"]);

/** Starts the demo stream a few steps before one scenario, so the jury sees one problem at a time. Shown only on a
 *  dataset that declares scenarios (the testbed); the answer key is never part of what it lists. */
export default function ScenarioPicker() {
  const list = useGet<Scenario[]>("/v1/platform/replay/scenarios");
  const rep = useReplay();
  const qc = useQueryClient();
  const [err, setErr] = useState<string | null>(null);
  if (!list.data?.length) return null;
  const busy = BUSY.has(rep.data?.state ?? "");
  const act = async (path: string, body?: unknown) => {
    setErr(null);
    try { await post(path, body ?? {}); } catch (e) { setErr(why(e)); }
    qc.invalidateQueries({ queryKey: ["/v1/platform/replay"] });
  };
  return (
    <Card className="mt-5">
      <CardHead title="Demo scenarios"
        note="Start the stream just before one problem, so you see one at a time."
        right={<Btn variant="danger" disabled={!busy} onClick={() => act("/v1/platform/replay/stop")}>Stop stream</Btn>} />
      <ul className="grid grid-cols-2 gap-3 p-4">
        {list.data.map((s) => (
          <li key={s.id} className="flex items-start justify-between gap-3 rounded-lg border border-line p-3">
            <div className="min-w-0">
              <p className="flex items-center gap-2 text-[13.5px] font-semibold"><Chip tone={TIER[s.tier] ?? "neutral"}>{s.tier}</Chip>{s.title}</p>
              <p className="mt-1 text-[12.5px] text-muted">{s.description}</p>
            </div>
            <Btn variant="primary" disabled={busy} title={busy ? "Stop the running stream first" : undefined}
              onClick={() => act("/v1/platform/replay/start", { scenario: s.id })}>Start here</Btn>
          </li>
        ))}
      </ul>
      {err && <p role="alert" className="px-5 pb-4 text-[12.5px] text-danger">{err}</p>}
    </Card>
  );
}
