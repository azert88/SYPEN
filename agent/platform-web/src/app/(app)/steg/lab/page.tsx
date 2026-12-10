"use client";
import Link from "next/link";
import { useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import ScenarioPicker from "@/components/ScenarioPicker";
import { Async, Btn, Card, CardHead, Chip, Kpi, PageTitle, Unavailable, type Tone } from "@/components/ui";
import { ApiError, post, why } from "@/lib/api";
import { headline, phaseOf, PHASE_TEXT } from "@/lib/domain";
import { useGet } from "@/lib/hooks";
import type { Fault, Feeder, HouseTier, Incident, Injection, Pipeline } from "@/lib/types";
import { houseName } from "@/lib/words";

const TIER: Record<string, Tone> = { easy: "ok", medium: "warn", hard: "danger", control: "neutral" };
const TYPE: Record<string, string> = { A: "Solar and battery", B: "Grid only" };
const STATUS: Record<string, string> = {
  queued: "Queued: it goes in after the case under investigation.",
  injecting: "Writing the fault into the readings and scoring them.",
  "waiting for the clock": "Written into the readings just ahead of the clock: the detector scores it when the clock gets there.",
  investigating: "Detected. It is the agent's next case, or its case now.",
  "waiting for the agent's proposal": "Detected. The agent is investigating it.",
  "not flagged by the detector": "Our detector did not flag it: no case was opened.",
  done: "Done.", failed: "It could not be injected.",
};
const say = (s: string) => STATUS[s] ?? (s.startsWith("stopped") ? "Stopped: the stream stopped before its case was investigated." : s);

const n = (x: number | null | undefined) => (x == null ? "n/a" : x.toLocaleString("en-GB"));

function PipelineStrip() {
  const q = useGet<Pipeline>("/v1/platform/pipeline", { refetchMs: 10000 });
  return (
    <Async q={q} what="the pipeline">{(p) => {
      const cells: { label: string; value: string; sub: string; why?: string | null }[] = [
        { label: "1 Stream", value: n(p.stream.scored_steps), sub: `steps scored${p.stream.houses != null ? `, ${p.stream.houses} houses` : ""}`, why: p.stream.scored_steps == null ? p.stream.reason : null },
        { label: "2 Detect", value: n(p.detect.alarms), sub: "alarms raised" },
        { label: "3 Investigate", value: n(p.investigate.open), sub: `open, ${p.investigate.done} finished` },
        { label: "4 Decide", value: n(p.decide.awaiting), sub: `waiting for a person; ${p.decide.approved} approved, ${p.decide.rejected} rejected, ${p.decide.overridden} overridden` },
        { label: "5 Share", value: n(p.share.sealed), sub: `shared lessons; ${n(p.share.candidates)} candidates, ${n(p.share.retrieved)} reused`, why: p.share.sealed == null ? p.share.reason : null },
      ];
      return (
        <ol className="grid grid-cols-5 gap-3">
          {cells.map((c) => (
            <li key={c.label}><Kpi label={c.label} value={c.value} sub={c.why ? `not available: ${c.why}` : c.sub} /></li>
          ))}
        </ol>
      );
    }}</Async>
  );
}

function HouseTiers() {
  const q = useGet<HouseTier[]>("/v1/platform/replay/houses");
  if (q.isError && q.error instanceof ApiError && q.error.status === 404) return null;   // a dataset that declares no tiers
  return (
    <Card className="mt-5">
      <CardHead title="House tiers" note="How hard each house is for the detector. Control houses have no planted problem." />
      <Async q={q} what="the house tiers">{(rows) => (
        <table className="w-full text-left text-[13.5px]">
          <thead><tr className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">
            {["House", "Tier", "Type"].map((h) => <th key={h} scope="col" className="border-b border-line px-4 py-3 first:pl-5">{h}</th>)}
          </tr></thead>
          <tbody>
            {rows.map((h) => (
              <tr key={h.house_id} className="border-b border-line last:border-0">
                <td className="py-2.5 pl-5 pr-4 font-medium">{houseName(h.house_id)}</td>
                <td className="px-4 py-2.5"><Chip tone={TIER[h.tier] ?? "neutral"}>{h.tier}</Chip></td>
                <td className="px-4 py-2.5">{h.type} <span className="text-muted">{TYPE[h.type] ? `(${TYPE[h.type].toLowerCase()})` : ""}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}</Async>
    </Card>
  );
}

function TryIt() {
  const faults = useGet<Fault[]>("/v1/platform/try/faults");
  const feeder = useGet<Feeder>("/v1/platform/feeder");
  const rows = useGet<Injection[]>("/v1/platform/try", { refetchMs: 4000 });
  const inc = useGet<Incident[]>("/v1/platform/incidents", { refetchMs: 8000 });
  const qc = useQueryClient();
  const [house, setHouse] = useState("");
  const [fault, setFault] = useState("");
  const [out, setOut] = useState<{ ok: boolean; text: string } | null>(null);
  const houses = feeder.data?.houses.map((h) => h.house) ?? [];
  const chosen = faults.data?.find((f) => f.fault === (fault || faults.data[0]?.fault));

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setOut(null);
    try {
      const r = await post<Injection>("/v1/platform/try", { house: house || houses[0], fault: fault || faults.data?.[0]?.fault });
      setOut({ ok: true, text: `Sent to ${houseName(r.house)}, readings of ${r.data_start.slice(5, 16).replace("T", " ")} onward.` });
    } catch (x) { setOut({ ok: false, text: why(x) }); }
    qc.invalidateQueries({ queryKey: ["/v1/platform/try"] });
  };
  const concluded = (r: Injection) => {
    const c = inc.data?.find((i) => r.investigation_ids.includes(i.investigation_id));
    return c ? <Link className="text-brand hover:underline" href={`/steg/case/?id=${encodeURIComponent(c.investigation_id)}`}>{headline(c)} ({PHASE_TEXT[phaseOf(c)].toLowerCase()})</Link> : <span className="text-muted">nothing yet</span>;
  };

  return (
    <Card className="mt-5">
      <CardHead title="Try it" note="Break one meter yourself. The fault is written into that house's readings; the detector and the agent then handle it like any data." />
      {faults.isError ? <div className="p-4"><Unavailable what="the fault list" reason={why(faults.error)} /></div> : (
        <form onSubmit={submit} className="flex flex-wrap items-end gap-3 p-4">
          <label className="text-[12.5px] text-muted">House
            <select value={house || houses[0] || ""} onChange={(e) => setHouse(e.target.value)} className="mt-1 block rounded-lg border border-line bg-white px-3 py-2 text-[13px] text-ink">
              {houses.map((h) => <option key={h} value={h}>{houseName(h)}</option>)}</select></label>
          <label className="text-[12.5px] text-muted">Fault
            <select value={fault || faults.data?.[0]?.fault || ""} onChange={(e) => setFault(e.target.value)} className="mt-1 block rounded-lg border border-line bg-white px-3 py-2 text-[13px] text-ink">
              {(faults.data ?? []).map((f) => <option key={f.fault} value={f.fault}>{f.fault.replaceAll("_", " ")}</option>)}</select></label>
          <Btn type="submit" variant="primary" disabled={!houses.length || !faults.data?.length}>Inject the fault</Btn>
          {chosen && <p className="basis-full text-[12.5px] text-muted">{chosen.description}</p>}
          {out && <p role={out.ok ? "status" : "alert"} className={out.ok ? "basis-full text-[12.5px] text-ok" : "basis-full text-[12.5px] text-danger"}>{out.text}</p>}
        </form>
      )}
      <Async q={rows} what="your injected faults">{(list) => list.length === 0
        ? <p className="border-t border-line px-5 py-4 text-[13px] text-muted">No fault injected yet. The stream has to be running for one to be accepted.</p>
        : (
          <table className="w-full border-t border-line text-left text-[13.5px]">
            <thead><tr className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">
              {["House", "Fault", "State", "What the agent concluded"].map((h) => <th key={h} scope="col" className="border-b border-line px-4 py-3 first:pl-5">{h}</th>)}
            </tr></thead>
            <tbody>
              {[...list].reverse().slice(0, 8).map((r) => (
                <tr key={r.injection_id} className="border-b border-line align-top last:border-0">
                  <td className="whitespace-nowrap py-3 pl-5 pr-4 font-medium">{houseName(r.house)}</td>
                  <td className="px-4 py-3">{r.fault ? r.fault.replaceAll("_", " ") : <span className="text-muted">hidden until the agent has proposed</span>}</td>
                  <td className="px-4 py-3 text-muted">{say(r.status)}{r.error ? ` ${r.error}` : ""}</td>
                  <td className="px-4 py-3">{concluded(r)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}</Async>
    </Card>
  );
}

export default function LabPage() {
  return (
    <>
      <PageTitle title="Test lab" sub="Run the stream on one problem at a time, see which houses are easy or hard, and break a meter yourself. The answer key is held by the inspection service and used only in the offline evaluation: the agent never sees it, and neither does this page." />
      <PipelineStrip />
      <ScenarioPicker />
      <HouseTiers />
      <TryIt />
    </>
  );
}
