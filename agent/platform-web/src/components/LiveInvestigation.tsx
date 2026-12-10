"use client";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { Async, Btn, Card, Chip, Unavailable, cx } from "@/components/ui";
import { phaseOf } from "@/lib/domain";
import { useGet } from "@/lib/hooks";
import type { Detail, Incident, Trace } from "@/lib/types";
import { cap, causeName, houseName, toolSentence } from "@/lib/words";

const STAGES = ["Detected", "Checking the grid", "Concluded", "Policy: who decides", "Acted / with a person"];

/** Where the durable workflow is (contracts InvestigationState): the stepper highlights this one. */
export function stageOf(state: string): number {
  switch (state) {
    case "evidence_received": return 0;
    case "proposing": return 2;
    case "policy_evaluated": return 3;
    case "awaiting_approval": case "executed": case "closed": case "unresolved": case "superseded": return 4;
    default: return 1;                       // investigating, retrieving
  }
}

/** The incident to show: the most recent one the agent is working on, else the latest one opened. */
export function pickCase(rows: Incident[] | undefined): Incident | null {
  const open = (rows ?? []).filter((r) => phaseOf(r) !== "superseded");
  const latest = (xs: Incident[]) => xs.reduce<Incident | null>((a, r) => (!a || (r.start ?? r.updated_at) > (a.start ?? a.updated_at) ? r : a), null);
  return latest(open.filter((r) => phaseOf(r) === "investigating")) ?? latest(open) ?? latest(rows ?? []);
}

type Cause = { name: string; status: "supported" | "open" | "eliminated"; line: string | null };

/** The causes, as the audit trail moved them (the classic UI's rule: only evidence moves a cause), settled by the proposal. */
export function causesOf(d: Detail): Cause[] {
  const m = new Map<string, Cause>();
  for (const e of d.trace) {
    const x = e as Record<string, unknown>;
    const names = (k: string) => (Array.isArray(x[k]) ? (x[k] as string[]) : []);
    if (e.type === "hypotheses_initial") for (const c of names("causes")) if (!m.has(c)) m.set(c, { name: c, status: "open", line: null });
    if (e.type !== "hypotheses_updated") continue;
    for (const c of names("still_open")) if (!m.has(c)) m.set(c, { name: c, status: "open", line: null });
    const source = String(x.source ?? ""), outcome = x.outcome ? String(x.outcome) : "";
    const line = (source === "footprint" ? outcome : `${source.replaceAll("_", " ")}: ${outcome}`).replaceAll("_", " ") || null;
    for (const c of names("supported")) m.set(c, { name: c, status: "supported", line });
    for (const c of names("eliminated")) m.set(c, { name: c, status: "eliminated", line });
  }
  for (const h of d.resource.proposal?.hypotheses ?? []) {
    const name = h.channel ? `${h.kind}:${h.channel}` : h.kind;
    m.set(name, { name, status: h.status, line: m.get(name)?.line ?? null });
  }
  const rank = { supported: 0, open: 1, eliminated: 2 };
  return [...m.values()].sort((a, b) => rank[a.status] - rank[b.status] || a.name.localeCompare(b.name));
}

/** The evidence weighed after the last check (the audit's belief_updated). */
export const weightsOf = (d: Detail): [string, number][] => {
  const last = d.trace.filter((e) => e.type === "belief_updated").at(-1) as { top?: [string, number][] } | undefined;
  return last?.top ?? [];
};

const CARD = { supported: "border-ok/40 bg-ok-soft/60", open: "border-info/30 bg-info-soft/60", eliminated: "border-line bg-slate-50 text-muted" } as const;
const WORD = { supported: "✓ SUPPORTED", open: "OPEN", eliminated: "RULED OUT" } as const;

/** What a check or a law screen found, in a few words (the turn's own result; nothing else is read out of it). */
function found(tool: string | undefined, raw: unknown): string {
  if (!tool || typeof raw !== "string") return "";
  let r: Record<string, unknown>;
  try { r = JSON.parse(raw); } catch { return ""; }
  if (r.ok === false) return "";
  if (tool === "run_check" && r.outcome) return String(r.outcome).replaceAll("_", " ");
  if (tool === "evaluate_laws" && r.laws && typeof r.laws === "object") {
    const v = Object.values(r.laws as Record<string, { status?: string }>);
    return `${v.filter((x) => x.status === "violated").length} violated, ${v.filter((x) => x.status === "verified").length} held`;
  }
  return "";
}

export default function LiveInvestigation({ rows }: { rows: Incident[] | undefined }) {
  const row = useMemo(() => pickCase(rows), [rows]);
  const id = row ? encodeURIComponent(row.investigation_id) : null;
  const d = useGet<Detail>(id ? `/v1/platform/incidents/${id}` : null, { refetchMs: 10000 });
  const t = useGet<Trace>(id ? `/v1/investigations/${id}/trace` : null, { refetchMs: 10000 });
  // the replay belongs to the case it was started on: a newer case ends it
  const [rp, setRp] = useState<{ id: string; n: number } | null>(null);
  const replay = rp && rp.id === row?.investigation_id ? rp.n : null;
  const setReplay = (n: number | null) => setRp(n == null || !row ? null : { id: row.investigation_id, n });
  const total = t.data?.turns.length ?? 0;
  useEffect(() => {
    if (replay == null) return;
    if (replay >= total) { const h = setTimeout(() => setReplay(null), 1500); return () => clearTimeout(h); }
    const h = setTimeout(() => setReplay(replay + 1), 1100);
    return () => clearTimeout(h);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [replay, total]);

  if (!row) return <Card className="mt-5 p-5 text-[13.5px] text-muted">No investigation yet. The agent is watching the feeder and opens one when the detector flags a house.</Card>;
  const working = phaseOf(row) === "investigating";
  const stage = stageOf(d.data?.resource.state ?? row.state);
  const types = d.data?.verdict?.window?.detector?.types ?? [];
  const turns = (t.data?.turns ?? []).slice(0, replay ?? undefined);

  return (
    <Card className="mt-5 overflow-hidden" aria-label="Live investigation">
      <header className="flex flex-wrap items-center gap-3 px-5 py-4">
        <Chip tone={working ? "danger" : "neutral"} className="uppercase tracking-wide">
          <span aria-hidden className={cx("inline-block h-2 w-2 rounded-full", working ? "animate-pulse bg-danger" : "bg-slate-400")} />{working ? "Live investigation" : "Latest investigation"}
        </Chip>
        <h2 className="text-[16px] font-semibold tracking-tight">The agent at work · {row.node ? houseName(row.node) : "the feeder"}</h2>
        {types.length > 0 && <span className="text-[12.5px] text-muted">model flagged {types.map((x) => x.replaceAll("_", " ")).join(", ")}</span>}
        <span className="ml-auto flex gap-2">
          <Btn variant="ghost" disabled={!total || replay != null} onClick={() => setReplay(0)} className="!text-brand">▶ Replay step by step</Btn>
          <Link href={`/steg/case/?id=${encodeURIComponent(row.investigation_id)}`} className="inline-flex items-center rounded-lg bg-brand px-3.5 py-2 text-[13px] font-semibold text-white hover:bg-[#174fb0]">Open the case</Link>
        </span>
      </header>

      <ol className="grid grid-cols-5 border-y border-line text-[12.5px]" aria-label="Stages of the investigation">
        {STAGES.map((s, i) => (
          <li key={s} aria-current={i === stage ? "step" : undefined}
            className={cx("border-b-[3px] px-5 py-2.5", i === stage ? "border-brand font-semibold text-ink" : i < stage ? "border-brand/35 text-ink/80" : "border-transparent text-muted")}>
            <span className="num mr-1.5">{i + 1}</span>{s}
          </li>
        ))}
      </ol>

      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        <Async q={d} what="this investigation">{(det) => {
          const causes = causesOf(det), w = weightsOf(det);
          const n = (s: Cause["status"]) => causes.filter((c) => c.status === s).length;
          return (
            <div className="border-r border-line p-5">
              <div className="flex items-baseline justify-between">
                <h3 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">Possible causes</h3>
                <p className="num text-[12px]"><span className="text-ok">{n("supported")} supported</span> · <span className="text-info">{n("open")} open</span> · <span className="text-muted">{n("eliminated")} ruled out</span></p>
              </div>
              {causes.length ? (
                <ul className="mt-3 grid grid-cols-2 gap-2.5">
                  {causes.map((c) => (
                    <li key={c.name} className={cx("rounded-lg border px-3.5 py-2.5", CARD[c.status])}>
                      <p className="flex items-baseline justify-between gap-2 text-[13.5px] font-medium"><span className={c.status === "eliminated" ? "line-through" : ""}>{cap(causeName(c.name))}</span><span className="num shrink-0 text-[10.5px] font-semibold tracking-wide">{WORD[c.status]}</span></p>
                      {c.line && c.status !== "open" && <p className="mt-0.5 text-[11.5px] text-muted">{c.line}</p>}
                    </li>
                  ))}
                </ul>
              ) : <p className="mt-3 text-[13px] text-muted">The causes appear once the investigation has opened.</p>}

              <h3 className="mt-6 text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">The agent&rsquo;s weights after the last check</h3>
              {w.length ? (
                <ul className="mt-3 space-y-2.5">
                  {w.map(([k, p]) => (
                    <li key={k} className="grid grid-cols-[150px_1fr_44px] items-center gap-3 text-[13px]">
                      <span>{k === "no_fault" ? "No fault" : cap(causeName(k))}</span>
                      <span className="h-2 rounded-full bg-slate-100"><span className="block h-2 rounded-full bg-brand" style={{ width: `${Math.round(p * 100)}%` }} /></span>
                      <span className="num text-right text-muted">{Math.round(p * 100)} %</span>
                    </li>
                  ))}
                </ul>
              ) : <p className="mt-3 text-[13px] text-muted">No weights yet: the agent has not run a check on this case.</p>}
            </div>
          );
        }}</Async>

        <div className="max-h-[520px] overflow-y-auto p-5">
          <h3 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">What the agent does, step by step{replay != null && <span className="ml-2 normal-case tracking-normal text-brand">replaying {replay} of {total}</span>}</h3>
          {t.isError ? <div className="mt-3"><Unavailable what="the agent's steps" reason={String(t.error.message)} /></div> : (
            <ol className="mt-3 space-y-3 text-[13px]">
              {turns.map((x) => {
                const res = found(x.tool, (x as { result_summary?: unknown }).result_summary);
                return (
                  <li key={`${x.n}${x.tool}`} className="rounded-lg bg-slate-50 px-3.5 py-2.5">
                    <p className="font-medium">{x.tool ? toolSentence(x.tool, x.args ?? {}) : "Reasoned"}{x.ok === false && <span className="font-normal text-danger"> · refused: {x.error}</span>}</p>
                    {res && <p className="mt-0.5 text-[12px] text-muted">{res}</p>}
                    {x.reasoning && <p className="mt-1 line-clamp-3 font-serif text-[12.5px] italic leading-snug text-muted" title={x.reasoning}>{x.reasoning}</p>}
                  </li>
                );
              })}
              {!turns.length && !t.isPending && <li className="text-muted">The agent has not taken a step yet.</li>}
              {working && replay == null && <li className="flex items-center gap-2 text-[12.5px] text-brand"><span aria-hidden className="h-2 w-2 animate-pulse rounded-full bg-brand" />working…</li>}
            </ol>
          )}
          {t.data?.draft?.summary && replay == null && <p className="mt-4 rounded-lg bg-brand-soft/60 px-3.5 py-2.5 text-[13px] leading-relaxed"><b>What the agent concluded.</b> {t.data.draft.summary}</p>}
        </div>
      </div>
    </Card>
  );
}
