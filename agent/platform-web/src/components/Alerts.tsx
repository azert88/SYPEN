"use client";
import Link from "next/link";
import { useMemo } from "react";
import { familyOf, forSteg, headline, RESULT_TEXT, MANIP_TEXT, phaseOf, urgency, URGENCY, who, type Family } from "@/lib/domain";
import type { Incident } from "@/lib/types";
import { ago, pct } from "@/lib/words";
import { Card, Chip, Dot, Loading, Unavailable, cx, type Tone } from "./ui";
import { why } from "@/lib/api";
import { FamilyIcon } from "./Icons";

export const KIND_TONE: Record<Family, Tone> = { real: "danger", data: "info", normal: "ok", check: "warn", equipment: "warn", pending: "brand", manip: "warn" };
export const KindChip = ({ kind }: { kind: Family }) => <Chip tone={KIND_TONE[kind]}><FamilyIcon kind={kind} />{(kind === "manip" ? MANIP_TEXT : RESULT_TEXT[kind]).title}</Chip>;

export function WhoDecides({ row }: { row: Incident }) {
  const p = phaseOf(row);
  if (p === "investigating") return <Chip tone="brand">The agent is on it</Chip>;
  if (familyOf(row) === "equipment") return <Chip tone="ok">The AI sent the client an SMS</Chip>;   // the client's own equipment
  if (p === "person") return <Chip tone="warn">You decide</Chip>;
  if (p === "fallback") return <Chip tone="warn">Flagged for a person</Chip>;
  return <Chip tone="ok">Closed</Chip>;
}

const BAR: Record<number, string> = { 0: "border-l-danger", 1: "border-l-warn-bar", 2: "border-l-info", 3: "border-l-ok" };

/** Open cases STEG acts on, most urgent first: emergencies, then needs a decision, then data problems. */
export function openForSteg(rows: Incident[]) {
  return rows.filter((r) => forSteg(r) && urgency(r) < 3 && phaseOf(r) !== "superseded").sort((a, b) => urgency(a) - urgency(b) || (b.updated_at > a.updated_at ? 1 : -1));
}

/** The latest cases the agent finished (any run): Live shows the work done, not only what is still open. */
export function handledForSteg(rows: Incident[], n = 12) {
  return rows.filter((r) => ((forSteg(r) && urgency(r) === 3) || familyOf(r) === "equipment") && phaseOf(r) !== "superseded").sort((a, b) => (b.updated_at > a.updated_at ? 1 : -1)).slice(0, n);
}

export default function AlertsColumn({ rows, handled, error, loading, className }: { rows?: Incident[]; handled?: Incident[]; error?: Error | null; loading: boolean; className?: string }) {
  const open = useMemo(() => (rows ? openForSteg(rows) : []), [rows]);
  const done = useMemo(() => (handled ? handledForSteg(handled) : []), [handled]);
  const missingAudience = !!rows?.length && rows.every((r) => r.audience === undefined);
  const customerOnly = rows ? rows.filter((r) => r.audience === "customer" && urgency(r) < 3).length : 0;
  const groups = URGENCY.slice(0, 3).map((g, i) => ({ ...g, items: open.filter((r) => urgency(r) === i) })).filter((g) => g.items.length);

  return (
    <Card className={cx("flex min-h-0 flex-col", className)} aria-label="Alerts">
      <header className="flex items-baseline justify-between border-b border-line px-5 py-3.5">
        <h2 className="text-[15px] font-semibold">Alerts</h2>
        <span className="num text-[12.5px] text-muted">{open.length} open</span>
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto">
        {loading && <Loading label="Loading alerts" />}
        {error && <div className="p-4"><Unavailable what="alerts" reason={why(error)} /></div>}
        {rows && !open.length && <p className="p-5 text-[13px] text-muted">No open case for STEG right now. The agent is watching the feeder.</p>}
        {groups.map((g) => (
          <section key={g.name}>
            <h3 className="sticky top-0 z-10 flex items-center gap-2 bg-slate-50/95 px-5 py-2 text-[11px] font-semibold uppercase tracking-[0.08em] text-muted backdrop-blur">
              <Dot tone={g.tone} />{g.name} · <span className="num">{g.items.length}</span>
            </h3>
            <ul>
              {g.items.slice(0, 40).map((r) => {
                return (
                  <li key={r.investigation_id} className="em-in">
                    <Link href={`/steg/case/?id=${encodeURIComponent(r.investigation_id)}`}
                      className={cx("block border-b border-l-[3px] border-b-line px-5 py-3 transition-colors hover:bg-brand-soft/50", BAR[urgency(r)], urgency(r) === 0 && "bg-danger-soft/40")}>
                      <span className="flex items-baseline justify-between gap-3">
                        <b className="flex items-center gap-2 text-[14px] font-semibold">{urgency(r) === 0 && <span aria-hidden className="em-ping relative inline-flex h-2.5 w-2.5 rounded-full bg-danger" />}{who(r)}</b>
                        <span className="num shrink-0 text-[12px] text-muted">{ago(r.updated_at)}</span>
                      </span>
                      <span className="mt-0.5 block text-[13.5px] leading-snug">{headline(r)}</span>
                      <span className="mt-2 flex flex-wrap items-center gap-1.5">
                        <KindChip kind={familyOf(r)} />
                        {r.confidence != null && <span className="num text-[12px] text-muted">confidence {pct(r.confidence)}</span>}
                        <WhoDecides row={r} />
                      </span>
                    </Link>
                  </li>
                );
              })}
            </ul>
          </section>
        ))}
        {done.length > 0 && (
          <section aria-label="Recently handled by the agent">
            <h3 className="sticky top-0 z-10 flex items-center gap-2 bg-slate-50/95 px-5 py-2 text-[11px] font-semibold uppercase tracking-[0.08em] text-muted backdrop-blur">
              <Dot tone="ok" />Recently handled by the agent · <span className="num">{done.length}</span>
            </h3>
            <ul>
              {done.map((r) => (
                <li key={r.investigation_id}>
                  <Link href={`/steg/case/?id=${encodeURIComponent(r.investigation_id)}`}
                    className="block border-b border-l-[3px] border-b-line border-l-ok px-5 py-2.5 text-slate-600 transition-colors hover:bg-brand-soft/50">
                    <span className="flex items-baseline justify-between gap-3">
                      <b className="text-[13.5px] font-semibold">{who(r)}</b>
                      <span className="num shrink-0 text-[12px] text-muted">{ago(r.updated_at)}</span>
                    </span>
                    <span className="mt-0.5 block text-[13px] leading-snug">{headline(r)}</span>
                    <span className="mt-1.5 flex flex-wrap items-center gap-1.5"><KindChip kind={familyOf(r)} /><WhoDecides row={r} /></span>
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        )}
        {open.length > 120 && <p className="px-5 py-3 text-[12px] text-muted">Showing the most urgent. The full list is under Cases.</p>}
      </div>
      {(missingAudience || customerOnly > 0) && (
        <footer className="border-t border-line bg-slate-50 px-5 py-2.5 text-[12px] text-muted">
          {missingAudience
            ? "The service does not say who each alert is for yet, so every case is listed."
            : `${customerOnly} home-equipment case${customerOnly === 1 ? " goes" : "s go"} to the households, not to STEG.`}
        </footer>
      )}
    </Card>
  );
}
