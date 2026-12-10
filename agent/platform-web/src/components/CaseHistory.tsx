"use client";
import Link from "next/link";
import { familyOf, headline, phaseOf, PHASE_TEXT } from "@/lib/domain";
import { useGet } from "@/lib/hooks";
import type { Detail, Incident } from "@/lib/types";
import { actionName, ago, causeName, pct } from "@/lib/words";
import { KindChip } from "./Alerts";
import { Chip } from "./ui";

/** One past or open case on a house, with what was done and what a person proved afterwards. */
export function CaseRow({ r }: { r: Incident }) {
  const d = useGet<Detail>(`/v1/platform/incidents/${encodeURIComponent(r.investigation_id)}`);
  const trace = d.data?.trace ?? [];
  const outcome = trace.filter((e) => e.type === "outcome_reviewed").at(-1);
  const inspection = trace.filter((e) => e.type === "inspection_reported").at(-1);
  const replies = trace.filter((e) => e.type === "customer_reply");
  const done = (d.data?.executed ?? []).length;
  return (
    <li className="grid grid-cols-[1.4fr_1fr_1.3fr_1.2fr] gap-4 border-b border-line px-5 py-3.5 text-[13px] last:border-0">
      <div>
        <Link href={`/steg/case/?id=${encodeURIComponent(r.investigation_id)}`} className="font-semibold hover:text-brand hover:underline">{headline(r)}</Link>
        <p className="mt-1 flex flex-wrap items-center gap-1.5"><KindChip kind={familyOf(r)} />
          {r.confidence != null && <span className="num text-[12px] text-muted">{pct(r.confidence)}</span>}</p>
        <p className="num mt-1 text-[12px] text-muted">{ago(r.updated_at)}</p>
      </div>
      <div><Chip tone={phaseOf(r) === "closed" ? "ok" : "warn"}>{PHASE_TEXT[phaseOf(r)]}</Chip></div>
      <div>
        <p className="text-[12px] font-semibold uppercase tracking-wider text-muted">Actions taken</p>
        <p>{done ? `${done} done` : "None yet"}{r.actions?.length ? `; proposed: ${r.actions.map(actionName).join(", ")}` : ""}</p>
      </div>
      <div>
        <p className="text-[12px] font-semibold uppercase tracking-wider text-muted">Proved by a person</p>
        <p>{outcome ? <>The true cause was <b>{causeName(String(outcome.verified_cause))}</b></> : inspection ? <>Inspection (simulated): {inspection.finding ? causeName(String(inspection.finding)) : "nothing wrong"}</> : "Not recorded yet"}</p>
        {replies.map((e, i) => <p key={i} className="mt-1 text-[12px] text-muted">Customer {e.agree ? "agrees" : "does not agree"}{e.comment ? `: “${String(e.comment)}”` : ""}</p>)}
      </div>
    </li>
  );
}
