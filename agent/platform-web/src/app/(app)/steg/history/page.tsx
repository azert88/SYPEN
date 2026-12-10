"use client";
import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Card, Chip, Loading, PageTitle, Unavailable, cx } from "@/components/ui";
import { API, get, why } from "@/lib/api";
import { sentence } from "@/lib/words";

type Ev = { seq: number; type: string; ts?: string; incident_id?: string } & Record<string, unknown>;
type Page = { events: Ev[]; next: number; total: number };
type Ready = { ready: boolean; reasons?: string[] };

const GROUPS: [string, string, (t: string) => boolean][] = [
  ["all", "Everything", () => true],
  ["agent", "The agent", (t) => /^(agent_|hypotheses_|context|inventory|law_screen|tool_call|llm_call|plan|claim_check|belief_|model_lead|proposal|investigation_)/.test(t)],
  ["people", "People decided", (t) => /^(action_|more_evidence|operator_question|outcome_reviewed|effect_reverted|workorder_)/.test(t)],
  ["policy", "Policy and actions", (t) => /^(policy_|execution_|value_|shadow_)/.test(t)],
  ["customer", "Customers", (t) => t === "customer_reply" || t.startsWith("customer_")],
  ["share", "Sharing and security", (t) => /^(card_|security_)/.test(t)],
];

async function loadAudit(): Promise<Page> {
  const head = await get<Page>("/v1/platform/events?after=999999999");      // clamps to the end: gives the total
  let from = Math.max(0, head.total - 400);
  const out: Ev[] = [];
  for (let i = 0; i < 8 && from < head.total; i++) {
    const p = await get<Page>(`/v1/platform/events?after=${from}`);
    if (!p.events.length) break;
    out.push(...p.events);
    from = p.next;
  }
  return { events: out, next: from, total: head.total };
}

/** /readyz re-walks the audit hash chain; it answers 503 with the reason when the chain is broken. */
async function loadReady(): Promise<Ready> {
  const r = await fetch(`${API}/readyz`);
  const j = (await r.json()) as Ready;
  return { ready: !!j.ready, reasons: j.reasons };
}

export default function HistoryPage() {
  const q = useQuery<Page, Error>({ queryKey: ["audit"], queryFn: loadAudit, refetchInterval: 15000, retry: false });
  const chain = useQuery<Ready, Error>({ queryKey: ["readyz"], queryFn: loadReady, refetchInterval: 30000, retry: false });
  const [g, setG] = useState("all");
  const [text, setText] = useState("");
  const rows = useMemo(() => {
    const test = GROUPS.find((x) => x[0] === g)![2];
    return (q.data?.events ?? []).filter((e) => test(e.type)).map((e) => ({ e, s: sentence(e) ?? e.type.replaceAll("_", " ") }))
      .filter((x) => !text || `${x.s} ${x.e.incident_id ?? ""}`.toLowerCase().includes(text.toLowerCase())).reverse();
  }, [q.data, g, text]);
  const broken = !!chain.data?.reasons?.some((r) => /audit chain/.test(r));

  return (
    <>
      <PageTitle title="History" sub="Everything the platform recorded: the agent's steps, every decision a person took, what customers answered, what was shared. Each entry is chained to the one before it." right={
        chain.isError ? <Chip tone="neutral">Chain check unavailable: {why(chain.error)}</Chip>
        : chain.data ? <Chip tone={broken ? "danger" : "ok"} className="px-3 py-1.5 text-[12.5px]">{broken ? "Hash chain BROKEN" : "Hash chain verified"}{q.data ? ` · ${q.data.total.toLocaleString("en-GB")} entries` : ""}</Chip> : null} />
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <div role="group" aria-label="Kind of entry" className="flex flex-wrap gap-2">
          {GROUPS.map(([k, label]) => <button key={k} aria-pressed={g === k} onClick={() => setG(k)} className={cx("rounded-lg border px-3 py-1.5 text-[13px] font-medium", g === k ? "border-brand bg-brand text-white" : "border-line bg-white hover:bg-slate-50")}>{label}</button>)}
        </div>
        <label className="ml-auto"><span className="sr-only">Search the history</span><input value={text} onChange={(e) => setText(e.target.value)} placeholder="Search a case or a word" className="w-64 rounded-lg border border-line bg-white px-3 py-2 text-[13px] outline-none focus:border-brand" /></label>
      </div>
      <Card>
        {q.isPending ? <Loading /> : q.isError ? <div className="p-4"><Unavailable what="the audit history" reason={why(q.error)} /></div> : (
          <ol>
            {rows.slice(0, 300).map(({ e, s }) => (
              <li key={e.seq} className="grid grid-cols-[110px_90px_1fr_auto] items-baseline gap-4 border-b border-line px-5 py-2.5 text-[13px] last:border-0">
                <span className="num text-[12px] text-muted">{String(e.ts ?? "").slice(0, 19).replace("T", " ")}</span>
                <span className="num text-[11.5px] text-slate-400">#{e.seq}</span>
                <span>{s}</span>
                {e.incident_id && <span className="num text-[11.5px] text-muted">{e.incident_id}</span>}
              </li>
            ))}
            {!rows.length && <li className="p-6 text-[13px] text-muted">No entry matches.</li>}
          </ol>
        )}
      </Card>
      {rows.length > 300 && <p className="mt-3 text-[12px] text-muted">Showing the latest 300 of {rows.length} matching entries.</p>}
    </>
  );
}
