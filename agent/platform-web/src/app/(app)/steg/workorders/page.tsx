"use client";
import Link from "next/link";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Async, Btn, Card, Chip, PageTitle, cx } from "@/components/ui";
import { post, why } from "@/lib/api";
import { dataClock, WO_NEXT, WO_STATUS } from "@/lib/domain";
import { useGet } from "@/lib/hooks";
import type { WorkOrders } from "@/lib/types";
import { actionName, ago, houseName } from "@/lib/words";

const PATH = "/v1/platform/workorders";
const MOVE: Record<string, string> = { in_progress: "Start", done: "Mark done", cancelled: "Cancel" };
// the inspector's report closes the order that asked for the visit (the service writes this note, coordination/workorders.py)
const byInspection = (note: string) => note.startsWith("inspection reported");

type Pending = { investigation_id: string; incident_id: string; action: string; action_hash: string; title: string | null;
  node_id: string | null; work_order: { who: string; what: string; where: string; due: string; checklist: string[] } | null };

/** Field actions the agent proposed that wait for a person: approving one opens its work order. */
function Waiting() {
  const q = useGet<{ pending: Pending[] }>(`${PATH}/pending`, { refetchMs: 10000 });
  const qc = useQueryClient();
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<Record<string, { ok: boolean; text: string }>>({});
  const [why_, setWhy] = useState<Record<string, string>>({});

  async function decide(w: Pending, decision: "approved" | "rejected") {
    setBusy(w.action_hash);
    try {
      await post("/v1/operator/decisions", { investigation_id: w.investigation_id, action_hash: w.action_hash, decision,
        reason: decision === "rejected" ? (why_[w.action_hash] ?? "").trim() : "approved from the work orders page" });
      setMsg((m) => ({ ...m, [w.action_hash]: { ok: true, text: decision === "approved" ? "Approved. Its work order opens below as soon as the action runs." : "Rejected. Your reason is in the audit trail." } }));
    } catch (e) { setMsg((m) => ({ ...m, [w.action_hash]: { ok: false, text: why(e) } })); }
    setBusy(null);
    qc.invalidateQueries({ predicate: (x) => String(x.queryKey[0]).startsWith(PATH) });
  }

  return (
    <Card className="mb-5">
      <div className="flex items-baseline justify-between border-b border-line px-5 py-3.5">
        <h2 className="text-[15px] font-semibold tracking-tight">Waiting for your approval <span className="num ml-1 text-muted">{q.data?.pending.length ?? ""}</span></h2>
        <p className="text-[12.5px] text-muted">Visits the agent proposed. Approving one opens its work order.</p>
      </div>
      <Async q={q} what="the actions waiting">{(d) => d.pending.length ? (
        <ul className="divide-y divide-line">
          {d.pending.map((w) => (
            <li key={w.action_hash} className="grid grid-cols-[minmax(0,1fr)_auto] items-start gap-x-6 gap-y-2 px-5 py-4 text-[13px]">
              <div className="min-w-0">
                <p className="font-semibold">{w.title || actionName(w.action)}{w.node_id ? ` · ${houseName(w.node_id)}` : ""}</p>
                {w.work_order && <p className="mt-0.5 text-muted">{w.work_order.who} · {w.work_order.what} · due {dataClock(w.work_order.due)}</p>}
                <Link href={`/steg/case/?id=${encodeURIComponent(w.investigation_id)}`} className="text-[12.5px] text-brand hover:underline">Open the case</Link>
              </div>
              <div className="flex flex-wrap items-center justify-end gap-2">
                <label className="sr-only" htmlFor={`why-${w.action_hash}`}>Reason to reject</label>
                <input id={`why-${w.action_hash}`} value={why_[w.action_hash] ?? ""} onChange={(e) => setWhy((m) => ({ ...m, [w.action_hash]: e.target.value }))}
                  placeholder="Reason, to reject" className="w-48 rounded-lg border border-line px-2.5 py-1.5 text-[12.5px] outline-none focus:border-brand" />
                <Btn disabled={busy === w.action_hash || !(why_[w.action_hash] ?? "").trim()} variant="danger" onClick={() => decide(w, "rejected")}>Reject</Btn>
                <Btn disabled={busy === w.action_hash} variant="primary" onClick={() => decide(w, "approved")}>Approve</Btn>
              </div>
              {msg[w.action_hash] && <p role="status" className={cx("col-span-2 text-[12.5px]", msg[w.action_hash].ok ? "text-ok" : "text-danger")}>{msg[w.action_hash].text}</p>}
            </li>
          ))}
        </ul>
      ) : <p className="p-5 text-[13px] text-muted">No visit waits for a decision.</p>}</Async>
    </Card>
  );
}

export default function WorkOrdersPage() {
  const q = useGet<WorkOrders>(PATH, { refetchMs: 10000 });
  const qc = useQueryClient();
  const [f, setF] = useState<string>("all");
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<{ id: string; text: string } | null>(null);

  const move = async (id: string, status: string) => {
    setBusy(id); setErr(null);
    try { await post(`/v1/workorders/${encodeURIComponent(id)}/status`, { status, note: "" }); }
    catch (e) { setErr({ id, text: why(e) }); }       // a 409 carries the service's own sentence
    setBusy(null);
    qc.invalidateQueries({ queryKey: [PATH] });
  };

  return (
    <>
      <PageTitle title="Work orders" sub="What a person is asked to do. The AI agent may send a technician or ask for a check on its own (you can cancel it); repairs and the rest wait for your approval. The agent never marks one done: a person does, or the inspector's report." />
      <Waiting />
      <Async q={q} what="the work orders">{(d) => {
        const total = Object.values(d.counts).reduce((a, b) => a + b, 0);
        const chips: [string, string, number][] = [["all", "All", total], ...Object.keys(d.counts).map((s): [string, string, number] => [s, WO_STATUS[s]?.name ?? s, d.counts[s]])];
        const rows = d.work_orders.filter((w) => f === "all" || w.status === f);
        return (
          <>
            <div role="group" aria-label="Status" className="mb-4 flex flex-wrap gap-2">
              {chips.map(([k, label, n]) => (
                <button key={k} aria-pressed={f === k} onClick={() => setF(k)}
                  className={cx("rounded-lg border px-3 py-1.5 text-[13px] font-medium transition-colors", f === k ? "border-brand bg-brand text-white" : "border-line bg-white text-ink hover:bg-slate-50")}>
                  {label} <span className="num opacity-80">{n}</span></button>
              ))}
            </div>
            <Card>
              {rows.length === 0 ? (
                <p className="p-6 text-[13px] text-muted">{total ? "No work order has this status." : "No work order yet. The AI agent opens one when it sends a technician or asks for a check; you approve the others above."}</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-[13.5px]">
                    <thead>
                      <tr className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">
                        {["Order", "Action", "Where", "Who", "Due", "Status", "Case", "Move it"].map((h) => <th key={h} scope="col" className="border-b border-line px-4 py-3 first:pl-5 last:pr-5">{h}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((w) => {
                        const st = WO_STATUS[w.status];
                        return (
                          <tr key={w.work_order_id} className="border-b border-line align-top last:border-0">
                            <td className="num whitespace-nowrap py-3 pl-5 pr-4 text-muted">{w.work_order_id}</td>
                            <td className="px-4 py-3"><b className="font-medium">{actionName(w.action)}</b><p className="mt-0.5 max-w-sm text-[12.5px] text-muted">{w.what}</p>
                              <p className="mt-1">{w.approval_id ? <Chip>approved by {w.approver_id}</Chip> : <Chip tone="brand">sent by the AI agent alone</Chip>}</p></td>
                            <td className="whitespace-nowrap px-4 py-3">{houseName(w.where)}</td>
                            <td className="px-4 py-3">{w.who}</td>
                            <td className="num whitespace-nowrap px-4 py-3">{dataClock(w.due)}</td>
                            <td className="px-4 py-3">
                              <Chip tone={st?.tone ?? "neutral"}>{st?.name ?? w.status}</Chip>
                              {byInspection(w.outcome_note) && <p className="mt-1 text-[12px] text-ok">Closed by the inspection</p>}
                              {w.outcome_note && <p className="mt-0.5 max-w-[14rem] text-[12px] text-muted">{w.outcome_note}</p>}
                              <p className="mt-0.5 text-[12px] text-muted">{ago(w.updated_at)}</p>
                            </td>
                            <td className="px-4 py-3">{w.investigation_id
                              ? <Link className="text-brand hover:underline" href={`/steg/case/?id=${encodeURIComponent(w.investigation_id)}`}>Open the case</Link>
                              : <span className="text-muted">none</span>}</td>
                            <td className="py-3 pl-4 pr-5">
                              <div className="flex flex-wrap gap-2">
                                {(WO_NEXT[w.status] ?? []).map((s) => (
                                  <Btn key={s} variant={s === "cancelled" ? "danger" : s === "done" ? "ok" : "primary"} disabled={busy === w.work_order_id} onClick={() => move(w.work_order_id, s)}>{MOVE[s] ?? s}</Btn>
                                ))}
                                {!(WO_NEXT[w.status] ?? []).length && <span className="text-[12.5px] text-muted">Final</span>}
                              </div>
                              {err?.id === w.work_order_id && <p role="alert" className="mt-1.5 max-w-[16rem] text-[12.5px] text-danger">{err.text}</p>}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>
          </>
        );
      }}</Async>
    </>
  );
}
