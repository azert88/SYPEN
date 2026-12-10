"use client";
import { useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useMemo, useState } from "react";
import { Btn, Card, Chip, cx } from "@/components/ui";
import { ApiError, post, why } from "@/lib/api";
import { useGet } from "@/lib/hooks";
import type { Detail } from "@/lib/types";
import { cap, causeName, FAMILIES } from "@/lib/words";

type Tab = "approve" | "reject" | "cause" | "ask";
const TABS: [Tab, string, string][] = [
  ["approve", "Approve", "The diagnosis is right"],
  ["reject", "Reject", "The diagnosis is wrong"],
  ["cause", "Propose another cause", "You think it is something else"],
  ["ask", "Ask for an explanation", "You want to understand it"],
];
const QUICK = ["Explain this diagnosis in plain words for a field technician.",
  "Why not a meter fault rather than a real grid event?",
  "What evidence would change your mind?"];
type Note = { ok: boolean; text: string; follow?: string } | null;

/** One place where the STEG operator decides a case: approve, reject, propose another cause, or ask the agent. Every
 * answer goes through the agent and the approval service; nothing here decides by itself. */
export default function DecisionPanel({ id, det, canDecide }: { id: string; det: Detail; canDecide: boolean }) {
  const qc = useQueryClient();
  const agent = useGet<{ families: Record<string, string> }>("/v1/platform/agent", { refetchMs: 0 });
  const p = det.resource.proposal;
  const pending = det.resource.pending_approval_action_hashes;
  const recorded = det.trace.find((e) => e.type === "outcome_reviewed");
  const supported = (p?.hypotheses ?? []).filter((h) => h.status === "supported").map((h) => h.kind);
  const proposedKinds = [...new Set([...supported, ...(p?.hypotheses ?? []).filter((h) => h.status === "open").map((h) => h.kind)])];
  const byFamily = useMemo(() => {
    const out: Record<string, string[]> = {};
    for (const [k, f] of Object.entries(agent.data?.families ?? {})) (out[f] ??= []).push(k);
    return out;
  }, [agent.data]);

  const [tab, setTab] = useState<Tab>("approve");
  const [cause, setCause] = useState(""), [other, setOther] = useState(""), [reason, setReason] = useState(""), [question, setQuestion] = useState("");
  const [note, setNote] = useState<Note>(null), [busy, setBusy] = useState(false);
  const done = () => qc.invalidateQueries({ predicate: (q) => /platform\/(incidents|actions)|investigations|security/.test(String(q.queryKey[0])) });

  async function run(f: () => Promise<Note>) {
    setBusy(true); setNote(null);
    try { setNote(await f()); await done(); }
    catch (e) { setNote({ ok: false, text: e instanceof ApiError && e.status === 403 ? "This needs the STEG operator key." : why(e) }); }
    finally { setBusy(false); }
  }
  const ask = async (q: string) => post<{ incident_version: number; investigation_id: string }>(`/v1/investigations/${encodeURIComponent(id)}/questions`, { question: q.slice(0, 500) });
  const decideAll = (decision: "approved" | "rejected", why_: string) =>
    Promise.all(pending.map((h) => post("/v1/operator/decisions", { investigation_id: id, action_hash: h, decision, reason: why_ })));

  const approve = () => run(async () => {
    const c = cause || supported[0] || proposedKinds[0];
    await decideAll("approved", `the operator approved the diagnosis: ${causeName(c)}`);
    if (!recorded) await post(`/v1/platform/incidents/${encodeURIComponent(id)}/outcome`, { verified_cause: c, source: "operator" });
    return { ok: true, text: `Approved: ${pending.length ? `${pending.length} action${pending.length > 1 ? "s" : ""} approved, ` : ""}${recorded ? "cause already recorded" : `cause recorded as ${causeName(c)}`}. Its lesson waits on the Noosphere page to be shared.` };
  });
  const reject = () => run(async () => {
    await decideAll("rejected", reason.trim());
    const r = await ask(`The STEG operator rejects this diagnosis: ${reason.trim()}. Re-examine the evidence: which cause fits better, and why?`);
    return { ok: true, text: `Rejected${pending.length ? `, with its ${pending.length} action${pending.length > 1 ? "s" : ""}` : ""}. The agent re-examines the case as version ${r.incident_version}.`, follow: r.investigation_id };
  });
  const propose = () => run(async () => {
    const r = await ask(`The STEG operator proposes another cause: ${causeName(other)}.${reason.trim() ? ` ${reason.trim()}.` : ""} Test it against this case's evidence with your checks and say whether it fits better than your diagnosis, and why.`);
    return { ok: true, text: `Sent. The agent tests ${causeName(other)} as version ${r.incident_version}.`, follow: r.investigation_id };
  });
  const explain = (q: string) => run(async () => {
    const r = await ask(q);
    setQuestion("");
    return { ok: true, text: `Asked. The agent answers in version ${r.incident_version}.`, follow: r.investigation_id };
  });

  const box = "mt-1 block w-full rounded-lg border border-line bg-white px-3 py-2 text-[13.5px] font-normal outline-none focus:border-brand";
  return (
    <Card className="overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line bg-navy px-5 py-3.5 text-white">
        <h2 className="text-[15px] font-semibold tracking-tight">Your decision</h2>
        <p className="text-[12.5px] text-white/75">{!p ? "The agent is still investigating" : recorded ? `Cause recorded: ${causeName(String(recorded.verified_cause))}` : pending.length ? `${pending.length} action${pending.length > 1 ? "s wait" : " waits"} for you` : "The agent has decided; confirm or challenge it"}</p>
      </div>
      <div role="tablist" aria-label="Your decision" className="grid grid-cols-4 border-b border-line">
        {TABS.map(([k, label, sub]) => (
          <button key={k} role="tab" type="button" aria-selected={tab === k} onClick={() => { setTab(k); setNote(null); }}
            className={cx("border-b-2 px-4 py-3 text-left transition-colors", tab === k ? "border-brand bg-brand-soft/50" : "border-transparent hover:bg-slate-50")}>
            <span className={cx("block text-[13.5px] font-semibold", tab === k ? "text-brand" : "text-ink")}>{label}</span>
            <span className="block text-[12px] text-muted">{sub}</span>
          </button>
        ))}
      </div>
      <div role="tabpanel" className="p-5 text-[13.5px]">
        {!canDecide ? <p className="text-muted">Only the STEG operator decides a case.</p>
          : tab === "approve" ? (!p ? <p className="text-muted">Nothing to approve yet: the agent has not proposed.</p> : (
            <div className="flex flex-wrap items-end gap-4">
              <p className="min-w-[260px] flex-1 text-muted">Approving confirms the agent&rsquo;s cause, approves {pending.length ? `its ${pending.length} waiting action${pending.length > 1 ? "s" : ""}` : "the case (no action waits)"} and records the cause, so other sites can learn from it once you publish it.</p>
              {!recorded && <label className="text-[12px] font-semibold">The cause
                <select value={cause || supported[0] || proposedKinds[0]} onChange={(e) => setCause(e.target.value)} className={box}>
                  {proposedKinds.map((k) => <option key={k} value={k}>{cap(causeName(k))}{supported.includes(k) ? " (supported)" : ""}</option>)}</select></label>}
              <Btn variant="primary" disabled={busy || (!pending.length && !!recorded)} onClick={approve}>Approve the diagnosis</Btn>
            </div>))
          : tab === "reject" ? (
            <div className="space-y-3">
              <label className="block text-[12px] font-semibold">Why is it wrong? The agent reads your reason and re-examines the case.
                <textarea value={reason} onChange={(e) => setReason(e.target.value)} rows={2} maxLength={300} placeholder="e.g. the technician found the meter loose; the grid was fine" className={box} /></label>
              <Btn variant="danger" disabled={busy || !reason.trim()} onClick={reject}>Reject and re-examine</Btn>
            </div>)
          : tab === "cause" ? (
            <div className="flex flex-wrap items-end gap-4">
              <label className="text-[12px] font-semibold">The cause you suspect
                <select value={other} onChange={(e) => setOther(e.target.value)} className={box}>
                  <option value="">Choose a cause</option>
                  {FAMILIES.filter(([f]) => byFamily[f]?.length).map(([f, name]) => (
                    <optgroup key={f} label={name}>{byFamily[f].sort().map((k) => <option key={k} value={k}>{cap(causeName(k))}{proposedKinds.includes(k) ? " (the agent considered it)" : ""}</option>)}</optgroup>
                  ))}</select></label>
              <label className="min-w-[240px] flex-1 text-[12px] font-semibold">What makes you think so (optional)
                <input value={reason} onChange={(e) => setReason(e.target.value)} maxLength={200} placeholder="e.g. the same house had a loose neutral last month" className={box} /></label>
              <Btn variant="primary" disabled={busy || !other} onClick={propose}>Ask the agent to test it</Btn>
            </div>)
          : (
            <div className="space-y-3">
              <div className="flex flex-wrap gap-2">{QUICK.map((q) => <button key={q} type="button" disabled={busy} onClick={() => explain(q)} className="rounded-full border border-line bg-white px-3 py-1.5 text-[12.5px] hover:border-brand hover:text-brand">{q}</button>)}</div>
              <form onSubmit={(e) => { e.preventDefault(); if (question.trim()) explain(question.trim()); }} className="flex gap-2">
                <label htmlFor="ask-why" className="sr-only">Your question to the agent</label>
                <input id="ask-why" value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={500} placeholder="Or ask your own question about this case" className="min-w-0 flex-1 rounded-lg border border-line px-3 py-2 outline-none focus:border-brand" />
                <Btn variant="primary" disabled={busy || !question.trim()}>Ask</Btn>
              </form>
            </div>)}
        {note && (
          <p role="status" className={cx("mt-4 flex flex-wrap items-center gap-2", note.ok ? "text-ok" : "text-danger")}>
            <Chip tone={note.ok ? "ok" : "danger"}>{note.ok ? "Done" : "Not done"}</Chip>{note.text}
            {note.follow && <Link className="font-semibold text-brand hover:underline" href={`/steg/case/?id=${encodeURIComponent(note.follow)}`}>Follow the new version &rarr;</Link>}
          </p>
        )}
      </div>
    </Card>
  );
}
