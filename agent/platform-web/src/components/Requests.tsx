"use client";
import { tr } from "@/lib/i18n";
import { useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Async, Btn, Card, CardHead, Chip, cx, type Tone } from "@/components/ui";
import { post, why } from "@/lib/api";
import { useGet } from "@/lib/hooks";
import { ago, houseName } from "@/lib/words";

// A request thread (agent/energymind_agent/infra/store.py threads): client <-> STEG, or the agent -> STEG (internal).
export type Msg = { author: "client" | "steg" | "agent"; text: string; at: string; by?: string };
export type Req = {
  request_id: string; house: string; subject: string; status: "open" | "answered" | "closed"; created_at: string;
  origin: "client" | "steg" | "agent"; messages: Msg[]; last_at: string;
};
type Threads = { requests: Req[]; open?: number };

const OP = "/v1/platform/requests", MINE = "/v1/customer/requests";
const area = "mt-1.5 w-full rounded-lg border border-line px-3 py-2 text-[13.5px] font-normal outline-none focus:border-brand";
const ORIGIN: Record<Req["origin"], [string, Tone]> = { client: ["From the client", "info"], steg: ["From STEG", "brand"], agent: ["From the AI agent", "warn"] };
const invalidate = (qc: ReturnType<typeof useQueryClient>, root: string) => qc.invalidateQueries({ predicate: (q) => String(q.queryKey[0]).startsWith(root) });

/** Whose turn it is, said for the reader. */
function StatusChip({ r, side }: { r: Req; side: "steg" | "client" }) {
  if (r.status === "closed") return <Chip>{tr("closed")}</Chip>;
  const ours = (r.status === "open") === (side === "steg");
  return <Chip tone={ours ? "warn" : "ok"}>{ours ? tr("your turn to answer") : side === "steg" ? tr("waiting for the client") : tr("waiting for STEG")}</Chip>;
}

function Thread({ r, side }: { r: Req; side: "steg" | "client" }) {
  const who = (m: Msg) => (m.author === "agent" ? "SYPEN AI agent" : m.author === "steg" ? (side === "steg" ? "STEG (you)" : tr("STEG")) : side === "client" ? tr("You") : houseName(r.house));
  return (
    <ol className="space-y-3 text-[13.5px]">
      {r.messages.map((m, i) => {
        const mine = (m.author === "steg") === (side === "steg") && m.author !== "agent";
        return (
          <li key={i} className={cx("max-w-[85%] rounded-xl px-4 py-3", mine ? "ml-auto bg-brand-soft/70" : m.author === "agent" ? "bg-warn-soft/70" : "bg-slate-100")}>
            <p className="text-[12px] text-muted">{who(m)} · {ago(m.at) || tr("just now")}</p>
            <p className="mt-1 whitespace-pre-wrap">{m.text}</p>
          </li>
        );
      })}
    </ol>
  );
}

function ReplyBox({ r, side, root }: { r: Req; side: "steg" | "client"; root: string }) {
  const qc = useQueryClient();
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<{ ok: boolean; t: string } | null>(null);
  const path = side === "steg" ? `${OP}/${encodeURIComponent(r.request_id)}/reply` : `${MINE}/${encodeURIComponent(r.request_id)}/messages`;
  async function send(ev: FormEvent) {
    ev.preventDefault(); setBusy(true); setNote(null);
    try { await post(path, { text: draft.trim() }); setDraft(""); setNote({ ok: true, t: side === "steg" ? "Sent. The client sees it in their space." : tr("Sent to STEG.") }); invalidate(qc, root); }
    catch (e) { setNote({ ok: false, t: why(e) }); }
    setBusy(false);
  }
  async function close() {
    setBusy(true);
    try { await post(`${OP}/${encodeURIComponent(r.request_id)}/close`); invalidate(qc, root); } catch (e) { setNote({ ok: false, t: why(e) }); }
    setBusy(false);
  }
  if (r.status === "closed") return <p className="mt-4 text-[13px] text-muted">{side === "steg" ? "Closed." : tr("STEG closed this request. Write a new one if you need to.")}</p>;
  if (side === "client" && r.origin === "agent") return null;
  return (
    <form onSubmit={send} className="mt-4">
      <label htmlFor={`reply-${r.request_id}`} className="text-[12.5px] font-semibold">{side === "steg" ? (r.origin === "agent" ? "Note for the record" : "Your reply to the client") : tr("Your answer")}</label>
      <textarea id={`reply-${r.request_id}`} value={draft} onChange={(e) => setDraft(e.target.value)} rows={3} maxLength={2000} className={area} placeholder={tr("Write in plain words.")} />
      <div className="mt-2 flex flex-wrap items-center gap-3">
        <Btn variant="primary" disabled={busy || !draft.trim()}>{tr("Send")}</Btn>
        {side === "steg" && <Btn type="button" disabled={busy} onClick={close}>Close the request</Btn>}
        {note && <span role="status" className={cx("text-[13px]", note.ok ? "text-ok" : "text-danger")}>{note.t}</span>}
      </div>
    </form>
  );
}

/** STEG writes first to one household. */
function WriteToClient({ onDone }: { onDone: (id: string) => void }) {
  const qc = useQueryClient();
  const feeder = useGet<{ houses: { house: string }[] }>("/v1/platform/feeder");
  const [house, setHouse] = useState(""), [subj, setSubj] = useState(""), [body, setBody] = useState("");
  const [note, setNote] = useState<{ ok: boolean; t: string } | null>(null);
  async function send(ev: FormEvent) {
    ev.preventDefault(); setNote(null);
    try {
      const t = await post<Req>(OP, { house, subject: subj.trim(), text: body.trim() });
      setSubj(""); setBody(""); setNote({ ok: true, t: `Sent to ${houseName(house)}.` }); invalidate(qc, OP); onDone(t.request_id);
    } catch (e) { setNote({ ok: false, t: why(e) }); }
  }
  const houses = feeder.data?.houses.map((h) => h.house) ?? [];
  return (
    <Card>
      <CardHead title="Write to a client" note="Only that household sees it" />
      <form onSubmit={send} className="space-y-3 p-5">
        <label className="block text-[12.5px] font-semibold">Household
          <select value={house} onChange={(e) => setHouse(e.target.value)} required className={area}>
            <option value="">Choose a house</option>
            {houses.map((h) => <option key={h} value={h}>{houseName(h)}</option>)}
          </select></label>
        <label className="block text-[12.5px] font-semibold">Subject
          <input value={subj} onChange={(e) => setSubj(e.target.value)} maxLength={120} className={area} placeholder="Meter visit on Monday" /></label>
        <label className="block text-[12.5px] font-semibold">Message
          <textarea value={body} onChange={(e) => setBody(e.target.value)} rows={4} maxLength={2000} className={area} /></label>
        <Btn variant="primary" disabled={!house || !body.trim()}>{tr("Send")}</Btn>
        {note && <p role="status" className={cx("text-[13px]", note.ok ? "text-ok" : "text-danger")}>{note.t}</p>}
      </form>
    </Card>
  );
}

type Box = "todo" | "all" | "agent" | "closed";
const BOXES: [Box, string][] = [["todo", "Your turn"], ["agent", "From the AI agent"], ["all", "All"], ["closed", "Closed"]];

/** The operator's side: every thread, whose turn it is, reply, close, and write first to a client. */
export function Inbox() {
  const q = useGet<Threads>(OP, { refetchMs: 8000 });
  const [sel, setSel] = useState<string | null>(null);
  const [box, setBox] = useState<Box>("todo");
  return (
    <Async q={q} what="the client requests">{(d) => {
      const all = d.requests;
      const rows = all.filter((r) => box === "all" || (box === "closed" ? r.status === "closed" : box === "agent" ? r.origin === "agent" && r.status !== "closed" : r.status === "open"));
      const cur = all.find((r) => r.request_id === sel) ?? rows[0];
      const count = (b: Box) => all.filter((r) => b === "all" || (b === "closed" ? r.status === "closed" : b === "agent" ? r.origin === "agent" && r.status !== "closed" : r.status === "open")).length;
      return (
        <div className="grid grid-cols-[380px_minmax(0,1fr)] items-start gap-5">
          <div className="space-y-5">
            <Card>
              <div className="flex flex-wrap gap-1.5 border-b border-line px-4 py-3" role="group" aria-label="Which requests">
                {BOXES.map(([b, label]) => (
                  <button key={b} onClick={() => setBox(b)} aria-pressed={box === b}
                    className={cx("rounded-full px-3 py-1 text-[12.5px] font-medium", box === b ? "bg-navy text-white" : "bg-slate-100 text-ink hover:bg-slate-200")}>{label} <span className="num opacity-70">{count(b)}</span></button>
                ))}
              </div>
              <ul className="max-h-[560px] overflow-y-auto">
                {rows.map((r) => (
                  <li key={r.request_id}>
                    <button onClick={() => setSel(r.request_id)} aria-current={cur?.request_id === r.request_id}
                      className={cx("block w-full border-b border-line px-5 py-3 text-left hover:bg-brand-soft/40", cur?.request_id === r.request_id && "bg-brand-soft/60")}>
                      <span className="flex items-baseline justify-between gap-2"><b className="text-[14px]">{houseName(r.house)}</b><span className="num text-[12px] text-muted">{ago(r.last_at)}</span></span>
                      <span className="mt-0.5 line-clamp-2 text-[13px] text-muted">{r.subject || r.messages.at(-1)?.text}</span>
                      <span className="mt-1.5 flex flex-wrap gap-1.5"><Chip tone={ORIGIN[r.origin][1]}>{ORIGIN[r.origin][0]}</Chip><StatusChip r={r} side="steg" /></span>
                    </button>
                  </li>
                ))}
                {!rows.length && <li className="p-5 text-[13px] text-muted">Nothing here.</li>}
              </ul>
            </Card>
            <WriteToClient onDone={(id) => { setSel(id); setBox("all"); }} />
          </div>
          <Card>
            <CardHead title={cur ? `${houseName(cur.house)} · ${cur.subject || tr("Request")}` : tr("Request")} right={cur ? <StatusChip r={cur} side="steg" /> : null} />
            <div className="p-5">
              {cur ? <><Thread r={cur} side="steg" /><ReplyBox key={cur.request_id} r={cur} side="steg" root={OP} /></> : <p className="text-[13px] text-muted">Select a request.</p>}
            </div>
          </Card>
        </div>
      );
    }}</Async>
  );
}

/** The customer's side: their threads with STEG (never the agent's internal ones), answer, write a new one. */
export function MyRequests() {
  const qc = useQueryClient();
  const q = useGet<Threads>(MINE, { refetchMs: 8000 });
  const [subj, setSubj] = useState(""), [body, setBody] = useState("");
  const [note, setNote] = useState<{ ok: boolean; t: string } | null>(null);
  async function send(ev: FormEvent) {
    ev.preventDefault();
    try {
      await post(MINE, { subject: subj.trim(), text: body.trim() });
      setSubj(""); setBody(""); setNote({ ok: true, t: tr("Sent to STEG.") }); invalidate(qc, MINE);
    } catch (e) { setNote({ ok: false, t: why(e) }); }
  }
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_380px] items-start gap-5">
      <Card>
        <CardHead title={tr("Your conversations with STEG")} />
        <Async q={q} what={tr("your requests")}>{(d) => (
          <ul className="divide-y divide-line">
            {d.requests.map((r) => (
              <li key={r.request_id} className="p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <b className="text-[14.5px]">{r.subject || tr("Request")}</b>
                  <span className="flex gap-1.5">{r.origin === "steg" && <Chip tone="brand">{tr("STEG wrote to you")}</Chip>}<StatusChip r={r} side="client" /></span>
                </div>
                <Thread r={r} side="client" />
                <ReplyBox r={r} side="client" root={MINE} />
              </li>
            ))}
            {!d.requests.length && <li className="p-5 text-[13px] text-muted">{tr("You have not written to STEG yet.")}</li>}
          </ul>
        )}</Async>
      </Card>
      <Card>
        <CardHead title={tr("Write to STEG")} />
        <form onSubmit={send} className="space-y-3 p-5">
          <label className="block text-[12.5px] font-semibold">{tr("Subject")}
            <input value={subj} onChange={(e) => setSubj(e.target.value)} maxLength={120} className={area} /></label>
          <label className="block text-[12.5px] font-semibold">{tr("Your message")}
            <textarea value={body} onChange={(e) => setBody(e.target.value)} rows={5} maxLength={1000} className={area} /></label>
          <Btn variant="primary" disabled={!body.trim()}>{tr("Send")}</Btn>
          {note && <p role="status" className={cx("text-[13px]", note.ok ? "text-ok" : "text-danger")}>{note.t}</p>}
          <p className="text-[12px] text-muted">{tr("Only STEG sees it. Your neighbours never do.")}</p>
        </form>
      </Card>
    </div>
  );
}
