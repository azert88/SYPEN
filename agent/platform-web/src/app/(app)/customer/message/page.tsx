"use client";
import { tr } from "@/lib/i18n";
import { useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "next/navigation";
import { Suspense, useMemo, useState } from "react";
import TimeChart from "@/components/TimeChart";
import { Async, Btn, Card, CardHead, Chip, ConfidenceBar, Crumbs, Loading, Unavailable, cx } from "@/components/ui";
import { post, why } from "@/lib/api";
import type { MsgDetail, Series } from "@/lib/customer";
import { RESULT_TEXT, type Result } from "@/lib/domain";
import { useGet } from "@/lib/hooks";
import { causeName, cap, LABELS, pct } from "@/lib/words";

const KIND_WORDS: Record<Result, string> = {
  real: tr("The investigation found something really happened on the network. STEG decides what to do."),
  data: tr("Your supply is fine: the investigation found a measurement was wrong. Nothing changes for you."),
  normal: tr("The investigation found normal use: nothing is wrong."),
  check: tr("The checks did not settle it, so a technician checks on site."),
  pending: tr("The AI agent is investigating now; its result appears here."),
  equipment: tr("The fault is on your own equipment (battery, solar panels or inverter), not on the network. We sent you an SMS."),
};

function Agree({ m, id }: { m: MsgDetail; id: string }) {
  const qc = useQueryClient();
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<{ ok: boolean; t: string } | null>(null);
  async function send(agree: boolean) {
    setBusy(true); setNote(null);
    try {
      await post(`/v1/customer/messages/${encodeURIComponent(id)}/reply`, { agree, comment: comment.trim() });
      setNote({ ok: true, t: tr("Thank you. Your answer went to STEG, on this case.") });
      qc.invalidateQueries({ predicate: (q) => String(q.queryKey[0]).startsWith("/v1/customer") });
    } catch (e) { setNote({ ok: false, t: why(e) }); } finally { setBusy(false); }
  }
  return (
    <Card>
      <CardHead title={tr("Do you agree?")} note={tr("STEG sees your answer on the case")} />
      <div className="p-5">
        {m.reply ? (
          <p className="text-[14px]">{tr("You answered:")} <Chip tone={m.reply.agree ? "ok" : "warn"}>{m.reply.agree ? tr("Yes, I agree") : tr("No, I do not agree")}</Chip>{m.reply.comment ? <span className="mt-2 block text-muted">&ldquo;{m.reply.comment}&rdquo;</span> : null}</p>
        ) : (
          <>
            <p className="text-[13.5px] text-muted">{tr("Does this match what you see at home? If not, tell us why: it helps STEG check the case.")}</p>
            <label htmlFor="comment" className="mt-4 block text-[12.5px] font-semibold">{tr("Your comment (optional)")}</label>
            <textarea id="comment" value={comment} onChange={(e) => setComment(e.target.value)} rows={3} className="mt-1.5 w-full rounded-lg border border-line px-3 py-2 text-[13.5px] outline-none focus:border-brand" />
            <div className="mt-3 flex items-center gap-3">
              <Btn variant="ok" disabled={busy} onClick={() => send(true)}>{tr("Yes, I agree")}</Btn>
              <Btn variant="danger" disabled={busy} onClick={() => send(false)}>{tr("No, I do not agree")}</Btn>
            </div>
          </>
        )}
        {note && <p role="status" className={cx("mt-3 text-[13px]", note.ok ? "text-ok" : "text-danger")}>{note.t}</p>}
      </div>
    </Card>
  );
}

function Found({ m }: { m: MsgDetail }) {
  const d = m.diagnosis;
  const col = (title: string, xs: string[], tone: "ok" | "warn" | undefined, empty: string) => (
    <div className="rounded-lg border border-line px-4 py-3">
      <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">{title}</p>
      {xs.length ? <ul className="mt-2 flex flex-wrap gap-1.5">{xs.map((k) => <li key={k}><Chip tone={tone}>{cap(causeName(k))}</Chip></li>)}</ul>
        : <p className="mt-2 text-[13px] text-muted">{empty}</p>}
    </div>
  );
  return (
    <Card>
      <CardHead title={tr("What the AI agent found")} note={tr("The same investigation STEG reads, about your home only")} />
      <div className="space-y-4 p-5">
        <p className="text-[13.5px]">The detector on your meter flagged {m.detected.label ? LABELS[m.detected.label] ?? m.detected.label.replaceAll("_", " ") : "an unusual reading"}.
          {" "}The agent then ran {m.checks_used ?? "its"} check{m.checks_used === 1 ? "" : "s"} on the readings{m.with_neighbours ? `, and compared them with ${m.with_neighbours} neighbouring home${m.with_neighbours === 1 ? "" : "s"} (not named here)` : ""}.</p>
        <div className="grid grid-cols-3 gap-3">
          {col(tr("Cause it supports"), d.supported, "warn", tr("None confirmed"))}
          {col(tr("Still possible"), d.open, undefined, tr("None left open"))}
          {col(tr("Ruled out"), d.ruled_out, "ok", tr("Nothing ruled out yet"))}
        </div>
        {m.explanation ? <details className="rounded-lg bg-slate-50 px-4 py-3"><summary className="cursor-pointer text-[13px] font-semibold text-brand">{tr("Read the agent's full reasoning (the technical log STEG reads)")}</summary><p className="mt-2 whitespace-pre-line text-[13px] leading-relaxed text-slate-700">{m.explanation}</p></details>
          : <p className="text-[13px] text-muted">{m.status === "open" ? tr("The agent is still investigating; its explanation appears here when it finishes.") : tr("The agent wrote no explanation for this alert.")}</p>}
      </div>
    </Card>
  );
}

function View({ id }: { id: string }) {
  const q = useGet<MsgDetail>(`/v1/customer/messages/${encodeURIComponent(id)}`, { refetchMs: 15000 });
  const ser = useGet<Series>("/v1/customer/series?hours=24");
  const lines = useMemo(() => (ser.data?.main_kw ? [{ label: tr("Power"), values: ser.data.main_kw, color: "#1d5fd1", fill: true }] : []), [ser.data]);
  return (
    <Async q={q} what={tr("this message")}>{(m) => {
      const kind: Result | undefined = m.kind ?? undefined;
      return (
        <>
          <Crumbs items={[{ href: "/customer/", label: tr("My home") }, { href: "/customer/messages/", label: tr("Alerts") }, { label: tr("Alert") }]} />
          <div className="grid grid-cols-[minmax(0,1fr)_340px] items-start gap-5">
            <Card className="p-7">
              <h1 className="text-[26px] font-semibold leading-tight tracking-tight">{tr(m.title)}</h1>
              <p className="mt-4 text-[15px] leading-[1.7]">{tr(m.what_happened)}</p>
              <div className="mt-5 grid grid-cols-3 gap-3" role="group" aria-label="What this is">
                {(["real", "data", kind && ["normal", "check", "pending"].includes(kind) ? kind : "check"] as Result[]).map((k) => (
                  <div key={k} aria-current={k === kind ? "true" : undefined} className={cx("rounded-xl border px-4 py-3", k === kind ? (k === "real" ? "border-danger bg-danger-soft/60" : k === "data" ? "border-info bg-info-soft/70" : "border-warn-bar bg-warn-soft/70") : "border-line bg-slate-50 opacity-55")}>
                    <p className="text-[14px] font-semibold">{tr(RESULT_TEXT[k].title)}</p>
                  </div>
                ))}
              </div>
              <p className="mt-3 text-[13.5px] text-muted">{kind ? KIND_WORDS[kind] : tr("The system looked and found this normal.")}</p>
              <div className="mt-5 rounded-lg bg-brand-soft/60 px-4 py-3"><p className="text-[12px] font-semibold uppercase tracking-wider text-brand">{tr("What to do")}</p><p className="mt-1 text-[14px]">{tr(m.what_to_do)}</p></div>
            </Card>
            <aside className="space-y-4">
              <Card className="p-5">
                <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">{tr("How sure the AI was")}</p>
                {m.confidence == null ? <p className="mt-2 text-[13px] text-muted">{tr("No confidence was recorded for this message.")}</p> : <><p className="num mt-1 text-[26px] font-semibold">{pct(m.confidence)}</p><div className="mt-2"><ConfidenceBar value={m.confidence} /></div></>}
                <p className="mt-4 text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">{tr("Who decides")}</p>
                <p className="mt-1 text-[13.5px]">{tr(m.who_decides)}</p>
              </Card>
            </aside>
          </div>
          <div className="mt-5 space-y-5">
            <Found m={m} />
            <Card><CardHead title={tr("What was done on your home")} />
              <ul className="space-y-2 p-5 text-[13.5px]">{m.person_did.map((c, i) => <li key={"p" + i} className="flex items-center gap-2"><Chip tone="brand">{tr("approved by STEG")}</Chip>{cap(c)}</li>)}{m.ai_did.length ? Object.entries(m.ai_did.reduce<Record<string, number>>((a, c) => ({ ...a, [c]: (a[c] ?? 0) + 1 }), {})).map(([c, n]) => <li key={c} className="flex items-center gap-2"><Chip tone="ok">{tr("by the AI alone")}</Chip>{cap(c)}{n > 1 ? <span className="num text-muted">× {n}</span> : null}<span className="text-muted">{tr("· can be undone")}</span></li>) : !m.person_did.length && <li className="text-muted">{tr("Nothing was changed on your installation.")}</li>}</ul></Card>
            <Card><CardHead title={tr("Your readings, last 24 hours")} note={tr("Your own meter")} />
              <div className="p-4"><Async q={ser} what={tr("your readings")}>{(d) => d.main_kw ? <TimeChart t={d.t} lines={lines} unit="kW" height={200} /> : <Unavailable what={tr("your readings")} reason={d.missing.main ?? tr("the meter sent no power reading")} />}</Async></div></Card>
            <Agree m={m} id={id} />
          </div>
        </>
      );
    }}</Async>
  );
}

function Page() {
  const id = useSearchParams().get("id");
  if (!id) return <Unavailable reason={tr("No message was chosen.")} />;
  return <View id={id} />;
}
export default function MessagePage() { return <Suspense fallback={<Loading />}><Page /></Suspense>; }
