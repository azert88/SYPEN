"use client";
import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useState } from "react";
import { Async, Btn, Card, CardHead, Chip, Kpi, PageTitle, Unavailable, cx, type Tone } from "@/components/ui";
import { ApiError, post, streamUrl, why } from "@/lib/api";
import { useGet } from "@/lib/hooks";
import { isAdmin, useMe } from "@/lib/session";
import { ago, cap } from "@/lib/words";

type Alert = { id: number; kind: string; severity: string; card_id: string; reader_site: string; reason: string; outcome: string; count: number; created_at: string; acked_at: string | null; acked_by: string | null };
type Verify = { ok: boolean; first_broken: number | null; entries: number; head: string | null };
type LedgerEntry = { index: number; event: string; card_id: string; ts?: string; site?: string; actor_role?: string; outcome?: string; reason?: string; hash: string; prev_hash: string };
type Ledger = { entries: LedgerEntry[]; next: number; total: number };
type CardRow = { card_id: string; integrity: string; stored_status: string; origin: string; reason?: string; recipients: string[] };

const SEV: Record<string, Tone> = { critical: "danger", high: "danger", warning: "warn", medium: "warn", info: "info" };

/** Alerts live from the vault: the open ones first, then each new one as cardvault raises it (server-sent events). */
function useAlertStream(onNew: () => void) {
  const [live, setLive] = useState<"connecting" | "live" | "down">("connecting");
  useEffect(() => {
    const es = new EventSource(streamUrl("/v1/security/stream"));
    es.onopen = () => setLive("live");
    es.onerror = () => setLive(es.readyState === EventSource.CLOSED ? "down" : "connecting");
    es.addEventListener("alert", onNew);
    return () => es.close();
  }, [onNew]);
  return live;
}

function Alerts() {
  const qc = useQueryClient();
  const q = useGet<{ alerts: Alert[]; open: number }>("/v1/security/alerts", { refetchMs: 20000 });
  const refresh = useCallback(() => { qc.invalidateQueries({ queryKey: ["/v1/security/alerts"] }); }, [qc]);
  const link = useAlertStream(refresh);
  const [err, setErr] = useState("");
  async function ack(id: number) {
    try { await post(`/v1/security/alerts/${id}/ack`); qc.invalidateQueries({ queryKey: ["/v1/security/alerts"] }); } catch (e) { setErr(why(e)); }
  }
  return (
    <Card>
      <CardHead title="Security alerts" note={<span className="flex items-center gap-2"><span aria-hidden className={cx("h-2 w-2 rounded-full", link === "live" ? "bg-ok em-live" : link === "down" ? "bg-danger" : "bg-slate-400")} />{link === "live" ? "live" : link === "down" ? "stream down" : "connecting"}</span>} />
      <Async q={q} what="the alerts">{(d) => (
        <ul>
          {d.alerts.map((a) => (
            <li key={a.id} className={cx("grid grid-cols-[auto_1fr_auto] items-start gap-4 border-b border-l-[3px] border-b-line px-5 py-4 last:border-b-0", a.acked_at ? "border-l-slate-200 opacity-70" : SEV[a.severity] === "danger" ? "border-l-danger" : "border-l-warn-bar")}>
              <Chip tone={SEV[a.severity] ?? "warn"}>{a.severity}</Chip>
              <div className="min-w-0">
                <p className="text-[14px] font-semibold">{cap(a.kind.replaceAll("_", " "))}: {a.outcome.replaceAll("_", " ")}{a.count > 1 ? <span className="num ml-2 text-[12px] font-normal text-muted">seen {a.count}×</span> : null}</p>
                <p className="mt-0.5 text-[13px] text-muted">{a.reason}</p>
                <p className="mt-1 text-[12px] text-muted">card <span className="num">{a.card_id}</span> · read as <b className="text-ink">{a.reader_site || "n/a"}</b> · {ago(a.created_at)}</p>
              </div>
              {a.acked_at ? <span className="text-[12px] text-muted">acknowledged by {a.acked_by}</span> : <Btn onClick={() => ack(a.id)}>Acknowledge</Btn>}
            </li>
          ))}
          {!d.alerts.length && <li className="p-6 text-[13.5px] text-muted">No alert. Every card opens as its origin and the ledger chain holds.</li>}
        </ul>
      )}</Async>
      {err && <p role="alert" className="border-t border-line px-5 py-3 text-[13px] text-danger">{err}</p>}
    </Card>
  );
}

function Integrity() {
  const qc = useQueryClient();
  const v = useGet<Verify>("/v1/security/ledger/verify", { refetchMs: 30000 });
  const c = useGet<{ cards: CardRow[] }>("/v1/security/cards", { refetchMs: 30000 });
  const [msg, setMsg] = useState("");
  async function scan() {
    try {
      const r = await post<{ cards: CardRow[]; ledger: Verify }>("/v1/security/scan");
      setMsg(`Scan done: ${r.cards.filter((x) => !["verified", "revoked"].includes(x.integrity)).length} card(s) failed, ledger ${r.ledger.ok ? "intact" : "broken"}.`);
      qc.invalidateQueries({ predicate: (x) => String(x.queryKey[0]).startsWith("/v1/security") });
    } catch (e) { setMsg(why(e)); }
  }
  return (
    <Card>
      <CardHead title="Ledger and cards" note="Re-walked from the stored records" right={<Btn onClick={scan}>Scan now</Btn>} />
      <div className="grid grid-cols-3 gap-3 p-5">
        <Async q={v} what="the ledger check">{(x) => <>
          <Kpi label="Ledger chain" value={x.ok ? "Verified" : "BROKEN"} tone={x.ok ? "ok" : "danger"} sub={x.ok ? `${x.entries} entries, head ${x.head?.slice(0, 10)}…` : `breaks at entry ${x.first_broken}`} />
          <Kpi label="Entries" value={x.entries} />
        </>}</Async>
        <Async q={c} what="the cards">{(x) => <Kpi label="Cards intact" value={`${x.cards.filter((k) => ["verified", "revoked"].includes(k.integrity)).length}/${x.cards.length}`} tone={x.cards.every((k) => ["verified", "revoked"].includes(k.integrity)) ? "ok" : "danger"} />}</Async>
      </div>
      <Async q={c} what="the cards">{(x) => (
        <ul className="border-t border-line">
          {x.cards.map((k) => (
            <li key={k.card_id} className="flex items-center justify-between gap-3 border-b border-line px-5 py-2.5 text-[13px] last:border-0">
              <span className="num">{k.card_id}</span>
              <span className="text-muted">for {k.recipients.join(", ") || "n/a"}</span>
              <Chip tone={k.integrity === "verified" ? "ok" : k.integrity === "revoked" ? "neutral" : "danger"}>{k.integrity.replaceAll("_", " ")}</Chip>
            </li>
          ))}
          {!x.cards.length && <li className="p-5 text-[13px] text-muted">No card stored yet.</li>}
        </ul>
      )}</Async>
      {msg && <p role="status" className="border-t border-line px-5 py-3 text-[13px] text-muted">{msg}</p>}
    </Card>
  );
}

function AccessLog() {
  const l = useGet<Ledger>("/v1/security/ledger?after=0&limit=500", { refetchMs: 15000 });
  const [open, setOpen] = useState<number | null>(null);
  return (
    <Card>
      <CardHead title="Access log" note="every publish, read, refusal and tamper, hash-chained" />
      <Async q={l} what="the ledger">{(d) => (
        <ol>
          {d.entries.slice().reverse().slice(0, 80).map((e) => (
            <li key={e.index} className="border-b border-line px-5 py-2.5 text-[13px] last:border-0">
              <button className="grid w-full grid-cols-[40px_110px_1fr_auto] items-baseline gap-3 text-left" onClick={() => setOpen(open === e.index ? null : e.index)} aria-expanded={open === e.index}>
                <span className="num text-[11.5px] text-slate-400">#{e.index}</span>
                <Chip tone={/tamper|denied|broken/.test(e.event) ? "danger" : e.event === "read" ? "info" : "neutral"}>{e.event.replaceAll("_", " ")}</Chip>
                <span className="truncate">{e.card_id}{e.site ? ` · ${e.site}` : ""}{e.reason ? ` · ${e.reason}` : ""}</span>
                <span className="num text-[12px] text-muted">{String(e.ts ?? "").slice(0, 19).replace("T", " ")}</span>
              </button>
              {open === e.index && <p className="mt-2 break-all rounded bg-slate-50 px-3 py-2 font-mono text-[11px] text-muted">hash {e.hash}<br />prev {e.prev_hash}</p>}
            </li>
          ))}
          {!d.entries.length && <li className="p-5 text-[13px] text-muted">The ledger is empty.</li>}
        </ol>
      )}</Async>
    </Card>
  );
}

function Demo() {
  const qc = useQueryClient();
  const cards = useGet<{ cards: CardRow[] }>("/v1/security/cards");
  const [card, setCard] = useState(""), [site, setSite] = useState("rogue-site"), [idx, setIdx] = useState("0");
  const [out, setOut] = useState<{ ok: boolean; t: string } | null>(null);
  async function run(path: string, body: object, label: string) {
    try { const r = await post<Record<string, unknown>>(`/v1/security/demo/${path}`, body); setOut({ ok: true, t: `${label}: ${JSON.stringify(r).slice(0, 220)}` }); qc.invalidateQueries({ predicate: (x) => String(x.queryKey[0]).startsWith("/v1/security") }); }
    catch (e) { setOut({ ok: false, t: e instanceof ApiError && e.status === 403 ? "Demo controls need the admin key." : why(e) }); }
  }
  const sel = card || cards.data?.cards[0]?.card_id || "";
  return (
    <Card>
      <CardHead title="Demo controls" note="admin only, audited; they tamper for real and cardvault detects for real" />
      <div className="space-y-4 p-5 text-[13px]">
        {cards.isError && <Unavailable what="the cards" reason={why(cards.error)} />}
        <div className="flex flex-wrap items-end gap-3">
          <label className="font-semibold">Card
            <select value={sel} onChange={(e) => setCard(e.target.value)} className="mt-1 block w-56 rounded-lg border border-line bg-white px-2.5 py-2 font-normal">{cards.data?.cards.map((k) => <option key={k.card_id}>{k.card_id}</option>)}</select></label>
          <Btn variant="danger" disabled={!sel} onClick={() => run("tamper-card", { card_id: sel }, "Card tampered")}>Tamper with this card</Btn>
          <label className="font-semibold">Read as site
            <input value={site} onChange={(e) => setSite(e.target.value)} className="mt-1 block w-40 rounded-lg border border-line px-2.5 py-2 font-normal" /></label>
          <Btn variant="danger" disabled={!sel || !site} onClick={() => run("unauthorized-read", { card_id: sel, as_site: site }, "Unauthorized read")}>Read as a stranger</Btn>
        </div>
        <div className="flex items-end gap-3">
          <label className="font-semibold">Ledger entry #
            <input value={idx} onChange={(e) => setIdx(e.target.value)} inputMode="numeric" className="num mt-1 block w-24 rounded-lg border border-line px-2.5 py-2 font-normal" /></label>
          <Btn variant="danger" onClick={() => run("tamper-ledger", { index: Number(idx) || 0 }, "Ledger tampered")}>Tamper with the ledger</Btn>
        </div>
        {out && <p role="status" className={cx("rounded-lg px-3 py-2 break-words", out.ok ? "bg-ok-soft/60 text-ok" : "bg-danger-soft text-danger")}>{out.t}</p>}
      </div>
    </Card>
  );
}

export default function ManagerPage() {
  const me = useMe();
  const a = useGet<{ alerts: Alert[]; open: number }>("/v1/security/alerts");
  return (
    <>
      <PageTitle title="Security" sub="Shared knowledge is approval-gated, signed and sealed. Any tamper, unauthorized read or broken ledger raises an alert here, produced by the vault itself."
        right={<div className="w-56"><Kpi label="Open alerts" value={a.data ? a.data.open : "n/a"} tone={a.data?.open ? "danger" : "ok"} /></div>} />
      <div className="grid grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)] items-start gap-5">
        <div className="space-y-5"><Alerts /><AccessLog /></div>
        <div className="space-y-5"><Integrity />{isAdmin(me) ? <Demo /> : <Card className="p-5 text-[13px] text-muted">Demo controls are for the admin key only.</Card>}</div>
      </div>
    </>
  );
}
