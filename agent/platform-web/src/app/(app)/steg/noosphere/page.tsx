"use client";
import { useQueryClient } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Async, Btn, Card, CardHead, Chip, PageTitle, Unavailable, cx } from "@/components/ui";
import { post, why } from "@/lib/api";
import { useGet, useReducedMotion } from "@/lib/hooks";
import { useMe } from "@/lib/session";
import { cap, causeName, houseName } from "@/lib/words";
import { headline } from "@/lib/domain";
import Link from "next/link";
import type { Incident } from "@/lib/types";

type LifeCard = { candidate_id: string; card_id: string | null; stage: string; candidate_status: string; refusal: string; approved_by_role: string | null;
  equipment_class: string | null; verified_cause: string | null; supported_checks: string[]; content_hash: string | null;
  recipients: string[]; fingerprint: string | null; k: number | null; valid_until: string | null;
  retrieved_count: number; denied_count: number; tamper_count: number; revoked: boolean; revoked_reason: string | null };
type Peer = { site: string; this_site: boolean; fingerprint: string | null };
type Summary = { site: string; k: number; counts: Record<string, number>; cards: LifeCard[]; peers: Peer[];
  alerts_open: number; ledger_entries: number; recent_reads: { event: string; card_id: string; site?: string; ts?: string }[] };
type Design = { shared: { kind: string; what: string; example: string }[]; local: { what: string; why: string }[] };

const KIND_TITLE: Record<string, string> = { case_card: "Case cards", calibration: "Calibration insights", detector_bundle: "Detector updates" };
const SITE_NAME: Record<string, string> = { "tunis-feeder": "Tunis FDR-1", "tunis-2": "Tunis district 2", "sfax-factory": "Sfax factory", "djerba-microgrid": "Djerba microgrid" };
const siteName = (s: string) => SITE_NAME[s] ?? cap(s.replaceAll("-", " "));
const day = (d: string | null) => (d ? new Date(d).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }) : "no expiry");
const shortHash = (h: string | null) => (h ? `${h.replace("sha256:", "").slice(0, 10)}…` : "not sealed yet");
const checkName = (c: string) => c.replaceAll("_", " ");
const live = (c: LifeCard) => !!c.card_id && !c.revoked && c.stage !== "quarantined";

// ---------------------------------------------------------------- the network: sites around the idea, cards in flight
const W = 1200, H = 560, CX = W / 2, CY = H / 2;

function layout(peers: Peer[]) {
  const n = Math.max(peers.length, 1);
  const order = [...peers].sort((a, b) => Number(b.this_site) - Number(a.this_site));       // this site on the left
  return order.map((p, i) => {
    const a = Math.PI + (i * 2 * Math.PI) / n + (i % 2 ? 0.32 : -0.18);
    const x = CX + 470 * Math.cos(a), y = CY + 205 * Math.sin(a);
    const port = { x: CX + 300 * Math.cos(a), y: CY + 150 * Math.sin(a) };            // where the link's dot sits
    return { ...p, x, y, port };
  });
}

function Network({ s, focus, reduced }: { s: Summary; focus: string | null; reduced: boolean }) {
  const nodes = layout(s.peers);
  const at = Object.fromEntries(nodes.map((n) => [n.site, n]));
  const origin = at[s.site];
  const flying = s.cards.filter(live);
  const recent = new Set(s.recent_reads.slice(0, 6).map((r) => r.site).filter(Boolean));
  const received = (site: string) => flying.filter((c) => c.recipients.includes(site) && site !== s.site).length;
  // a card's route: this site -> the recipient, arcing around the headline (never through it, never a straight wire)
  const route = (to: (typeof nodes)[number]) => {
    const mx = (origin.port.x + to.port.x) / 2 - CX, my = (origin.port.y + to.port.y) / 2 - CY;
    const len = Math.hypot(mx, my);
    // sites facing each other across the headline: pass under it, between the link and the lower sites
    const dir = len < 60 ? { x: 0, y: 1 } : { x: mx / len, y: my / len }, out = len < 60 ? 240 : 320;
    const c = { x: CX + mx + dir.x * out, y: CY + my + dir.y * out };
    return `M${origin.port.x} ${origin.port.y} Q ${c.x} ${c.y} ${to.port.x} ${to.port.y}`;
  };
  const flights = flying.flatMap((c, ci) => c.recipients.filter((r) => r !== s.site && at[r]).map((r, ri) => ({ c, to: at[r], delay: (ci * 1.7 + ri * 0.9) % 6 })));
  return (
    <div className="relative" style={{ aspectRatio: `${W} / ${H}` }}>
      <svg viewBox={`0 0 ${W} ${H}`} className="absolute inset-0 h-full w-full" aria-hidden>
        <defs>
          <radialGradient id="nx-core" cx="50%" cy="50%" r="50%"><stop offset="0%" stopColor="#6fd6e6" stopOpacity="0.12" /><stop offset="100%" stopColor="#6fd6e6" stopOpacity="0" /></radialGradient>
          <linearGradient id="nx-fade" x1="0" x2="1"><stop offset="0%" stopColor="#6fd6e6" stopOpacity="0.55" /><stop offset="100%" stopColor="#6fd6e6" stopOpacity="0.05" /></linearGradient>
        </defs>
        <ellipse cx={CX} cy={CY} rx="330" ry="170" fill="url(#nx-core)" />
        {nodes.map((n) => {
          const bend = { x: (n.x + n.port.x) / 2 + (n.y < CY ? 30 : -30), y: (n.y + n.port.y) / 2 };
          const toward = { x: n.port.x + (CX - n.port.x) * 0.35, y: n.port.y + (CY - n.port.y) * 0.35 };
          return (
            <g key={n.site}>
              <path d={`M${n.x} ${n.y} Q ${bend.x} ${bend.y} ${n.port.x} ${n.port.y}`} fill="none" stroke="#6fd6e6" strokeOpacity={n.this_site || received(n.site) ? 0.7 : 0.3} strokeWidth="1.3" />
              <path d={`M${n.port.x} ${n.port.y} L ${toward.x} ${toward.y}`} fill="none" stroke="url(#nx-fade)" strokeWidth="1" />
              <circle cx={n.port.x} cy={n.port.y} r="4.5" fill="#6fd6e6" />
              {!reduced && recent.has(n.site) && <circle cx={n.port.x} cy={n.port.y} r="4.5" fill="none" stroke="#6fd6e6"><animate attributeName="r" values="4.5;16" dur="2.4s" repeatCount="indefinite" /><animate attributeName="opacity" values="0.8;0" dur="2.4s" repeatCount="indefinite" /></circle>}
            </g>
          );
        })}
        {origin && flights.map(({ c, to, delay }, i) => {
          const d = route(to);
          const lit = !focus || focus === c.card_id;
          return (
            <g key={`${c.card_id}-${to.site}-${i}`} opacity={lit ? 1 : 0.15}>
              <path d={d} fill="none" stroke="#6fd6e6" strokeOpacity={focus === c.card_id ? 0.8 : 0.16} strokeWidth={focus === c.card_id ? 1.6 : 1} strokeDasharray="3 6" />
              {reduced
                ? <rect x={to.port.x - 9} y={to.port.y - 26} width="18" height="12" rx="3" fill="#0b2547" stroke="#6fd6e6" />
                : <g><rect x="-9" y="-6" width="18" height="12" rx="3" fill="#0b2547" stroke="#6fd6e6" strokeWidth="1.3" /><rect x="-5" y="-2" width="10" height="1.6" rx="0.8" fill="#6fd6e6" /><rect x="-5" y="1.4" width="6" height="1.6" rx="0.8" fill="#6fd6e6" opacity="0.6" />
                    <animateMotion dur="5.5s" begin={`${delay}s`} repeatCount="indefinite" path={d} keyPoints="0;1;1" keyTimes="0;0.7;1" calcMode="spline" keySplines="0.22 1 0.36 1;0 0 1 1" /></g>}
            </g>
          );
        })}
      </svg>

      {nodes.map((n) => (
        <div key={n.site} className="absolute -translate-x-1/2 -translate-y-1/2" style={{ left: `${(n.x / W) * 100}%`, top: `${(n.y / H) * 100}%` }}>
          <div className={cx("min-w-[168px] rounded-xl border px-4 py-3 text-center shadow-[0_10px_30px_-10px_rgb(0_0_0/0.7)]",
            n.this_site ? "border-[#6fd6e6]/70 bg-[#123560]" : "border-[#6fd6e6]/25 bg-[#0e2a4d]")}>
            <p className="text-[15px] font-semibold tracking-tight text-white">{siteName(n.site)}</p>
            <p className="mt-0.5 text-[12px] text-[#b9c8dc]">{n.this_site ? "this site · sends" : `${received(n.site)} card${received(n.site) === 1 ? "" : "s"} received`}</p>
            <p className="num mt-1 text-[11px] text-[#8fd9e6]">{n.fingerprint ? `key ${n.fingerprint.slice(0, 8)}` : "no key enrolled"}</p>
          </div>
        </div>
      ))}

      <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center px-[26%] text-center">
        <h2 className="text-balance text-[44px] font-semibold leading-[1.05] tracking-[-0.03em] text-white">One site learns.<br />Every site knows.</h2>
        <p className="mt-4 max-w-[46ch] text-pretty text-[15px] leading-relaxed text-[#c9d6e6]">A verified lesson travels sealed to the sites you choose. The readings it came from never leave home.</p>
        <p className="num mt-5 text-[13px] text-[#8fd9e6]">
          {flying.length} card{flying.length === 1 ? "" : "s"} in circulation · used {flying.reduce((t, c) => t + c.retrieved_count, 0)} times · each could fit at least {s.k} houses
        </p>
        <a href="#review" className="pointer-events-auto mt-5 text-[15px] font-semibold text-[#6fd6e6] underline-offset-4 hover:underline">Review and publish cards ›</a>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- a card's face: what it teaches, how it is protected
function Face({ c, site, dark, onFocus }: { c: LifeCard; site: string; dark?: boolean; onFocus?: (id: string | null) => void }) {
  const sub = dark ? "text-[#b9c8dc]" : "text-muted";
  return (
    <article tabIndex={onFocus ? 0 : undefined} onMouseEnter={() => onFocus?.(c.card_id)} onMouseLeave={() => onFocus?.(null)} onFocus={() => onFocus?.(c.card_id)} onBlur={() => onFocus?.(null)}
      className={cx("rounded-xl border p-4 transition-colors", dark ? "w-[290px] shrink-0 border-[#6fd6e6]/25 bg-[#0e2a4d] text-white hover:border-[#6fd6e6]/80 focus-visible:border-[#6fd6e6]" : "border-line bg-white")}>
      <p className="text-[15px] font-semibold leading-snug tracking-tight">{cap(causeName(c.verified_cause ?? "unknown cause"))}</p>
      <p className={cx("mt-0.5 text-[12.5px]", sub)}>on {c.equipment_class ?? "equipment"}</p>
      <p className={cx("mt-3 text-[12.5px] leading-relaxed", sub)}>
        {c.supported_checks.length ? <>Confirmed by {c.supported_checks.map(checkName).join(", ")}</> : "No check separated it from a rival"}
      </p>
      <dl className={cx("num mt-3 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[12px]", sub)}>
        {c.k != null && <><dt>Anonymity</dt><dd className={dark ? "text-white" : "text-ink"}>fits {c.k}+ houses</dd></>}
        <dt>Valid until</dt><dd className={dark ? "text-white" : "text-ink"}>{day(c.valid_until)}</dd>
        <dt>Content hash</dt><dd className={dark ? "text-[#8fd9e6]" : "text-brand"} title={c.content_hash ?? undefined}>{shortHash(c.content_hash)}</dd>
        {c.card_id && <><dt>Sent to</dt><dd className={dark ? "text-white" : "text-ink"}>{c.recipients.filter((r) => r !== site).map(siteName).join(", ") || "this site only"}</dd></>}
        {c.card_id && <><dt>Used</dt><dd className={dark ? "text-white" : "text-ink"}>{c.retrieved_count} time{c.retrieved_count === 1 ? "" : "s"} by an investigation</dd></>}
      </dl>
    </article>
  );
}

// ---------------------------------------------------------------- review, then publish: two decisions by a person
function Column({ title, note, count, children }: { title: string; note: string; count: number; children: React.ReactNode }) {
  return (
    <Card>
      <CardHead title={<>{title} <span className="num ml-1 text-muted">{count}</span></>} note={note} />
      <div className="space-y-3 p-4">{children}</div>
    </Card>
  );
}

/** Decided anomalies whose cause nobody recorded yet: approving one records its cause and approves its card at once. */
function ToApprove({ canDecide }: { canDecide: boolean }) {
  const qc = useQueryClient();
  const inc = useGet<Incident[]>("/v1/platform/incidents", { refetchMs: 10000 });
  const [cause, setCause] = useState<Record<string, string>>({});
  const [msg, setMsg] = useState<Record<string, { ok: boolean; t: string }>>({});
  const [busy, setBusy] = useState<string | null>(null);
  const rows = useMemo(() => (inc.data ?? []).filter((r) => ["closed", "awaiting_approval"].includes(r.state) && r.proposal_status
    && !r.cause_recorded && ((r.causes.supported?.length ?? 0) + (r.causes.open?.length ?? 0)) > 0), [inc.data]);
  const kinds = (r: Incident) => [...(r.causes.supported ?? []), ...(r.causes.open ?? [])];

  async function approve(r: Incident) {
    const id = r.investigation_id;
    setBusy(id);
    try {
      const out = await post<{ candidate: { candidate_id: string } }>(`/v1/platform/incidents/${encodeURIComponent(id)}/outcome`,
        { verified_cause: cause[id] ?? kinds(r)[0], source: "operator" });
      await post(`/v1/security/candidates/${encodeURIComponent(out.candidate.candidate_id)}/approve`, {});
      setMsg((m) => ({ ...m, [id]: { ok: true, t: "Approved. Its card waits under “Approved, not shared”: publish it when you choose." } }));
      await qc.invalidateQueries({ predicate: (x) => /^\/v1\/(security|platform\/incidents)/.test(String(x.queryKey[0])) });
    } catch (e) { setMsg((m) => ({ ...m, [id]: { ok: false, t: why(e) } })); }
    finally { setBusy(null); }
  }

  return (
    <Card className="mb-5">
      <CardHead title={<>Anomalies to approve <span className="num ml-1 text-muted">{rows.length}</span></>} note="the agent decided; is the cause right?" />
      <Async q={inc} what="the cases">{() => rows.length ? (
        <ul className="divide-y divide-line">
          {rows.slice(0, 12).map((r) => (
            <li key={r.investigation_id} className="flex flex-wrap items-center gap-x-5 gap-y-2 px-5 py-3.5 text-[13px]">
              <div className="min-w-[220px] flex-1">
                <p className="font-semibold">{houseName(r.node ?? "")} · {headline(r)}</p>
                <p className="text-[12px] text-muted">detector confidence <span className="num">{r.confidence == null ? "n/a" : `${Math.round(r.confidence * 100)} %`}</span>
                  {" · "}<Link className="text-brand hover:underline" href={`/steg/case/?id=${encodeURIComponent(r.investigation_id)}`}>open the case</Link></p>
              </div>
              <label className="text-[12px] font-semibold">The cause
                <select value={cause[r.investigation_id] ?? kinds(r)[0]} onChange={(e) => setCause((c) => ({ ...c, [r.investigation_id]: e.target.value }))}
                  className="ml-2 rounded-lg border border-line bg-white px-2.5 py-1.5 text-[13px] font-normal">
                  {kinds(r).map((k) => <option key={k} value={k}>{cap(causeName(k))}{r.causes.supported?.includes(k) ? " (supported)" : ""}</option>)}</select></label>
              {canDecide ? <Btn variant="primary" disabled={busy === r.investigation_id} onClick={() => approve(r)}>Approve</Btn>
                : <span className="text-[12.5px] text-muted">Only the STEG operator approves.</span>}
              {msg[r.investigation_id] && <p role="status" className={cx("w-full text-[12.5px]", msg[r.investigation_id].ok ? "text-ok" : "text-danger")}>{msg[r.investigation_id].t}</p>}
            </li>
          ))}
          {rows.length > 12 && <li className="px-5 py-2.5 text-[12.5px] text-muted">{rows.length - 12} more: the newest are first.</li>}
        </ul>
      ) : <p className="p-5 text-[13px] text-muted">No decided anomaly waits. A case appears here once the agent has decided it.</p>}</Async>
    </Card>
  );
}

function Workbench({ s, canDecide }: { s: Summary; canDecide: boolean }) {
  const qc = useQueryClient();
  const peers = s.peers.filter((p) => !p.this_site).map((p) => p.site);
  const [to, setTo] = useState<Record<string, string[]>>({});
  const [reason, setReason] = useState<Record<string, string>>({});
  const [msg, setMsg] = useState<Record<string, { ok: boolean; t: string }>>({});
  const [busy, setBusy] = useState<string | null>(null);
  const waiting = s.cards.filter((c) => c.candidate_status === "pending");
  const approved = s.cards.filter((c) => c.candidate_status === "approved" && !c.card_id);
  const published = s.cards.filter((c) => c.card_id);
  const closed = s.cards.filter((c) => c.candidate_status === "refused" || c.candidate_status === "declined");

  async function act(c: LifeCard, path: string, body: object, done: string) {
    setBusy(c.candidate_id);
    try {
      await post(path, body);
      setMsg((m) => ({ ...m, [c.candidate_id]: { ok: true, t: done } }));
      await qc.invalidateQueries({ predicate: (x) => String(x.queryKey[0]).startsWith("/v1/security") });
    } catch (e) { setMsg((m) => ({ ...m, [c.candidate_id]: { ok: false, t: why(e) } })); }
    finally { setBusy(null); }
  }
  const note = (c: LifeCard) => msg[c.candidate_id] && <p role="status" className={cx("text-[12.5px]", msg[c.candidate_id].ok ? "text-ok" : "text-danger")}>{msg[c.candidate_id].t}</p>;
  const id = (c: LifeCard) => encodeURIComponent(c.candidate_id);
  const nobody = <p className="text-[12.5px] text-muted">Only the STEG operator or the customer decides.</p>;

  return (
    <section id="review" className="scroll-mt-6">
      <div className="mb-3 flex items-baseline justify-between">
        <h2 className="text-[18px] font-semibold tracking-tight">Review, then publish</h2>
        <p className="text-[13px] text-muted">Approving shares nothing. A card leaves this site only when you publish it.</p>
      </div>
      <ToApprove canDecide={canDecide} />
      <div className="grid grid-cols-3 items-start gap-5">
        <Column title="Waiting for review" note="is the lesson right?" count={waiting.length}>
          {waiting.map((c) => (
            <div key={c.candidate_id} className="space-y-3">
              <Face c={c} site={s.site} />
              {canDecide ? <div className="flex gap-2">
                <Btn variant="primary" disabled={busy === c.candidate_id} onClick={() => act(c, `/v1/security/candidates/${id(c)}/approve`, {}, "Approved. It waits for you to publish it.")}>Approve</Btn>
                <Btn disabled={busy === c.candidate_id} onClick={() => act(c, `/v1/security/candidates/${id(c)}/decline`, { reason: "declined by the operator" }, "Declined.")}>Decline</Btn>
              </div> : nobody}
              {note(c)}
            </div>
          ))}
          {!waiting.length && <p className="text-[13px] text-muted">Nothing here. Cards recorded from a case page wait here; the anomalies above go straight to approved.</p>}
        </Column>

        <Column title="Approved, not shared" note="choose who receives it" count={approved.length}>
          {approved.map((c) => {
            const chosen = to[c.candidate_id] ?? peers;
            return (
              <div key={c.candidate_id} className="space-y-3">
                <Face c={c} site={s.site} />
                <fieldset className="rounded-lg border border-line px-3 py-2">
                  <legend className="px-1 text-[12px] font-medium text-muted">Send to</legend>
                  {peers.map((p) => (
                    <label key={p} className="flex items-center gap-2 py-0.5 text-[13px]">
                      <input type="checkbox" className="h-4 w-4 accent-brand" checked={chosen.includes(p)} disabled={!canDecide}
                        onChange={(e) => setTo({ ...to, [c.candidate_id]: e.target.checked ? [...chosen, p] : chosen.filter((x) => x !== p) })} />{siteName(p)}
                    </label>
                  ))}
                </fieldset>
                {canDecide ? <Btn variant="primary" disabled={busy === c.candidate_id || !chosen.length}
                  onClick={() => act(c, `/v1/security/candidates/${id(c)}/publish`, { recipients: chosen }, "Published: checked for anonymity, signed, sealed and recorded on the ledger.")}>
                  {busy === c.candidate_id ? "Sealing…" : `Publish to ${chosen.length} site${chosen.length === 1 ? "" : "s"}`}</Btn> : nobody}
                {note(c)}
              </div>
            );
          })}
          {!approved.length && <p className="text-[13px] text-muted">No approved card waits. Approve a lesson on the left first.</p>}
        </Column>

        <Column title="Published" note="sealed and in circulation" count={published.length}>
          {published.map((c) => (
            <div key={c.candidate_id} className="space-y-2">
              <Face c={c} site={s.site} />
              <p className="flex flex-wrap gap-1.5">
                {c.revoked ? <Chip tone="danger">withdrawn</Chip> : c.stage === "quarantined" ? <Chip tone="danger">quarantined: changed after sealing</Chip> : <Chip tone="ok">signed and sealed</Chip>}
                {c.denied_count > 0 && <Chip tone="warn">{c.denied_count} read refused</Chip>}
                {c.tamper_count > 0 && <Chip tone="danger">{c.tamper_count} tamper alert{c.tamper_count === 1 ? "" : "s"}</Chip>}
              </p>
              {c.revoked && <p className="text-[12.5px] text-danger">Withdrawn{c.revoked_reason ? `: ${c.revoked_reason}` : ""}. No site can retrieve it any more.</p>}
              {canDecide && live(c) && (
                <div className="flex items-center gap-2">
                  <label className="sr-only" htmlFor={`rv-${c.card_id}`}>Why withdraw it</label>
                  <input id={`rv-${c.card_id}`} value={reason[c.candidate_id] ?? ""} onChange={(e) => setReason({ ...reason, [c.candidate_id]: e.target.value })} placeholder="Why withdraw it"
                    className="min-w-0 flex-1 rounded-lg border border-line px-3 py-1.5 text-[12.5px] outline-none placeholder:text-slate-500 focus:border-brand" />
                  <Btn variant="danger" className="py-1.5" disabled={busy === c.candidate_id || !(reason[c.candidate_id] ?? "").trim()}
                    onClick={() => act(c, `/v1/security/cards/${encodeURIComponent(c.card_id!)}/revoke`, { reason: reason[c.candidate_id] }, "Withdrawn. Retrieval stopped at once.")}>Withdraw</Btn>
                </div>
              )}
              {note(c)}
            </div>
          ))}
          {!published.length && <p className="text-[13px] text-muted">Nothing published yet.</p>}
        </Column>
      </div>
      {closed.length > 0 && (
        <details className="mt-4 text-[13px]">
          <summary className="cursor-pointer text-muted">{closed.length} candidate{closed.length === 1 ? "" : "s"} not shared</summary>
          <ul className="mt-2 space-y-1">{closed.map((c) => <li key={c.candidate_id}><b>{cap(causeName(c.verified_cause ?? "unknown cause"))}</b> <span className="text-muted">{c.candidate_status}: {c.refusal || "no reason given"}</span></li>)}</ul>
        </details>
      )}
    </section>
  );
}

export default function NoospherePage() {
  const me = useMe();
  const reduced = useReducedMotion();
  const sum = useGet<Summary>("/v1/security/noosphere/summary", { refetchMs: 8000 });
  const design = useGet<Design>("/v1/platform/noosphere", { refetchMs: 60000 });
  const [focus, setFocus] = useState<string | null>(null);
  const canDecide = ["operator", "client", "ops", "admin"].includes(me?.role ?? "");
  const circulating = useMemo(() => (sum.data?.cards ?? []).filter(live), [sum.data]);

  return (
    <>
      <PageTitle title="Noosphere" sub="Sites learn from each other without sharing anyone's readings." />
      <section aria-label="The network of sites" className="mb-6 overflow-hidden rounded-2xl bg-[radial-gradient(120%_90%_at_50%_45%,#0f2d55_0%,#081a33_60%,#06142a_100%)] shadow-pop">
        {sum.isError ? <div className="p-6"><Unavailable what="the vault" reason={why(sum.error)} /></div>
          : sum.data ? <Network s={sum.data} focus={focus} reduced={reduced} /> : <div style={{ aspectRatio: `${W} / ${H}` }} />}
        {circulating.length > 0 && (
          <div className="border-t border-white/10 px-6 pb-6 pt-5">
            <div className="mb-3 flex items-baseline justify-between">
              <h2 className="text-[15px] font-semibold text-white">Cards in circulation</h2>
              <p className="text-[12.5px] text-[#b9c8dc]">Point at a card to see where it travels</p>
            </div>
            <div className="flex gap-4 overflow-x-auto pb-1">{circulating.map((c) => <Face key={c.candidate_id} c={c} site={sum.data!.site} dark onFocus={setFocus} />)}</div>
          </div>
        )}
      </section>

      <Async q={sum} what="the cards">{(s) => <Workbench s={s} canDecide={canDecide} />}</Async>

      <div className="mt-6 grid grid-cols-2 gap-5">
        <Card>
          <CardHead title="What travels between sites" note="the lesson only" />
          <Async q={design} what="what is shared">{(d) => (
            <dl className="divide-y divide-line px-5">
              {d.shared.map((x) => <div key={x.kind} className="py-3"><dt className="text-[14px] font-semibold">{KIND_TITLE[x.kind] ?? x.kind}</dt><dd className="mt-1 text-[13px] text-muted">{x.what}<span className="mt-1 block">For example: {x.example}.</span></dd></div>)}
            </dl>
          )}</Async>
        </Card>
        <Card>
          <CardHead title="What never leaves a site, and why" note="household data stays home" />
          <Async q={design} what="what stays local">{(d) => (
            <dl className="divide-y divide-line px-5">
              {d.local.map((x) => <div key={x.what} className="py-3"><dt className="text-[14px] font-semibold">{x.what}</dt><dd className="mt-1 text-[13px] text-muted">{x.why}</dd></div>)}
            </dl>
          )}</Async>
        </Card>
      </div>
    </>
  );
}
