"use client";
import { useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";
import { KindChip } from "@/components/Alerts";
import { ActionCard, Checked, KindCards, TONE, UNIT, Who } from "@/components/CaseParts";
import DecisionPanel from "@/components/DecisionPanel";
import { Async, Btn, Card, CardHead, Chip, ConfidenceBar, Crumbs, cx } from "@/components/ui";
import { ApiError, post, why } from "@/lib/api";
import { familyOf, headline, kindOf, phaseOf, type Kind } from "@/lib/domain";
import { useGet } from "@/lib/hooks";
import { useMe } from "@/lib/session";
import type { Actions, Detail, Incident, Trace } from "@/lib/types";
import { ago, cap, causeName, houseName, LABELS, modelCheckText, pct, sentence, toolSentence } from "@/lib/words";
import { plainCase } from "@/lib/plain";

const SENTENCE_FOR: Record<Kind, string> = {
  unknown: "The detector alone was unsure; the investigation below gives the result.",
  real: "The evidence says the network really changed. Grid action may be needed, and a person decides it.",
  data: "The evidence says the grid is fine and a measurement is wrong. Only reversible data actions run alone.",
};
type Note = { ok: boolean; text: string } | null;
const refresh = (qc: ReturnType<typeof useQueryClient>) => qc.invalidateQueries({ predicate: (q) => /platform\/(incidents|actions)|investigations/.test(String(q.queryKey[0])) });

function RecordCause({ d, id }: { d: Detail; id: string }) {
  const qc = useQueryClient();
  const p = d.resource.proposal;
  const done = d.trace.find((e) => e.type === "outcome_reviewed");
  const rank = (s: string) => (s === "supported" ? 0 : s === "open" ? 1 : 2);
  const kinds = [...new Set((p?.hypotheses ?? []).slice().sort((x, y) => rank(x.status) - rank(y.status)).map((h) => h.kind))];
  const [cause, setCause] = useState(""), [source, setSource] = useState("inspection");
  const [note, setNote] = useState<Note>(null);
  const pending = d.resource.pending_approval_action_hashes.length > 0;

  async function save() {
    try {
      await post(`/v1/platform/incidents/${encodeURIComponent(id)}/outcome`, { verified_cause: cause || kinds[0], source });
      setNote({ ok: true, text: "Recorded. A candidate card waits for approval on the Noosphere page." });
      refresh(qc);
    } catch (e) { setNote({ ok: false, text: e instanceof ApiError && e.status === 403 ? "Recording needs the STEG operator key." : why(e) }); }
  }
  return (
    <Card>
      <CardHead title="The true cause" note="Closes the loop" />
      <div className="p-5 text-[13.5px]">
        {done ? (
          <>
            <p>Recorded by a person: <b>{causeName(String(done.verified_cause))}</b> ({String(done.source)}).</p>
            <p className="mt-2 text-muted">It became a candidate card. It is shared only once approved, as a pattern with no house in it.</p>
            <Link href="/steg/noosphere/" className="mt-3 inline-block rounded-lg bg-brand px-3.5 py-2 text-[13px] font-semibold text-white hover:bg-[#174fb0]">Share to the Noosphere</Link>
          </>
        ) : !p ? <p className="text-muted">The agent has not proposed yet. A cause is recorded once the case is decided.</p>
        : pending ? <p className="text-muted">Decide the actions above first. Then record what the inspection or your own judgement found.</p>
        : (
          <>
            <p className="text-muted">What did the inspection or your own judgement find? It becomes a card other sites can retrieve as a hint, once approved. No house and no time leave this site.</p>
            <div className="mt-3 flex flex-wrap items-end gap-3">
              <label className="text-[12px] font-semibold">The cause
                <select value={cause || kinds[0]} onChange={(e) => setCause(e.target.value)} className="mt-1 block rounded-lg border border-line bg-white px-2.5 py-2 text-[13px] font-normal">{kinds.map((k) => <option key={k} value={k}>{cap(causeName(k))}</option>)}</select></label>
              <label className="text-[12px] font-semibold">Found by
                <select value={source} onChange={(e) => setSource(e.target.value)} className="mt-1 block rounded-lg border border-line bg-white px-2.5 py-2 text-[13px] font-normal"><option value="inspection">an inspection</option><option value="operator">operator judgement</option></select></label>
              <Btn variant="primary" onClick={save}>Record</Btn>
            </div>
          </>
        )}
        {note && <p role="status" className={cx("mt-3 text-[13px]", note.ok ? "text-ok" : "text-danger")}>{note.text}</p>}
      </div>
    </Card>
  );
}

function CustomerAnswer({ d }: { d: Detail }) {
  const replies = d.trace.filter((e) => e.type === "customer_reply");
  return (
    <Card>
      <CardHead title="The customer's answer" note="From the customer space" />
      <div className="space-y-3 p-5 text-[13.5px]">
        {replies.length ? replies.map((e, i) => (
          <div key={i} className="rounded-lg bg-slate-50 px-4 py-3">
            <p className="flex items-center gap-2 font-semibold"><Chip tone={e.agree ? "ok" : "warn"}>{e.agree ? "Agrees" : "Does not agree"}</Chip><span className="text-[12px] font-normal text-muted">{ago(String(e.ts))}</span></p>
            {e.comment ? <p className="mt-1.5 text-ink/85">&ldquo;{String(e.comment)}&rdquo;</p> : null}
          </div>
        )) : <p className="text-muted">The customer has not answered yet. They see this case in plain words and can say yes or no, with a comment.</p>}
      </div>
    </Card>
  );
}

const TL_TONE: Record<string, string> = { agent_turn: "bg-brand", proposal: "bg-brand", action_approved: "bg-ok", action_rejected: "bg-danger", customer_reply: "bg-info", outcome_reviewed: "bg-ok", policy_decision: "bg-warn-bar", execution_result: "bg-ok" };

function Timeline({ d, t }: { d: Detail; t: Trace | undefined }) {
  const rows = d.trace.map((e) => ({ e, s: sentence(e) })).filter((x): x is { e: Detail["trace"][number]; s: string } => !!x.s);
  const [all, setAll] = useState(false);
  const shown = all ? rows : rows.slice(-14);
  return (
    <Card>
      <CardHead title="The agent's timeline" note={`${rows.length} recorded steps, hash-chained on the server`} />
      <div className="px-5 py-4">
        {t?.draft?.summary && <p className="mb-4 rounded-lg bg-brand-soft/60 px-4 py-3 text-[13.5px] leading-relaxed"><b>What the agent concluded.</b> {t.draft.summary}</p>}
        {t?.turns?.length ? (
          <ol className="mb-4 space-y-1.5 text-[13px]">
            {t.turns.map((x) => <li key={`${x.n}${x.tool}`} className="flex gap-3"><span className="num w-5 shrink-0 text-right text-muted">{x.n}</span><span>{x.tool ? toolSentence(x.tool, x.args ?? {}) : "Thought it over"}{x.ok === false ? <span className="text-danger"> · refused: {x.error}</span> : null}</span></li>)}
          </ol>
        ) : null}
        <ol className="relative space-y-2.5 border-l border-line pl-5">
          {shown.map(({ e, s }, i) => (
            <li key={i} className="relative text-[13px] leading-snug">
              <span aria-hidden className={cx("absolute -left-[25px] top-1.5 h-2 w-2 rounded-full", TL_TONE[e.type] ?? "bg-slate-300")} />
              <span className="num mr-2 text-[11.5px] text-muted">{String(e.ts ?? "").slice(11, 19)}</span>{s}
            </li>
          ))}
        </ol>
        {rows.length > 14 && <button className="mt-3 text-[12.5px] font-medium text-brand hover:underline" onClick={() => setAll(!all)}>{all ? "Show the latest only" : `Show all ${rows.length} steps`}</button>}
      </div>
    </Card>
  );
}

function Shap({ d }: { d: Detail }) {
  const at = d.attribution;
  if (!at?.items?.length) return null;
  const items = at.items.map((x) => (Array.isArray(x) ? { f: x[0], v: x[1] } : { f: x.feature, v: x.contribution }));
  const max = Math.max(...items.map((x) => Math.abs(x.v)), 1e-9);
  return (
    <details className="rounded-xl border border-line bg-white shadow-card">
      <summary className="cursor-pointer px-5 py-3.5 text-[14px] font-semibold">The model&rsquo;s own reasons ({(at.method ?? "attribution").toUpperCase()}) <span className="font-normal text-muted">· for engineers; model behaviour, never a physical cause</span></summary>
      <ul className="space-y-1.5 border-t border-line px-5 py-4">
        {items.map((x) => (
          <li key={x.f} className="grid grid-cols-[260px_1fr_70px] items-center gap-3 text-[12.5px]">
            <span className="truncate font-mono text-[12px]" title={x.f}>{x.f}</span>
            <span className="h-2 rounded bg-slate-100"><span className={cx("block h-2 rounded", x.v >= 0 ? "bg-brand" : "bg-warn-bar")} style={{ width: `${(Math.abs(x.v) / max) * 100}%` }} /></span>
            <span className="num text-right text-muted">{x.v >= 0 ? "+" : ""}{x.v.toFixed(3)}</span>
          </li>
        ))}
      </ul>
      {at.limits?.length ? <p className="border-t border-line px-5 py-3 text-[12px] text-muted">Limits: {at.limits.join("; ")}</p> : null}
    </details>
  );
}

// cases written before 2026-12-10 carry this note after the detector's verdict; it is no longer said
const OLD_VERDICT_NOTE = / \((copied, never recomputed|copiée, jamais recalculée|منسوخة، ولا يُعاد حسابها أبدًا)\)/g;

export default function CaseView({ id }: { id: string }) {
  const me = useMe();
  const enc = encodeURIComponent(id);
  const d = useGet<Detail>(`/v1/platform/incidents/${enc}`, { refetchMs: 10000 });
  const list = useGet<Incident[]>("/v1/platform/incidents", { refetchMs: 10000 });
  const proposed = !!d.data?.resource.proposal;
  const a = useGet<Actions>(proposed ? `/v1/platform/actions/${enc}` : null, { refetchMs: 10000 });
  const t = useGet<Trace>(`/v1/investigations/${enc}/trace`, { refetchMs: 10000 });
  const row = list.data?.find((r) => r.investigation_id === id);
  const canDecide = me?.role === "operator" || me?.role === "ops" || me?.role === "admin";

  return (
    <Async q={d} what="this case">{(det) => {
      const v = det.verdict ?? {}, node = v.node_id ?? row?.node ?? "";
      const conf = v.confidence ?? row?.confidence ?? null;
      const kind = kindOf(v.label ?? row?.label, conf);
      const p = det.resource.proposal;
      const phase = row ? phaseOf(row) : det.resource.state === "awaiting_approval" ? "person" : "investigating";
      const lastCheck = t.data?.claim_checks?.at(-1);
      const title = row ? headline(row) : cap(causeName(p?.hypotheses.find((h) => h.status === "supported")?.kind ?? "an unusual reading"));
      return (
        <>
          <Crumbs items={[{ href: "/steg/", label: "Live neighbourhood" }, ...(node ? [{ href: `/steg/house/?h=${node}`, label: houseName(node) }] : []), { label: "Case" }]} />
          <div className="grid grid-cols-[minmax(0,1fr)_340px] items-start gap-5">
            <Card className="p-7">
              <p className="num text-[12px] text-muted">{det.resource.incident_id}{row ? ` · version ${row.version}` : ""} · opened by {det.origin === "physics" ? "a broken physical law" : det.origin === "both" ? "the detector and a physical law" : "the detector"}</p>
              <h1 className="mt-2 text-[28px] font-semibold leading-tight tracking-tight">{node ? `${houseName(node)} · ` : ""}{title}</h1>
              <div className="mt-5"><KindCards kind={row ? familyOf(row) : kind === "unknown" ? "check" : kind} /></div>
              <div className="mt-6 space-y-4">
                {p && p.explanation.generator !== "llm" ? <>
                  <dl className="space-y-3">{plainCase(det).map((x) => <div key={x.title}><dt className="text-[12px] font-semibold uppercase tracking-[0.06em] text-muted">{x.title}</dt><dd className="mt-0.5 text-[16px] leading-[1.6] text-ink">{x.text}</dd></div>)}</dl>
                  <details className="text-[13px] text-muted"><summary className="cursor-pointer font-medium text-brand">Technical details</summary><p className="mt-2 leading-[1.7]">{p.explanation.text.replace(OLD_VERDICT_NOTE, "")}</p></details>
                </> : <p className="text-[14.5px] leading-[1.7] text-ink/90">
                  {p?.explanation?.text?.replace(OLD_VERDICT_NOTE, "") ?? (t.data?.agent_unavailable ? `The AI model was not available for this case (${t.data.agent_unavailable}), so no written reasoning. The detector's verdict and every check already run are kept below; the readings are flagged and an inspection is requested, the safe minimum, and a person decides.` : "The agent is investigating this case. Its explanation appears here once it has checked the grid.")}
                </p>}
                {v.window?.detector?.types?.length ? <p className="text-[13px] text-muted">The detector flagged <b className="text-ink">{v.window.detector.types.map((x) => x.replaceAll("_", " ")).join(" and ")}</b> ({LABELS[v.label ?? ""] ?? v.label}).</p> : null}
                {p?.weighed && <p className="rounded-lg bg-ok-soft/60 px-4 py-2.5 text-[13px]">Closed by the agent: {causeName(p.weighed.cause)} at {Math.round(p.weighed.p * 100)} % (threshold {Math.round(p.weighed.close_min * 100)} %, estimates from measured checks); only the reversible flag ran.</p>}
              </div>
            </Card>
            <aside className="sticky top-[72px] space-y-4">
              <Card className="p-5">
                <div className="flex items-baseline justify-between">
                  <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">Confidence</p>
                  <p className={cx("num text-[28px] font-semibold", kind === "unknown" ? "text-warn" : kind === "real" ? "text-danger" : "text-info")}>{conf == null ? "n/a" : pct(conf)}</p>
                </div>
                {conf == null
                  ? <p className="mt-2 text-[13px] text-muted">Not scored: a broken physical law opened this case, so no detector probability exists.</p>
                  : <div className="mt-3"><ConfidenceBar value={conf} tone={TONE[kind]} /></div>}
                {(() => { const mc = det.model_check ?? row?.model_check; const m = mc && modelCheckText(mc); return m && (
                  <div className="mt-3 rounded-lg border border-line bg-slate-50 px-3 py-2.5 text-[13px]">
                    <p className="flex items-center gap-2"><span className="text-muted">Investigation</span><Chip tone={m.tone}>{m.short}</Chip></p>
                    <p className="mt-1 leading-snug text-ink/80">{m.long}</p>
                  </div>); })()}
                <p className={cx("mt-3 text-[13px] leading-snug", kind === "unknown" ? "text-warn" : "text-ink/80")}>{SENTENCE_FOR[kind]}</p>
                <dl className="mt-4 space-y-2 border-t border-line pt-4 text-[13px]">
                  <div className="grid grid-cols-[84px_1fr] gap-2"><dt className="text-muted">Detector</dt><dd>{conf == null ? "none ran" : `${(v as { model_version?: string }).model_version || "model"} · ${pct(conf)} ${(v.label ?? "").replaceAll("_", " ")}`}</dd></div>
                  <div className="grid grid-cols-[84px_1fr] gap-2"><dt className="text-muted">Agent</dt><dd className="num">{row ? `${row.checks_used} checks · ${row.llm_calls} model calls` : "n/a"}</dd></div>
                  <div className="grid grid-cols-[84px_1fr] gap-2"><dt className="text-muted">Explanation</dt><dd>{p ? `${p.explanation.generator === "llm" ? "agent" : "rule template"} · ${lastCheck ? (lastCheck.passed ? "claims passed" : "claims rejected") : "no claim check"}` : "none yet"}</dd></div>
                  <div className="grid grid-cols-[84px_1fr] gap-2"><dt className="text-muted">Policy</dt><dd>{a.data ? `version ${a.data.policy_version}` : "none yet"}{p?.escalation_reason ? ` · ${p.escalation_reason.replaceAll("_", " ")}` : ""}</dd></div>
                </dl>
              </Card>
              <Card className="p-5 text-[13px]">
                <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">Who decides</p>
                <p className="mt-2 flex flex-wrap gap-2"><KindChip kind={row ? familyOf(row) : kind === "unknown" ? "check" : kind} />{phase === "person" ? <Chip tone="warn">A person decides</Chip> : phase === "investigating" ? <Chip tone="brand">The agent is investigating</Chip> : <Chip tone="ok">Closed</Chip>}</p>
                {row?.audience && <p className="mt-3 text-muted">This case is for: <b className="text-ink">{row.audience === "steg" ? "STEG" : row.audience === "customer" ? "the household" : "STEG and the household"}</b>.</p>}
              </Card>
            </aside>
          </div>

          <div className="mt-5 space-y-5">
            <DecisionPanel id={id} det={det} canDecide={canDecide} />
            <div className="grid grid-cols-2 gap-5"><Checked d={det} /><Who d={det} a={a.data} /></div>
            {p?.hypotheses?.length ? (
              <Card>
                <CardHead title="Possible causes" note={`${p.hypotheses.filter((h) => h.status === "supported").length} supported · ${p.hypotheses.filter((h) => h.status === "open").length} open · ${p.hypotheses.filter((h) => h.status === "eliminated").length} ruled out`} />
                <ul className="flex flex-wrap gap-2 p-5">
                  {p.hypotheses.slice().sort((x, y) => x.status.localeCompare(y.status)).map((h, i) => (
                    <li key={i}><Chip tone={h.status === "supported" ? "ok" : h.status === "eliminated" ? "neutral" : "info"} className={h.status === "eliminated" ? "line-through" : ""}>{cap(causeName(h.channel ? `${h.kind}:${h.channel}` : h.kind))} · {h.status === "eliminated" ? "ruled out" : h.status}</Chip></li>
                  ))}
                </ul>
              </Card>
            ) : null}
            <Card>
              <CardHead title="What to do, best value first" note="Value comes from the case's own evidence; assumptions are shown" />
              <div className="p-5">
                {proposed ? (
                  <Async q={a} what="the ranked actions">{(x) => (
                    <>
                      {x.ranked.length ? <ul className="space-y-4">{x.ranked.map((r) => <ActionCard key={r.action_hash} r={r} a={x} id={id} canDecide={canDecide} />)}</ul> : <p className="text-[13px] text-muted">The agent proposed no action with a value yet.</p>}
                      {x.case_value && <p className="mt-4 rounded-lg bg-slate-50 px-4 py-3 text-[13px]"><b>What the case delivers even with no action.</b> {x.case_value.text || (x.case_value.computable ? `${x.case_value.amount} ${UNIT[x.case_value.unit ?? ""] ?? x.case_value.unit}` : x.case_value.reason)}</p>}
                      {x.not_claimed.length > 0 && <p className="mt-3 text-[12px] text-muted">Deliberately not claimed: {x.not_claimed.join("; ")}.</p>}
                    </>
                  )}</Async>
                ) : <p className="text-[13px] text-muted">The agent has not proposed yet; actions appear when it has.</p>}
              </div>
            </Card>
            <div className="grid grid-cols-2 gap-5"><RecordCause d={det} id={id} /><CustomerAnswer d={det} /></div>
            <Timeline d={det} t={t.data} />
            <Shap d={det} />
          </div>
        </>
      );
    }}</Async>
  );
}
