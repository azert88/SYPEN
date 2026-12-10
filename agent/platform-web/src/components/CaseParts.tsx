"use client";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Btn, Card, CardHead, Chip, Dot, cx, type Tone } from "@/components/ui";
import { ApiError, post, why } from "@/lib/api";
import { MANIP_TEXT, RESULT_TEXT, type Family, type Kind, type Result } from "@/lib/domain";
import type { Actions, Detail, RankedAction } from "@/lib/types";
import { actionName, cap, checkName, lawName } from "@/lib/words";

export const UNIT: Record<string, string> = { customer_minutes: "customer-minutes", kWh: "kWh", TND: "TND", truck_rolls_avoided: "truck rolls avoided", peak_loading_pct: "% of peak loading" };
export const TONE: Record<Kind, Tone> = { real: "danger", data: "info", unknown: "warn" };

export function KindCards({ kind }: { kind: Family }) {
  return (
    <div className="grid grid-cols-3 gap-3" role="group" aria-label="What the evidence says">
      {([kind === "manip" ? "manip" : "real", "data", ["normal", "check", "pending", "equipment"].includes(kind) ? kind : "check"] as Family[]).map((k) => {
        const on = k === kind, t = k === "manip" ? MANIP_TEXT : RESULT_TEXT[k as Result];
        return (
          <div key={k} aria-current={on ? "true" : undefined}
            className={cx("rounded-xl border px-4 py-3.5 transition-all", on
              ? k === "real" ? "border-danger bg-danger-soft/60 ring-1 ring-danger/30" : k === "manip" ? "border-warn-bar bg-warn-soft/70 ring-1 ring-warn-bar/40" : k === "data" ? "border-info bg-info-soft/70 ring-1 ring-info/30" : k === "normal" ? "border-ok bg-ok-soft/60 ring-1 ring-ok/30" : k === "pending" ? "border-brand bg-brand-soft/60 ring-1 ring-brand/30" : "border-warn-bar bg-warn-soft/70 ring-1 ring-warn-bar/40"
              : "border-line bg-slate-50 opacity-60")}>
            <p className="flex items-center gap-2 text-[15px] font-semibold">{on && <Dot tone={k === "manip" || k === "check" ? "warn" : k === "normal" ? "ok" : k === "pending" ? "brand" : TONE[k as Kind]} />}{t.title}</p>
            <p className="mt-1 text-[12.5px] leading-snug text-muted">{t.blurb}</p>
          </div>
        );
      })}
    </div>
  );
}

const OUTCOME: Record<string, string> = {
  neighbours_moved: "Yes: the neighbours moved too, so the grid itself changed, not only this meter.",
  neighbours_normal: "No: the neighbours stayed steady, so the change is local to this house.",
  upstream_moved: "Yes: the transformer saw it too, so the change came from upstream.",
  upstream_normal: "No: the transformer stayed steady, so the change is local to this house.",
  balance_ok: "The feeder's power adds up: the readings are consistent with the transformer.",
  balance_broken: "The feeder's power does not add up: one reading is not what the grid carried.",
  meters_agree: "Yes: both meters read the same, so the reading is what the house really drew.",
  meters_disagree: "No: the check meter disagrees, so the main meter is the suspect.",
  planned_maintenance: "Planned maintenance was under way on this house's link: a silent meter is expected.",
  no_planned_maintenance: "No planned maintenance at that time.",
};

export function Checked({ d }: { d: Detail }) {
  // law_screen holds only counts; the per-law results are in law_report (the investigation's own record)
  const laws: [string, string][] = (d.law_report?.results ?? []).map((x) => [x.law_id, x.status]);
  const held = laws.filter(([, v]) => v === "verified").length, broken = laws.filter(([, v]) => v === "violated").length, na = laws.length - held - broken;
  const checks = d.checks_run?.length ? d.checks_run : d.resource.proposal?.checks_run ?? [];   // a fallback proposal lists none
  const find = (...ids: string[]) => checks.find((c) => ids.includes(c.check_id));
  const nb = find("neighbour_voltage_consistency", "upstream_voltage_consistency", "feeder_power_balance"), m2 = find("check_meter_agreement");
  // an answer that could not decide is still work done: say what was measured and why it does not count either way
  const say = (c?: { check_id: string; outcome?: string; note?: string }) => !c ? "Not asked on this case: the agent spent its checks on other questions."
    : c.outcome === "unsupported" ? `Asked, not decisive here: ${(c.note || "the data could not settle it").replace(/\s*\(.*\)$/, "")}. It counts neither for nor against a cause.`
    : `${OUTCOME[c.outcome ?? ""] ?? `${cap(checkName(c.check_id))}: ${String(c.outcome ?? "run").replaceAll("_", " ")}.`}`;
  const rows: [string, string][] = [
    ["Do the physical laws of the network hold?", !laws.length ? "Not screened on this case." : `${broken ? `No: ${broken} broken, ${held} hold.` : held ? `Yes, as far as they could be checked: ${held} hold, none broken.` : "None could be tested on this window."}${na ? ` ${na} more could not apply here (an instrument this feeder lacks, no sunlight, or nothing for the law to test), so they count neither way.` : ""}`],
    ["Do the neighbours and the transformer see the same voltage?", say(nb)],
    ["Does the house's check meter see the same thing?", say(m2)],
  ];
  const hy = d.resource.proposal?.hypotheses ?? [], out = hy.filter((h) => h.status === "eliminated").length, open = hy.filter((h) => h.status !== "eliminated").length;
  const broke = laws.filter(([, v]) => v === "violated").map(([k]) => lawName(k));
  return (
    <Card>
      <CardHead title="How it was checked" note="The grid was asked, not only the model." />
      <ul className="divide-y divide-line px-5">
        {rows.map(([q, a]) => <li key={q} className="py-3"><p className="text-[14px] font-semibold">{q}</p><p className="mt-0.5 text-[13px] text-muted">{a}</p></li>)}
      </ul>
      {broke.length > 0 && <p className="border-t border-line px-5 py-3 text-[12.5px] text-muted">Broken: {broke.join(", ")}.</p>}
      {hy.length > 0 && <p className="border-t border-line px-5 py-3 text-[12.5px] text-muted">What this settled: {out} possible cause{out === 1 ? "" : "s"} ruled out, {open} still in play{open > 1 ? ", so a person chooses with this evidence in hand" : ""}. Every answer above is on the audit trail.</p>}
    </Card>
  );
}

export function Who({ d, a }: { d: Detail; a?: Actions }) {
  const p = d.resource.proposal;
  const executed = new Set(d.executed), approved = new Set(d.approved);
  const alone = (p?.proposed_actions ?? []).filter((x) => executed.has(x.action_hash) && !approved.has(x.action_hash));
  const byPerson = (p?.proposed_actions ?? []).filter((x) => executed.has(x.action_hash) && approved.has(x.action_hash));
  const waits = (a?.ranked ?? []).filter((r) => r.state === "awaiting_approval");
  return (
    <Card>
      <CardHead title="What the AI did alone, and what waits for a person" />
      <div className="space-y-3 p-5">
        {alone.map((x) => (
          <div key={x.action_hash} className="rounded-lg bg-slate-50 px-4 py-3">
            <p className="flex flex-wrap items-center gap-2 text-[14px] font-semibold">{actionName(x.action)} <Chip tone="ok">by the AI alone</Chip><Chip>reversible</Chip></p>
            <p className="mt-1 text-[13px] text-muted">{x.action === "flag_sample" ? "Mark the suspect readings; the raw values are kept." : "Applied by the policy, which the AI cannot change."}</p>
          </div>
        ))}
        {!alone.length && <p className="text-[13px] text-muted">{p ? "The AI has applied nothing on its own on this case." : "The agent has not proposed yet."}</p>}
        {byPerson.map((x) => <p key={x.action_hash} className="flex flex-wrap items-center gap-2 rounded-lg bg-slate-50 px-4 py-3 text-[14px] font-semibold">{actionName(x.action)} <Chip tone="brand">approved by a person</Chip></p>)}
        {waits.map((r) => (
          <div key={r.action_hash} className="rounded-lg border border-warn-bar/40 bg-warn-soft/50 px-4 py-3">
            <p className="flex flex-wrap items-center gap-2 text-[14px] font-semibold">{actionName(r.action)} <Chip tone="warn">A person decides</Chip></p>
            <p className="mt-1 text-[13px] text-muted">Waiting for approval below.</p>
          </div>
        ))}
        <p className="text-[12.5px] leading-relaxed text-muted">The AI may only take safe actions that can be undone. Anything that touches the installation, or the grid, is decided by a person.</p>
      </div>
    </Card>
  );
}

function Value({ r }: { r: RankedAction }) {
  const v = r.value;
  if (!v.computable) return <p className="max-w-[200px] text-[12.5px] text-muted">Value not computable{v.reason ? `: ${v.reason}` : "."}</p>;
  return (
    <div>
      <p className="num text-[20px] font-semibold tracking-tight">{Number(v.amount).toLocaleString("en-GB", { maximumFractionDigits: 1 })} <span className="text-[13px] font-medium text-muted">{UNIT[v.unit ?? ""] ?? v.unit}</span></p>
      {v.tnd_equivalent != null && <p className="num text-[12.5px] text-muted">about {v.tnd_equivalent.toLocaleString("en-GB", { maximumFractionDigits: 1 })} TND{v.label ? ` · ${v.label}` : ""}</p>}
    </div>
  );
}

export function ActionCard({ r, a, id, canDecide }: { r: RankedAction; a: Actions; id: string; canDecide: boolean }) {
  const qc = useQueryClient();
  const [rejecting, setRejecting] = useState(false);
  const [reason, setReason] = useState("");
  const [note, setNote] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const pending = r.state === "awaiting_approval";
  const assumptions = a.assumptions.filter((x) => r.value.assumptions.includes(x.key));

  async function decide(decision: "approved" | "rejected") {
    setBusy(true); setNote(null);
    try {
      await post("/v1/operator/decisions", { investigation_id: id, action_hash: r.action_hash, decision, reason: reason.trim() });
      setNote({ ok: true, text: decision === "approved" ? "Approved. The approval service recorded it under your key." : "Rejected. Your reason is in the audit trail." });
      qc.invalidateQueries({ predicate: (q) => /platform\/(incidents|actions)|investigations/.test(String(q.queryKey[0])) });
    } catch (e) {
      setNote({ ok: false, text: e instanceof ApiError && e.status === 403 ? "Deciding needs the STEG operator key." : why(e) });
    } finally { setBusy(false); }
  }

  return (
    <li className="rounded-xl border border-line bg-white p-5">
      <div className="flex items-start justify-between gap-6">
        <div className="min-w-0">
          <p className="flex flex-wrap items-center gap-2">
            <span className="num grid h-6 w-6 place-items-center rounded-full bg-navy text-[12px] font-semibold text-white" aria-label={`Rank ${r.rank}`}>{r.rank}</span>
            <b className="text-[15px]">{r.title || actionName(r.action)}</b>
            {r.authority === "auto" ? <><Chip tone="ok">by the AI alone</Chip><Chip>reversible</Chip></> : <Chip tone="warn">A person decides</Chip>}
            {!pending && <Chip tone={r.state === "executed" || r.state === "approved" ? "ok" : "neutral"}>{r.state.replaceAll("_", " ")}</Chip>}
          </p>
          <p className="mt-2 text-[13.5px] leading-relaxed text-ink/85">{r.why}</p>
          {r.value.text && <p className="mt-1.5 text-[13px] text-muted">{r.value.text}</p>}
        </div>
        <div className="shrink-0 text-right"><Value r={r} /></div>
      </div>

      {(assumptions.length > 0 || r.value.notes.length > 0 || r.evidence.length > 0) && (
        <details className="mt-3 text-[13px]">
          <summary className="cursor-pointer font-medium text-brand">What this value rests on</summary>
          <div className="mt-2 space-y-2 rounded-lg bg-slate-50 p-3">
            {assumptions.length > 0 && <ul className="space-y-1">{assumptions.map((x) => <li key={x.key}><b>{x.key.replaceAll("_", " ")}</b> = <span className="num">{String(x.value)}{x.unit ? ` ${x.unit}` : ""}</span> <span className="text-muted">(assumption: {x.assumption}{x.source ? `; ${x.source}` : ""})</span></li>)}</ul>}
            {r.value.notes.length > 0 && <p className="text-muted">Not claimed: {r.value.notes.join("; ")}.</p>}
            {r.evidence.length > 0 && <p className="text-muted">Evidence: {r.evidence.map((e) => e.evidence_id).join(", ")}</p>}
          </div>
        </details>
      )}

      {r.work_order_id ? (
        <p className="mt-3 rounded-lg bg-ok-soft/60 px-3 py-2 text-[13px]">Work order <b className="num">{r.work_order_id}</b> · {String(r.work_order_status ?? "open").replaceAll("_", " ")}</p>
      ) : r.work_order && (
        <div className="mt-3 rounded-lg border border-dashed border-line px-3 py-2.5 text-[13px]">
          <p className="font-semibold">{pending ? "Approving opens this work order" : "Work order draft"}</p>
          <p className="mt-0.5 text-muted">{r.work_order.who} · {r.work_order.what} · at {r.work_order.where} · due <span className="num">{new Date(r.work_order.due).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}</span></p>
          {r.work_order.checklist.length > 0 && <ul className="mt-1.5 list-inside list-disc text-muted">{r.work_order.checklist.map((c) => <li key={c}>{c}</li>)}</ul>}
        </div>
      )}

      {pending && (
        <div className="mt-4 border-t border-line pt-4">
          {canDecide ? (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <Btn variant="ok" disabled={busy} onClick={() => decide("approved")}>Approve</Btn>
                {!rejecting && <Btn variant="danger" disabled={busy} onClick={() => setRejecting(true)}>Reject</Btn>}
                <span className="text-[12px] text-muted">You decide. The agent cannot, and the policy never lets it.</span>
              </div>
              {rejecting && (
                <div className="mt-3 flex items-start gap-2">
                  <label className="sr-only" htmlFor={`why-${r.rank}`}>Why you reject it</label>
                  <textarea id={`why-${r.rank}`} value={reason} onChange={(e) => setReason(e.target.value)} rows={2} placeholder="Why do you reject it? It is recorded in the audit trail."
                    className="min-w-0 flex-1 rounded-lg border border-line px-3 py-2 text-[13px] outline-none focus:border-brand" />
                  <Btn variant="danger" disabled={busy || !reason.trim()} onClick={() => decide("rejected")}>Confirm rejection</Btn>
                  <Btn onClick={() => setRejecting(false)}>Cancel</Btn>
                </div>
              )}
            </>
          ) : <p className="text-[13px] text-muted">Only the STEG operator decides this action.</p>}
          {note && <p role="status" className={cx("mt-2 text-[13px]", note.ok ? "text-ok" : "text-danger")}>{note.text}</p>}
        </div>
      )}
    </li>
  );
}
