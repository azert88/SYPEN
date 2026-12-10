"use client";
import { tr } from "@/lib/i18n";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { post, why } from "@/lib/api";
import { useGet } from "@/lib/hooks";
import { ago } from "@/lib/words";
import { Btn, Card, CardHead, Chip, cx } from "./ui";

export type Consent = { house: string; status: "unanswered" | "granted" | "refused"; at: string | null };
const PATH = "/v1/customer/consent";

function useAnswer() {
  const qc = useQueryClient();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  async function answer(granted: boolean): Promise<boolean> {
    setBusy(true); setErr(null);
    try { await post(PATH, { granted }); qc.invalidateQueries({ queryKey: [PATH] }); return true; }
    catch (e) { setErr(why(e)); return false; }
    finally { setBusy(false); }
  }
  return { busy, err, answer };
}

const WHAT = [
  "Your consumption: the power your meter measures every 15 minutes, and its history.",
  "Who sees it: STEG operators only, to understand an alert on your home or on your street. Never your neighbours.",
  "What does not change: the anomaly detection on the network keeps running either way, and you always see your own readings.",
];

// asked once per opening of the customer space (a page load), not again on every page change
let askedThisVisit = false;

/** The window a customer meets each time they open their space: may STEG look at their consumption? */
export function ConsentGate() {
  const q = useGet<Consent>(PATH);
  const { busy, err, answer } = useAnswer();
  // a reload for a language change is the same visit (lib/i18n.ts setLang)
  const [asked, setAsked] = useState(() => {
    if (typeof window !== "undefined" && window.sessionStorage.getItem("em.langReload")) { window.sessionStorage.removeItem("em.langReload"); askedThisVisit = true; }
    return askedThisVisit;
  });
  const decide = async (granted: boolean) => { if (await answer(granted)) { askedThisVisit = true; setAsked(true); } };
  const c = q.data;
  const open = !!c && !asked;
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-navy/55 p-6 backdrop-blur-[2px]">
      <div role="dialog" aria-modal="true" aria-labelledby="consent-title" aria-describedby="consent-body"
        className="w-full max-w-[560px] rounded-2xl border border-line bg-white shadow-2xl">
        <div className="border-b border-line px-7 pb-4 pt-6">
          <p className="text-[11px] font-semibold uppercase tracking-[0.1em] text-brand">{tr("Your authorisation")}</p>
          <h2 id="consent-title" className="mt-1 text-[21px] font-semibold tracking-tight">{tr("May STEG view your consumption?")}</h2>
        </div>
        <div id="consent-body" className="space-y-3 px-7 py-5 text-[14px] leading-relaxed">
          <ul className="space-y-2.5">{WHAT.map((t) => <li key={t} className="flex gap-2.5"><span aria-hidden className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-brand" />{tr(t)}</li>)}</ul>
          {c.status !== "unanswered" && <p className="rounded-lg bg-slate-50 px-3 py-2 text-[13px]">{tr("Your current answer:")} <b>{c.status === "granted" ? tr("authorised") : tr("refused")}</b>{c.at ? tr(", given {t}", { t: ago(c.at) }) : ""}.</p>}
          <p className="text-[13px] text-muted">{tr("We ask each time you open your space. You can also change your answer on My home. Every answer is kept in the audit trail.")}</p>
          {err && <p role="alert" className="text-[13px] text-danger">{err}</p>}
        </div>
        <div className="flex justify-end gap-3 border-t border-line px-7 py-4">
          <Btn disabled={busy} onClick={() => decide(false)}>{tr("Refuse")}</Btn>
          <Btn autoFocus variant="primary" disabled={busy} onClick={() => decide(true)}>{tr("Accept")}</Btn>
        </div>
      </div>
    </div>
  );
}

/** My home: the answer given, and a way to change it. */
export function ConsentCard() {
  const q = useGet<Consent>(PATH);
  const { busy, err, answer } = useAnswer();
  const c = q.data;
  if (!c || c.status === "unanswered") return null;
  const yes = c.status === "granted";
  return (
    <Card>
      <CardHead title={tr("STEG's view of your consumption")} right={<Chip tone={yes ? "ok" : "warn"}>{yes ? tr("authorised") : tr("refused")}</Chip>} />
      <div className="flex items-center justify-between gap-4 px-5 py-4 text-[13.5px]">
        <p className={cx(!yes && "text-warn")}>{yes ? tr("STEG operators can see your consumption to understand alerts.") : tr("STEG operators cannot see your consumption. Detection on the network still runs.")}
          {c.at && <span className="ml-1 text-muted">Answered {ago(c.at) || "just now"}.</span>}</p>
        <Btn disabled={busy} onClick={() => answer(!yes)}>{yes ? tr("Withdraw my authorisation") : tr("Authorise STEG")}</Btn>
      </div>
      {err && <p role="alert" className="px-5 pb-3 text-[13px] text-danger">{err}</p>}
    </Card>
  );
}
