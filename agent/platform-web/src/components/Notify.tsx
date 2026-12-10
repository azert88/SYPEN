"use client";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { deliveries, useContact, useRead } from "@/lib/contact";
import type { Messages } from "@/lib/customer";
import { useGet } from "@/lib/hooks";
import { tr } from "@/lib/i18n";

/** The bell in the customer bar: alerts not yet opened in Notifications. */
export function Bell({ house }: { house: string }) {
  const q = useGet<Messages>("/v1/customer/messages", { refetchMs: 15000 });
  const read = useRead(house);
  const n = (q.data?.messages ?? []).filter((m) => !read.includes(m.id)).length;
  return (
    <Link href="/customer/notifications/" aria-label={tr("Notifications: {n} unread", { n })}
      className="relative flex h-9 w-9 items-center justify-center rounded-full text-white/85 hover:bg-white/10 hover:text-white">
      <svg aria-hidden width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M6 8a6 6 0 1 1 12 0c0 7 3 9 3 9H3s3-2 3-9" /><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0" />
      </svg>
      {n > 0 && <span className="num absolute -right-0.5 -top-0.5 min-w-[18px] rounded-full bg-[#f04438] px-1 text-center text-[10.5px] font-bold leading-[18px] text-white ring-2 ring-navy">{n > 9 ? "9+" : n}</span>}
    </Link>
  );
}

/** When a new alert opens on the house while the space is open: the SMS / e-mail it would send, shown for a few seconds. */
export function Toast({ house }: { house: string }) {
  const q = useGet<Messages>("/v1/customer/messages", { refetchMs: 15000 });
  const contact = useContact(house);
  const seen = useRef<Set<string> | null>(null);
  const [shown, setShown] = useState<{ id: string; title: string; lines: string[] } | null>(null);
  useEffect(() => {
    const ms = q.data?.messages;
    if (!ms) return;
    if (!seen.current) { seen.current = new Set(ms.map((m) => m.id)); return; }    // the alerts already there: no pop-up
    const fresh = ms.find((m) => !seen.current!.has(m.id));
    ms.forEach((m) => seen.current!.add(m.id));
    if (!fresh) return;
    const d = deliveries(fresh, contact);
    setShown({ id: fresh.id, title: tr(fresh.title), lines: d.length ? d.map((x) => `${x.channel === "sms" ? "SMS" : "E-mail"} → ${x.to}`) : [tr("Add a phone or an e-mail in My details to be told by SMS or e-mail.")] });
    const t = window.setTimeout(() => setShown(null), 9000);
    return () => window.clearTimeout(t);
  }, [q.data, contact]);
  if (!shown) return null;
  return (
    <div role="status" className="em-toast fixed bottom-6 right-6 z-50 w-[360px] overflow-hidden rounded-2xl border border-line bg-white shadow-2xl">
      <div className="flex items-start gap-3 px-5 py-4">
        <span aria-hidden className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-warn-soft text-[17px]">!</span>
        <div className="min-w-0">
          <p className="text-[11px] font-semibold uppercase tracking-[0.1em] text-warn">{tr("New alert on your home")}</p>
          <p className="mt-0.5 text-[14.5px] font-semibold leading-snug">{shown.title}</p>
          {shown.lines.map((l) => <p key={l} className="mt-1 text-[12.5px] text-muted">{l} · {tr("sent (simulated)")}</p>)}
          <Link href={`/customer/message/?id=${encodeURIComponent(shown.id)}`} onClick={() => setShown(null)} className="mt-2 inline-block text-[13px] font-semibold text-brand hover:underline">{tr("See what the AI found")} →</Link>
        </div>
        <button type="button" onClick={() => setShown(null)} aria-label={tr("Close")} className="ml-auto text-[18px] leading-none text-muted hover:text-ink">×</button>
      </div>
    </div>
  );
}
