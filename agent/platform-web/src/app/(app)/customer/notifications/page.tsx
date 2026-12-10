"use client";
import Link from "next/link";
import { useEffect } from "react";
import { Async, Card, CardHead, Chip, PageTitle } from "@/components/ui";
import { deliveries, markRead, useContact, useRead } from "@/lib/contact";
import type { Messages } from "@/lib/customer";
import { useGet } from "@/lib/hooks";
import { tr } from "@/lib/i18n";
import { useMe } from "@/lib/session";
import { ago } from "@/lib/words";

export default function NotificationsPage() {
  const house = useMe()?.house ?? "";
  const q = useGet<Messages>("/v1/customer/messages", { refetchMs: 15000 });
  const contact = useContact(house);
  const read = useRead(house);
  const ids = (q.data?.messages ?? []).map((m) => m.id).join(",");
  // opening this page reads them, a moment after they are shown (the "new" marks are seen first)
  useEffect(() => { if (!ids || !house) return; const t = window.setTimeout(() => markRead(house, ids.split(",")), 2500); return () => window.clearTimeout(t); }, [ids, house]);
  const channels = [contact.sms && contact.phone ? "SMS" : null, contact.mail && contact.email ? "E-mail" : null].filter(Boolean);
  return (
    <>
      <PageTitle title={tr("Notifications")} sub={tr("Each alert on your home is sent to you as it opens, on the channels you chose. Demo: nothing leaves this computer; each message is shown as it would be delivered.")} />
      <Card className="mb-5">
        <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-4 text-[13.5px]">
          <p>{channels.length ? <>{tr("You are told by")} <b>{channels.join(" + ")}</b>{contact.phone && contact.sms ? ` · ${contact.phone}` : ""}{contact.email && contact.mail ? ` · ${contact.email}` : ""}</> : <span className="text-warn">{tr("No phone or e-mail yet: you only see alerts here.")}</span>}</p>
          <Link href="/customer/profile/" className="font-semibold text-brand hover:underline">{tr("Change my details")}</Link>
        </div>
      </Card>
      <Async q={q} what={tr("your notifications")}>{(d) => d.messages.length ? (
        <ol className="space-y-4">
          {d.messages.map((m) => {
            const out = deliveries(m, contact), unread = !read.includes(m.id);
            return (
              <li key={m.id}>
                <Card>
                  <CardHead title={tr(m.title)} note={<span className="num">{ago(m.at) || tr("just now")}</span>} right={unread ? <Chip tone="warn">{tr("new")}</Chip> : <Chip>{tr("read")}</Chip>} />
                  <div className="grid gap-4 p-5 md:grid-cols-2">
                    {out.map((x) => x.channel === "sms" ? (
                      <div key="sms" className="rounded-2xl bg-slate-100 p-4">
                        <p className="text-[11px] font-semibold uppercase tracking-[0.1em] text-muted">SMS → {x.to} · {tr("sent (simulated)")}</p>
                        <p className="mt-2 max-w-[90%] rounded-2xl rounded-tl-sm bg-white px-3.5 py-2.5 text-[13.5px] shadow-sm">{x.text}</p>
                      </div>
                    ) : (
                      <div key="mail" className="rounded-2xl border border-line p-4">
                        <p className="text-[11px] font-semibold uppercase tracking-[0.1em] text-muted">E-mail → {x.to} · {tr("sent (simulated)")}</p>
                        <p className="mt-2 text-[13.5px] font-semibold">{x.subject}</p>
                        <p className="mt-1.5 whitespace-pre-line text-[13px] leading-relaxed text-slate-700">{x.text}</p>
                      </div>
                    ))}
                    {!out.length && <p className="text-[13px] text-muted">{tr("Shown here only.")} <Link href="/customer/profile/" className="text-brand hover:underline">{tr("Add a phone or an e-mail")}</Link></p>}
                  </div>
                  <div className="border-t border-line px-5 py-3"><Link href={`/customer/message/?id=${encodeURIComponent(m.id)}`} className="text-[13px] font-semibold text-brand hover:underline">{tr("See what the AI found")} →</Link></div>
                </Card>
              </li>
            );
          })}
        </ol>
      ) : <Card><p className="p-5 text-[13.5px] text-muted">{tr("No alert yet. When one opens on your home, it arrives here and by SMS or e-mail.")}</p></Card>}</Async>
    </>
  );
}
