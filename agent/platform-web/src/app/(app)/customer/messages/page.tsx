"use client";
import { tr } from "@/lib/i18n";
import Link from "next/link";
import { Async, Card, CardHead, Chip, PageTitle } from "@/components/ui";
import type { Messages } from "@/lib/customer";
import { useGet } from "@/lib/hooks";
import { ago } from "@/lib/words";

export default function MessagesPage() {
  const q = useGet<Messages>("/v1/customer/messages", { refetchMs: 15000 });
  const m = q.data?.messages ?? [];
  return (
    <>
      <PageTitle title={tr("Alerts on my home")} sub={tr("Each time the system flags an unusual reading on your own meter, its AI agent investigates it and explains the cause here. Only your home: never your neighbours'.")} />
      <div className="space-y-5">
        <Card>
          <CardHead title={tr("Alerts and what the agent found")} note={<span className="num">{m.length}</span>} />
          <Async q={q} what={tr("your messages")}>{() => m.length ? (
            <ul>
              {m.map((x) => (
                <li key={x.id}>
                  <Link href={`/customer/message/?id=${encodeURIComponent(x.id)}`} className="flex items-start justify-between gap-4 border-b border-l-[3px] border-b-line border-l-warn-bar px-5 py-3.5 last:border-b-0 hover:bg-brand-soft/40">
                    <span><b className="block text-[14.5px]">{tr(x.title)}</b><span className="mt-0.5 block text-[13.5px] text-muted">{tr(x.what_happened)}</span>
                      <span className="mt-2 flex gap-2">{x.status === "closed" && <Chip>{tr("closed")}</Chip>}{x.reply ? <Chip tone="ok">{tr("you answered")}</Chip> : x.status === "open" && <Chip tone="warn">{tr("your answer is welcome")}</Chip>}</span></span>
                    <span className="num shrink-0 text-[12px] text-muted">{ago(x.at) || tr("just now")}</span>
                  </Link>
                </li>
              ))}
            </ul>
          ) : <p className="p-5 text-[13.5px] text-muted">{tr("No alert on your home. When the system flags an unusual reading, the agent's findings appear here.")}</p>}</Async>
        </Card>
      </div>
    </>
  );
}
