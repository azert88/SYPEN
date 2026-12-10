"use client";
import { tr } from "@/lib/i18n";
import Link from "next/link";
import { Async, Btn, Card, CardHead, Kpi, PageTitle, Unavailable } from "@/components/ui";
import type { Report } from "@/lib/customer";
import { useGet } from "@/lib/hooks";
import { ago, pct } from "@/lib/words";

const day = (iso: string) => new Date(`${iso}T12:00:00`).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" });
const kwh = (x: number | null | undefined) => (x == null ? "n/a" : `${x.toFixed(1)} kWh`);

function Bars({ items, unit, height = 150 }: { items: { label: string; value: number | null; hot?: boolean }[]; unit: string; height?: number }) {
  const max = Math.max(...items.map((i) => i.value ?? 0), 1e-9);
  return (
    <div className="flex items-end gap-1.5" style={{ height }} role="img" aria-label={items.map((i) => `${i.label}: ${i.value == null ? "no data" : `${i.value.toFixed(2)} ${unit}`}`).join("; ")}>
      {items.map((i) => (
        <div key={i.label} className="flex h-full min-w-0 flex-1 flex-col items-center justify-end gap-1" title={`${i.label}: ${i.value == null ? "no data" : `${i.value.toFixed(2)} ${unit}`}`}>
          <div className={i.hot ? "w-full rounded-t bg-warn-bar" : "w-full rounded-t bg-brand/80"} style={{ height: `${((i.value ?? 0) / max) * 100}%`, minHeight: i.value ? 2 : 0 }} />
          <span className="num truncate text-[10.5px] text-muted">{i.label}</span>
        </div>
      ))}
    </div>
  );
}

export default function ReportPage() {
  const q = useGet<Report>("/v1/customer/report", { refetchMs: 60000 });
  return (
    <>
      <div className="flex items-start justify-between gap-4">
        <PageTitle title={tr("Weekly report")} sub={tr("Your last 7 days from your own meter, compared with the week before, and what your declared devices weigh in it.")} />
        <Btn onClick={() => window.print()} className="print:hidden">{tr("Print or save as PDF")}</Btn>
      </div>
      <Async q={q} what={tr("your weekly report")}>{(r) => {
        if (r.this_week_kwh == null) return <Unavailable what={tr("your weekly report")} reason={r.missing ?? "no reading this week"} />;
        const change = r.last_week_kwh ? (r.this_week_kwh - r.last_week_kwh) / r.last_week_kwh : null;
        const peakH = r.by_hour_kw.reduce<number>((b, v, i) => ((v ?? -1) > (r.by_hour_kw[b] ?? -1) ? i : b), 0);
        const declared = r.devices.reduce((a, d) => a + d.kwh, 0);
        const maxDev = Math.max(...r.devices.map((d) => d.kwh), r.other_kwh ?? 0, 1e-9);
        return (
          <div className="space-y-5">
            <p className="num text-[12.5px] text-muted">{tr("From {a} to {b}, meter clock.", { a: day(r.days[0].date), b: day(r.days[r.days.length - 1].date) })}</p>
            <div className="grid grid-cols-4 gap-4">
              <Kpi label={tr("This week")} value={kwh(r.this_week_kwh)} sub={tr("{n} kWh a day on average", { n: (r.this_week_kwh / 7).toFixed(1) })} />
              <Kpi label={tr("Week before")} value={kwh(r.last_week_kwh)} sub={r.last_week_kwh == null ? tr("no reading that week") : undefined} />
              <Kpi label={tr("Change")} value={change == null ? "n/a" : `${change > 0 ? "+" : ""}${Math.round(change * 100)} %`} tone={change == null ? undefined : change > 0.1 ? "warn" : change < -0.05 ? "ok" : undefined}
                sub={change == null ? undefined : Math.abs(change) < 0.005 ? tr("about the same as the week before") : change > 0 ? tr("more than the week before") : tr("less than the week before")} />
              <Kpi label={tr("Busiest hour")} value={`${String(peakH).padStart(2, "0")}:00`} sub={r.by_hour_kw[peakH] == null ? undefined : `${r.by_hour_kw[peakH]!.toFixed(2)} kW on average`} />
            </div>
            <div className="grid grid-cols-2 gap-5">
              <Card><CardHead title={tr("By day")} note="kWh" />
                <div className="p-5"><Bars unit="kWh" items={r.days.map((d) => ({ label: day(d.date).split(" ")[0], value: d.kwh }))} /></div></Card>
              <Card><CardHead title={tr("By hour of day")} note={tr("average kW; 18:00 to 22:00 is the evening peak")} />
                <div className="p-5"><Bars unit="kW" items={r.by_hour_kw.map((v, h) => ({ label: h % 3 ? "" : String(h), value: v, hot: h >= 18 && h < 22 }))} /></div></Card>
            </div>
            <Card>
              <CardHead title={tr("By device")} note={tr("An estimate from the devices you declared, not a measurement per device")} right={<Link href="/customer/equipment/" className="font-medium text-brand hover:underline">{tr("My equipment")}</Link>} />
              {r.devices.length ? (
                <ul className="space-y-2.5 p-5 text-[13.5px]">
                  {[...r.devices.map((d) => ({ k: d.item_id, n: d.name, v: d.kwh, s: d.share })), { k: "other", n: tr("Everything else"), v: r.other_kwh ?? 0, s: r.this_week_kwh ? (r.other_kwh ?? 0) / r.this_week_kwh : null }].map((x) => (
                    <li key={x.k} className="grid grid-cols-[220px_minmax(0,1fr)_130px] items-center gap-3">
                      <span className="truncate">{x.n}</span>
                      <span className="h-2.5 rounded-full bg-slate-100"><span className={x.k === "other" ? "block h-full rounded-full bg-slate-400" : "block h-full rounded-full bg-brand"} style={{ width: `${(x.v / maxDev) * 100}%` }} /></span>
                      <span className="num text-right">{x.v.toFixed(1)} kWh{x.s != null ? ` · ${pct(Math.min(x.s, 1))}` : ""}</span>
                    </li>))}
                  {r.declared_exceeds_measured && <li className="text-[12.5px] text-warn">Your declared devices add up to {declared.toFixed(1)} kWh, more than your meter measured: some hours or powers are probably too high.</li>}
                </ul>
              ) : <p className="p-5 text-[13.5px] text-muted">Declare your appliances on <Link href="/customer/equipment/" className="text-brand hover:underline">{tr("My equipment")}</Link> to see what each one weighs in your week.</p>}
            </Card>
            <Card>
              <CardHead title={tr("Alerts this week")} note={tr("investigated by the AI agent")} />
              {r.cases.length ? <ul className="divide-y divide-line">{r.cases.map((c) => (
                <li key={c.id}><Link href={`/customer/message/?id=${encodeURIComponent(c.id)}`} className="flex justify-between gap-4 px-5 py-3 text-[13.5px] hover:bg-brand-soft/40"><span>{tr(c.title)}</span><span className="num text-[12px] text-muted">{ago(c.at) || ""}</span></Link></li>
              ))}</ul> : <p className="p-5 text-[13.5px] text-muted">{tr("No alert on your home this week.")}</p>}
            </Card>
          </div>
        );
      }}</Async>
    </>
  );
}
