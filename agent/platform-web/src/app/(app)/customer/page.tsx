"use client";
import { tr } from "@/lib/i18n";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useMemo, useState } from "react";
import { ConsentCard } from "@/components/Consent";
import TimeChart from "@/components/TimeChart";
import { Async, Card, CardHead, Chip, Kpi, Seg, Unavailable } from "@/components/ui";
import type { Home, Messages, Series, Solar } from "@/lib/customer";
import { useGet } from "@/lib/hooks";
import { ago } from "@/lib/words";

const HomeScene = dynamic(() => import("@/scene/HomeScene"), { ssr: false, loading: () => <div className="h-[400px] animate-pulse rounded-xl bg-slate-100" /> });
type Range = "3" | "24" | "168";
const f = (x: number | null | undefined, d = 1) => (x == null ? "n/a" : x.toFixed(d));
const hhmm = (iso?: string) => (iso ? iso.slice(11, 16) : "");

function Consumption() {
  const [range, setRange] = useState<Range>("24");
  const q = useGet<Series>(`/v1/customer/series?hours=${range}`, { refetchMs: 30000 });
  const lines = useMemo(() => (q.data?.main_kw ? [{ label: tr("My consumption"), values: q.data.main_kw, color: "#1d5fd1", fill: true },
    ...(q.data.pv_kw ? [{ label: tr("My solar production"), values: q.data.pv_kw, color: "#e8a317" }] : [])] : []), [q.data]);
  return (
    <Card>
      <CardHead title={tr("My consumption")} note={q.data?.pv_kw ? tr("Your own meter, and your solar panels.") : tr("Your own meter only.")} right={<Seg<Range> label={tr("Time range")} value={range} onChange={setRange} options={[["3", "3 h"], ["24", "24 h"], ["168", "7 days"]]} />} />
      <div className="p-4">
        <Async q={q} what={tr("your consumption")}>{(d) => d.main_kw ? <TimeChart t={d.t} lines={lines} unit="kW" height={220} /> : <Unavailable what={tr("your consumption")} reason={d.missing.main ?? tr("the meter sent no power reading")} />}</Async>
      </div>
    </Card>
  );
}

/** What the panels and the battery gave this home in the last 24 hours, from its own meter. */
function SolarValue({ s }: { s: Solar }) {
  const share = s.self_sufficiency ?? 0;
  const R = 46, C = 2 * Math.PI * R;
  const row = (label: string, v: number, tone: string) => (
    <div className="flex items-center justify-between gap-3 border-b border-line py-2 last:border-0"><span className="flex items-center gap-2"><span aria-hidden className={`h-2.5 w-2.5 rounded-full ${tone}`} />{label}</span><b className="num">{v.toFixed(1)} kWh</b></div>
  );
  return (
    <Card>
      <CardHead title={tr("What your solar panels and battery give you")} note={tr("Last 24 hours, from your own meter")} />
      <div className="grid grid-cols-[200px_minmax(0,1fr)_minmax(0,1fr)] items-center gap-6 p-5">
        <div className="relative mx-auto h-[150px] w-[150px]">
          <svg viewBox="0 0 120 120" className="h-full w-full -rotate-90" aria-hidden>
            <circle cx="60" cy="60" r={R} fill="none" stroke="#e8eef6" strokeWidth="13" />
            <circle cx="60" cy="60" r={R} fill="none" stroke="#e8a317" strokeWidth="13" strokeLinecap="round" strokeDasharray={`${C * Math.min(share, 1)} ${C}`} />
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
            <span className="num text-[30px] font-semibold leading-none">{Math.round(share * 100)} %</span>
            <span className="mt-1 max-w-[100px] text-[11px] leading-tight text-muted">{tr("of your home's energy came from your own sun")}</span>
          </div>
        </div>
        <div className="text-[13.5px]">
          {row(tr("Made by your panels"), s.pv_kwh, "bg-[#e8a317]")}
          {row(tr("Used in your home"), s.self_used_kwh, "bg-emerald-500")}
          {row(tr("Sent to the grid"), s.export_kwh, "bg-sky-500")}
          {row(tr("Taken from the grid"), s.grid_kwh, "bg-slate-400")}
        </div>
        <div className="space-y-3">
          <div className="rounded-xl bg-emerald-50 px-4 py-3">
            <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-emerald-800">{tr("Saved on your bill")}</p>
            <p className="num mt-0.5 text-[24px] font-semibold text-emerald-900">≈ {s.saved_tnd.toFixed(2)} TND</p>
            <p className="text-[11.5px] text-emerald-800/80">{tr("{k} kWh you did not buy, at {p} TND/kWh (an assumption, not the STEG tariff)", { k: s.self_used_kwh.toFixed(1), p: s.tariff_tnd_per_kwh })}</p>
          </div>
          {s.battery && (
            <div className="rounded-xl bg-slate-50 px-4 py-3">
              <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">{tr("Your battery")}</p>
              <div className="mt-1.5 flex items-center gap-3">
                <span className="relative h-5 w-12 rounded-[5px] border-2 border-slate-500 after:absolute after:-right-[5px] after:top-1/2 after:h-2 after:w-[3px] after:-translate-y-1/2 after:rounded-r after:bg-slate-500">
                  <span className="absolute inset-[2px] origin-left rounded-[2px] bg-emerald-500" style={{ transform: `scaleX(${Math.max(0.04, s.battery.soc_now)})` }} />
                </span>
                <b className="num text-[18px]">{Math.round(s.battery.soc_now * 100)} %</b>
              </div>
              <p className="mt-1 text-[11.5px] text-muted">{tr("Between {a} % and {b} % today: it stores midday sun for the evening.", { a: Math.round(s.battery.soc_min * 100), b: Math.round(s.battery.soc_max * 100) })}</p>
            </div>
          )}
        </div>
      </div>
    </Card>
  );
}

export default function MyHome() {
  const home = useGet<Home>("/v1/customer/home", { refetchMs: 10000 });
  const msgs = useGet<Messages>("/v1/customer/messages", { refetchMs: 15000 });
  const m = msgs.data?.messages ?? [];
  const fresh = m.filter((x) => x.status === "open" && !x.reply).length;

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-[26px] font-semibold tracking-tight">{tr("My home")}</h1>
        <p className="mt-1 text-[13.5px] text-muted">{tr("Your own meter only. Your neighbours cannot see your readings, and you cannot see theirs.")}</p>
      </div>

      <div className="relative">
        <Async q={home} what={tr("your home")}>{(h) => (
          <>
            <HomeScene kw={h.now?.kw ?? null} pv={h.equipment.has_pv} battery={h.equipment.has_battery} height={400} />
            <div className="absolute left-4 top-4 rounded-xl border border-line bg-white/95 px-4 py-3 shadow-card backdrop-blur">
              <p className="text-[10.5px] font-semibold uppercase tracking-[0.1em] text-muted">{tr("Your home now")}</p>
              <p className="num mt-0.5 text-[28px] font-semibold leading-none">{h.now ? `${h.now.kw.toFixed(2)} kW` : "n/a"}</p>
              <p className="mt-1.5 text-[12.5px] font-medium text-warn">{msgs.data ? (fresh ? tr("{n} new alert(s) to read", { n: fresh }) : tr("No new message")) : ""}</p>
              {!h.now && <p className="mt-1 text-[12px] text-muted">{tr("No live reading yet.")}</p>}
            </div>
            <div className="absolute bottom-4 left-4 flex gap-2">
              {h.equipment.has_pv && <Chip tone="info">{tr("Solar roof")}</Chip>}
              {h.equipment.has_battery && <Chip tone="ok">{tr("Battery")}</Chip>}
            </div>
          </>
        )}</Async>
      </div>

      <Card>
        <CardHead title={tr("Alerts on my home")} note={<span className="num">{tr("{n} to read", { n: fresh })}</span>} right={<Link href="/customer/messages/" className="font-medium text-brand hover:underline">{tr("All alerts")}</Link>} />
        <Async q={msgs} what={tr("your messages")}>{() => m.length ? (
          <ul>
            {m.slice(0, 6).map((x) => (
              <li key={x.id}>
                <Link href={`/customer/message/?id=${encodeURIComponent(x.id)}`} className="flex items-start justify-between gap-4 border-b border-l-[3px] border-b-line border-l-warn-bar px-5 py-3.5 last:border-b-0 hover:bg-brand-soft/40">
                  <span><b className="block text-[14.5px]">{tr(x.title)}</b><span className="mt-0.5 block text-[13.5px] text-muted">{tr(x.what_happened)}</span>{x.status === "open" && !x.reply && <Chip tone="warn" className="mt-2">{tr("your answer is welcome")}</Chip>}</span>
                  <span className="num shrink-0 text-[12px] text-muted">{ago(x.at) || tr("just now")}</span>
                </Link>
              </li>
            ))}
          </ul>
        ) : <p className="p-5 text-[13.5px] text-muted">{tr("No message. When the agent finds something on your home it writes to you here, in plain words.")}</p>}</Async>
      </Card>

      <Async q={home} what={tr("your figures")}>{(h) => {
        const ep = h.evening_peak, v = h.supply_voltage;
        return (
          <>
            <div className="grid grid-cols-4 gap-4">
              <Kpi label={tr("Last 24 hours")} value={h.kwh_24h == null ? "n/a" : `${f(h.kwh_24h)} kWh`} sub={h.export_kwh_24h ? tr("{n} kWh sent back to the grid", { n: f(h.export_kwh_24h) }) : tr("taken from the grid")} />
              <Kpi label={tr("Highest draw")} value={h.highest_draw ? `${f(h.highest_draw.kw, 2)} kW` : "n/a"} sub={h.highest_draw ? tr("at {t}", { t: hhmm(h.highest_draw.at) }) : undefined} />
              <Kpi label={tr("In the evening peak")} value={ep?.share == null ? "n/a" : `${f(ep.share * 100, 0)} %`} sub={ep ? tr("of your energy, {a}:00 to {b}:00", { a: ep.from_h, b: ep.to_h }) : undefined} />
              <Kpi label={tr("Supply voltage")} value={v ? `${f(v.now_v, 0)} V` : "n/a"} tone={v && !v.within_band ? "warn" : undefined} sub={v ? tr(v.within_band ? "within {a} to {b} V" : "outside {a} to {b} V", { a: v.band[0], b: v.band[1] }) : undefined} />
            </div>
            {h.solar && <SolarValue s={h.solar} />}
            <Card>
              <CardHead title={tr("For your bill and for the neighbourhood")} note={tr("Computed from your own readings, nothing else.")} />
              <div className="grid grid-cols-2 gap-3 p-5">
                {h.advice.map((a) => <div key={a.kind} className="rounded-lg bg-slate-50 px-4 py-3.5"><p className="text-[14px] leading-relaxed">{tr(a.text)}</p></div>)}
                {!h.advice.length && <p className="text-[13.5px] text-muted">{tr("Nothing to suggest right now: your use looks balanced.")}</p>}
              </div>
            </Card>
          </>
        );
      }}</Async>
      <Consumption />
      <ConsentCard />
    </div>
  );
}
