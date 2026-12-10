"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import AlertsColumn, { openForSteg } from "@/components/Alerts";
import LiveInvestigation from "@/components/LiveInvestigation";
import ScenarioPicker from "@/components/ScenarioPicker";
import { DataEntering, StreamHeat } from "@/components/StreamPanels";
import TimeChart from "@/components/TimeChart";
import { Async, Card, Kpi, PageTitle, Unavailable } from "@/components/ui";
import { AlertIcon } from "@/components/Icons";
import { dataClock, familyOf, headline, urgency, who } from "@/lib/domain";
import { useGet, useReducedMotion, useReplay } from "@/lib/hooks";
import type { Feeder, Incident, TrafoSeries } from "@/lib/types";
import { why } from "@/lib/api";
import type { HouseInfo, Level } from "@/scene/LiveScene";
import { FEEDER_GOV, type Gov } from "@/lib/geo";
import dynamic from "next/dynamic";

// the three.js scene is client-only and loads on its own
const Scene = dynamic(() => import("@/scene/LiveScene"), { ssr: false, loading: () => <div className="h-[600px] animate-pulse rounded-xl bg-slate-100" /> });

export default function LivePage() {
  const router = useRouter();
  const inc = useGet<Incident[]>("/v1/platform/incidents", { refetchMs: 8000 });
  const feeder = useGet<Feeder>("/v1/platform/feeder", { refetchMs: 60000 });
  const rep = useReplay();
  const trafo = useGet<TrafoSeries>("/v1/platform/transformer/series?hours=48", { refetchMs: 15000 });
  const [level, setLevel] = useState<Level>("tunisia");
  const [selected, setSelected] = useState<string | null>(null);
  // the region the operator works on: always Tunis (FDR-1, the live feeder) when the page opens
  const [region, setRegion] = useState<Gov>(FEEDER_GOV);
  const live = region.name === FEEDER_GOV.name;

  // on opening the map starts on Tunisia and flies by itself to the neighbourhood (a jump when motion is reduced); the
  // first thing the operator does with the map stops it
  const reduced = useReducedMotion();
  const [ready, setReady] = useState(false);
  const intro = useRef<ReturnType<typeof setTimeout>[]>([]);
  const stopIntro = useCallback(() => { intro.current.forEach(clearTimeout); intro.current = []; }, []);
  useEffect(() => {
    if (!ready) return;
    intro.current = reduced ? [setTimeout(() => setLevel("neighbourhood"), 0)]
      : [setTimeout(() => setLevel("region"), 1100), setTimeout(() => setLevel("neighbourhood"), 2500)];
    return stopIntro;
  }, [ready, reduced, stopIntro]);
  const userLevel = useCallback((l: Level) => { stopIntro(); setLevel(l); }, [stopIntro]);

  // this screen follows the current stream run only: a restarted scenario would otherwise list the same planted event
  // once per run. Earlier runs' cases stay on the Cases page.
  const run = rep.data?.run;
  const rows = useMemo(() => (inc.data && run ? inc.data.filter((r) => r.incident_id.includes(`run-${run}-`)) : inc.data), [inc.data, run]);
  const earlier = (inc.data?.length ?? 0) - (rows?.length ?? 0);
  const open = useMemo(() => (rows ? openForSteg(rows) : []), [rows]);
  const power = rep.data?.summary?.power_kw;
  // a house is coloured by its latest OPEN case only: closed and replaced cases are not in `open`, and an older open
  // case of the same house does not keep it red once a newer one exists
  const info = useMemo(() => {
    const latest: Record<string, Incident> = {};
    for (const r of open) {
      for (const n of r.node ? [r.node] : r.nodes ?? []) {       // the case's own house, not every house that alarmed with it
        if (!latest[n] || (r.start ?? r.updated_at) > (latest[n].start ?? latest[n].updated_at)) latest[n] = r;
      }
    }
    return Object.fromEntries(Object.entries(latest).map(([n, r]) => [n, { status: urgency(r) === 0 ? "red" : "amber", caseText: headline(r) } as HouseInfo]));
  }, [open]);

  const houses = feeder.data?.houses.length ?? 0;
  const flagged = Object.keys(info).length;
  const emergencies = open.filter((r) => urgency(r) === 0).length;
  const dataProblems = open.filter((r) => familyOf(r) === "data").length;
  const demand = power ? Object.values(power).reduce((a, b) => a + b, 0) : null;

  const tl = trafo.data;
  // the dataset's own wall clock on the axis, as on the stream panels
  const tt = useMemo(() => (tl ? tl.t.map((x) => (typeof x === "string" ? new Date(x.slice(0, 19)).getTime() / 1000 : x)) : []), [tl]);
  const lines = useMemo(() => (tl?.loading_pct ? [{ label: "Loading", values: tl.loading_pct, color: "#1d5fd1", fill: true }] : []), [tl]);
  const vlines = useMemo(() => (tl?.voltage_v ? [{ label: "Voltage", values: tl.voltage_v, color: "#0b2547" }] : []), [tl]);
  const lastOf = (v: (number | null)[] | null | undefined) => v?.findLast((x) => x != null) ?? null;
  const lastAt = tl ? dataClock(String(tl.t.at(-1) ?? "")) : "";
  const loadNow = lastOf(tl?.loading_pct), voltNow = lastOf(tl?.voltage_v);
  const big = (v: number | null, unit: string) => <span className="num text-[22px] font-semibold leading-none text-ink">{v == null ? (trafo.isPending ? "…" : "no reading") : `${v.toFixed(unit === "%" ? 0 : 1)} ${unit}`}</span>;

  return (
    <>
      <PageTitle title="Live neighbourhood"
        sub={live ? <>{FEEDER_GOV.name} · feeder FDR-1 · {feeder.data ? `${houses} houses` : "houses unknown"} · one MV/LV transformer. Hover a house for its status, click it to open it.</>
          : <>{region.name} · no live data in this demo. The figures, cases and charts on this page stay those of {FEEDER_GOV.name}, feeder FDR-1. <button type="button" className="font-medium text-brand hover:underline" onClick={() => { setSelected(null); setRegion(FEEDER_GOV); userLevel("neighbourhood"); }}>Back to {FEEDER_GOV.name}</button></>}
        right={
          <div className="grid w-full max-w-[720px] grid-cols-4 gap-3">
            <Kpi label="Emergencies" value={inc.data ? emergencies : "n/a"} tone={emergencies ? "danger" : "ok"} icon={emergencies ? <AlertIcon /> : undefined} alarm={emergencies > 0} />
            <Kpi label="Data problems" value={inc.data ? dataProblems : "n/a"} tone={dataProblems ? "warn" : "ok"} icon={dataProblems ? <AlertIcon /> : undefined} />
            <Kpi label="Houses normal" value={feeder.data && inc.data ? `${Math.max(0, houses - flagged)}/${houses}` : "n/a"} tone="ok" />
            <Kpi label="Feeder demand" value={demand == null ? "n/a" : `${demand.toFixed(1)} kW`} sub={demand == null ? "no live readings" : undefined} />
          </div>
        } />

      <div className="grid grid-cols-[minmax(0,1fr)_380px] items-start gap-5">
        <Scene feeder={feeder.data ?? null} feederError={feeder.isError ? why(feeder.error) : feeder.data?.source?.startsWith("unavailable") ? feeder.data.source : null}
          power={power ?? {}} info={info} level={level} onLevel={userLevel} onReady={() => setReady(true)} selected={selected} onSelect={setSelected}
          onOpen={(h) => router.push(`/steg/house/?h=${encodeURIComponent(h)}`)} height={600}
          region={region} onRegion={(g) => { stopIntro(); setRegion(g); }} />
        <div className="flex h-[600px] flex-col">
          <AlertsColumn rows={rows} handled={inc.data} error={inc.error} loading={inc.isPending} className="min-h-0 flex-1" />
          {earlier > 0 && <p className="mt-2 text-[12px] text-muted">Open alerts: this stream run. Recently handled: the latest from every run. All cases are on the <Link className="text-brand hover:underline" href="/steg/cases/">Cases</Link> page.</p>}
        </div>
      </div>

      <ScenarioPicker />
      <LiveInvestigation rows={rows} />
      <StreamHeat q={rep} />
      <DataEntering q={rep} />

      <div className="mt-5 grid grid-cols-2 gap-5">
        <Card>
          <div className="p-5">
            <div className="flex items-start justify-between gap-4"><h2 className="text-[15px] font-semibold tracking-tight">Transformer loading</h2>{big(loadNow, "%")}</div>
            <p className="mt-1 text-[12.5px] text-muted">Share of the transformer&rsquo;s rating in use{tl?.rating_kva ? ` (${tl.rating_kva} kVA)` : ""}. Above 100 % it overheats; that zone is shaded. Last 48 hours of the transformer meter.</p>
            {lastAt && <p className="mt-1 text-[12px] text-muted">last point <b className="num text-ink">{lastAt}</b></p>}
          </div>
          <div className="px-4 pb-4"><Async q={trafo} what="the transformer series">{() => tl!.loading_pct
            ? <TimeChart t={tt} lines={lines} unit="%" decimals={1} height={210} shade={[{ from: 100, to: 1e9, color: "rgba(217,45,32,0.09)" }]} include={[0, 120]} now="now" />
            : <Unavailable what="the transformer loading" reason={tl!.missing?.loading ?? "the store holds no loading series"} />}</Async></div>
        </Card>
        <Card>
          <div className="p-5">
            <div className="flex items-start justify-between gap-4"><h2 className="text-[15px] font-semibold tracking-tight">Transformer voltage</h2>{big(voltNow, "V")}</div>
            <p className="mt-1 text-[12.5px] text-muted">Low-voltage side. The allowed band is 230 V &plusmn; 10 % (EN 50160){tl?.band ? `, ${tl.band[0]} to ${tl.band[1]} V` : ""}, shaded. Last 48 hours of the transformer meter.</p>
            {lastAt && <p className="mt-1 text-[12px] text-muted">last point <b className="num text-ink">{lastAt}</b></p>}
          </div>
          <div className="px-4 pb-4"><Async q={trafo} what="the transformer series">{() => tl!.voltage_v
            ? <TimeChart t={tt} lines={vlines} unit="V" decimals={1} height={210} shade={tl!.band ? [{ from: tl!.band[0], to: tl!.band[1], color: "rgba(6,118,71,0.09)" }] : undefined}
                include={tl!.band ? [tl!.band[0] - 4, tl!.band[1] + 4] : undefined} now="now" />
            : <Unavailable what="the transformer voltage" reason={tl!.missing?.voltage ?? "the store holds no voltage series"} />}</Async></div>
        </Card>
      </div>
      <p className="mt-3 text-[12px] text-muted">{open[0] ? `Most urgent now: ${who(open[0])}, ${headline(open[0]).toLowerCase()}.` : ""}</p>
    </>
  );
}
