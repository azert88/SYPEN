"use client";
import { useSearchParams } from "next/navigation";
import { Suspense, useMemo } from "react";
import Link from "next/link";
import { CaseRow } from "@/components/CaseHistory";
import DecisionPanel from "@/components/DecisionPanel";
import { headline } from "@/lib/domain";
import { useMe } from "@/lib/session";
import type { Detail } from "@/lib/types";
import TimeChart from "@/components/TimeChart";
import { Async, Card, CardHead, Crumbs, Kpi, PageTitle, Unavailable } from "@/components/ui";
import { kw } from "@/lib/domain";
import { useGet, useReplay } from "@/lib/hooks";
import type { Incident, Series } from "@/lib/types";

/** The case of this house that waits for a person: decided on the house page too. */
function HouseDecision({ r }: { r: Incident }) {
  const me = useMe();
  const d = useGet<Detail>(`/v1/platform/incidents/${encodeURIComponent(r.investigation_id)}`, { refetchMs: 10000 });
  return (
    <div>
      <p className="mb-2 text-[13px] text-muted">Latest case on this house: <b className="text-ink">{headline(r)}</b> · <Link className="text-brand hover:underline" href={`/steg/case/?id=${encodeURIComponent(r.investigation_id)}`}>open the full case</Link></p>
      <Async q={d} what="the case">{(det) => <DecisionPanel id={r.investigation_id} det={det} canDecide={["operator", "ops", "admin"].includes(me?.role ?? "")} />}</Async>
    </div>
  );
}
import { ago, houseName } from "@/lib/words";
import { Chip } from "@/components/ui";

const CONSENT: Record<string, [string, "ok" | "warn" | undefined]> = {
  granted: ["Customer authorised STEG to view this consumption", "ok"], refused: ["Customer refused: consumption hidden", "warn"],
  unanswered: ["Customer has not answered the authorisation yet", undefined] };

function House() {
  const h = useSearchParams().get("h") ?? "";
  const s = useGet<Series>(h ? `/v1/platform/houses/${encodeURIComponent(h)}/series?hours=48` : null, { refetchMs: 20000 });
  const inc = useGet<Incident[]>("/v1/platform/incidents", { refetchMs: 15000 });
  const consent = useGet<{ status: string; at: string | null }>(h ? `/v1/platform/houses/${encodeURIComponent(h)}/consent` : null, { refetchMs: 30000 });
  const rep = useReplay();
  const mine = useMemo(() => (inc.data ?? []).filter((r) => r.node === h || r.nodes?.includes(h)), [inc.data, h]);
  // the case a person should look at first: one waiting for approval, else the newest decided one without a recorded cause
  const toDecide = useMemo(() => mine.find((r) => r.state === "awaiting_approval")
    ?? mine.find((r) => r.state === "closed" && r.proposal_status && !r.cause_recorded), [mine]);
  const d = s.data;
  const power = (d?.main_kw ?? []).length ? { label: "Main meter", values: d!.main_kw, color: "#1d5fd1", fill: true } : null;
  const mainLines = useMemo(() => (d ? [{ label: "Main meter", values: d.main_kw, color: "#1d5fd1", fill: true },
    ...(d.check_kw ? [{ label: "Check meter", values: d.check_kw, color: "#0b2547", dash: [5, 4] }] : [])] : []), [d]);
  const vLines = useMemo(() => (d ? [{ label: "Voltage", values: d.voltage_v, color: "#1d5fd1" }] : []), [d]);
  const pLines = useMemo(() => (d?.phases ? [{ label: "L1", values: d.phases.L1, color: "#1d5fd1" }, { label: "L2", values: d.phases.L2, color: "#16a34a" }, { label: "L3", values: d.phases.L3, color: "#f79009" }] : []), [d]);
  const now = rep.data?.summary?.power_kw?.[h];

  if (!h) return <Unavailable reason="No house was chosen: open one from the live neighbourhood." />;
  return (
    <>
      <Crumbs items={[{ href: "/steg/", label: "Live neighbourhood" }, { label: houseName(h) }]} />
      <PageTitle title={houseName(h)} sub="The meter's own readings, with the check meter when the house has one. Past cases below show what was done and what a person proved."
        right={<div className="grid w-[420px] grid-cols-2 gap-3"><Kpi label="Power now" value={now == null ? "n/a" : kw(now)} sub={now == null ? "no live reading" : "live feeder step"} />
          <Kpi label="Cases on this house" value={inc.data ? mine.length : "n/a"} tone={mine.some((r) => r.state === "awaiting_approval") ? "warn" : undefined} /></div>} />
      <div className="space-y-5">
        {consent.data && <p className="flex items-center gap-2 text-[13px]"><Chip tone={CONSENT[consent.data.status]?.[1]}>{CONSENT[consent.data.status]?.[0] ?? consent.data.status}</Chip>{consent.data.at && <span className="text-muted">answered {ago(consent.data.at) || "just now"}</span>}</p>}
        {toDecide && <HouseDecision r={toDecide} />}
        <Card>
          <CardHead title="Consumption" note={power ? "last 48 h" : ""} right={<span>kW</span>} />
          <div className="p-4"><Async q={s} what="the house readings">{() => <TimeChart t={d!.t} lines={mainLines} unit="kW" height={230} />}</Async></div>
          {d && !d.check_kw && <p className="border-t border-line px-5 py-2.5 text-[12.5px] text-muted">This house has no check meter: only the main meter is drawn.</p>}
        </Card>
        <div className="grid grid-cols-2 gap-5">
          <Card>
            <CardHead title="Supply voltage" note="230 V ± 10 % is the allowed band." right={<span>V</span>} />
            <div className="p-4"><Async q={s} what="the voltage">{() => <TimeChart t={d!.t} lines={vLines} unit="V" decimals={1} height={200} band={d!.band} />}</Async></div>
          </Card>
          <Card>
            <CardHead title="Phases" note="Power drawn on each phase." right={<span>kW</span>} />
            <div className="p-4"><Async q={s} what="the phases">{() => d!.phases ? <TimeChart t={d!.t} lines={pLines} unit="kW" height={200} /> : <Unavailable what="phases" reason="This meter reports one total, not each phase." />}</Async></div>
          </Card>
        </div>
        <Card>
          <CardHead title="Anomaly history" note={`${mine.length} case${mine.length === 1 ? "" : "s"} on this house`} />
          <Async q={inc} what="the cases">{() => mine.length
            ? <ul>{mine.slice(0, 12).map((r) => <CaseRow key={r.investigation_id} r={r} />)}</ul>
            : <p className="p-5 text-[13px] text-muted">No case has been opened on this house.</p>}</Async>
        </Card>
      </div>
    </>
  );
}

export default function HousePage() { return <Suspense><House /></Suspense>; }
