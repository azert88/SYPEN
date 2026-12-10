"use client";
import { Async, Card, CardHead, Chip, Kpi, PageTitle, Unavailable } from "@/components/ui";
import { useGet } from "@/lib/hooks";
import { cap, pct } from "@/lib/words";

type PerType = Record<string, { precision: number; recall: number; f1: number; events?: number; events_found?: number } | string>;
type Detector = {
  model?: string; houses?: number; blocks?: number[]; macro_f1?: number; macro_f1_all_types?: number; per_type?: PerType; note?: string;
  detect?: { precision: number; recall: number; f1: number }; false_alarms_per_house_day?: number; event_recall_macro?: number;
  hard_negatives?: { windows: number; alarmed: number; alarmed_share: number };
};
type Results = {
  available: boolean; why?: string; detector?: Detector | null; detector_merged?: Detector | null; summary?: { phase1?: Record<string, number>; agent?: Record<string, number>; events?: number };
  running?: { tokens_p50?: number; calls_p50?: number; free_tier_investigations_per_day?: number } | null;
};
type Score = {
  cases: number; closed_by_agent: number; to_a_person?: { total: number }; model?: { tested: number; confirmed: number; contradicted: number };
  inspections?: { confirmed: number; contradicted: number; pending: number }; seconds_to_decision?: { median: number | null };
  value_delivered?: { units: Record<string, number>; other_units_counted: Record<string, number>; computed: number; not_computable: number; cases_valued: number;
    actions: Record<string, number>; note: string };
  evaluation?: { correct: number; wrong: number; unknown: number; closed_by_agent: number } | null; evaluation_why?: string | null;
};

const f3 = (x?: number) => (x == null ? "n/a" : x.toFixed(3));
const UNIT_LABEL: Record<string, string> = { customer_minutes: "Customer-minutes", kWh: "Energy, kWh", TND: "Dinars, TND", truck_rolls_avoided: "Truck rolls avoided" };

function Bar({ label, v, max = 1, tone = "bg-brand", right }: { label: string; v: number | null; max?: number; tone?: string; right?: string }) {
  return (
    <li className="grid grid-cols-[210px_1fr_64px] items-center gap-3 text-[13px]">
      <span className="truncate" title={label}>{cap(label.replaceAll("_", " "))}</span>
      <span className="h-2.5 rounded-full bg-slate-100"><span className={`block h-2.5 rounded-full ${tone}`} style={{ width: `${Math.max(0, Math.min(1, (v ?? 0) / max)) * 100}%` }} /></span>
      <span className="num text-right text-muted">{right ?? (v == null ? "n/a" : v.toFixed(2))}</span>
    </li>
  );
}

// the class is `sensor_fault` in the code and the results files; people read "meter fault"
const typeName = (k: string) => (k === "sensor_fault" ? "meter fault" : k);

function Value({ s }: { s: Score }) {
  const v = s.value_delivered;
  if (!v) return <div className="p-5"><Unavailable what="the value delivered" reason="the scorecard has no value block yet." /></div>;
  const approved = v.actions.approved ?? 0;
  return (
    <>
      <div className="grid grid-cols-4 gap-3 p-5">
        {Object.entries(v.units).map(([u, x]) => <Kpi key={u} label={UNIT_LABEL[u] ?? u} value={x.toLocaleString("en-GB", { maximumFractionDigits: 1 })} sub="at stake in what was approved" />)}
      </div>
      <p className="border-t border-line px-5 py-3 text-[13px] text-muted">
        <b className="text-ink">{approved}</b> action{approved === 1 ? "" : "s"} approved, <b className="text-ink">{v.actions.rejected ?? 0}</b> rejected, <b className="text-ink">{v.actions.overridden ?? 0}</b> overridden. {v.computed} value{v.computed === 1 ? "" : "s"} computed from evidence,{" "}
        {v.not_computable} not computable (never replaced by a number). {v.note}.
      </p>
    </>
  );
}

export default function ResultsPage() {
  const res = useGet<Results>("/v1/platform/results");
  const sc = useGet<Score>("/v1/platform/scorecard", { refetchMs: 15000 });
  return (
    <>
      <PageTitle title="Results, measured" sub="What the detector and the agent did on data with known answers, and what this platform has delivered since it started. Simulated feeder, injected anomalies: not field results." />
      <div className="space-y-5">
        <Card>
          <CardHead title="Value delivered" note="from the agent's own value computations and the decisions people took" />
          <Async q={sc} what="the scorecard">{(s) => <Value s={s} />}</Async>
        </Card>

        <div className="grid grid-cols-2 gap-5">
          <Card>
            <CardHead title="Live scorecard" note="since the platform started" />
            <Async q={sc} what="the scorecard">{(s) => (
              <dl className="divide-y divide-line px-5 text-[13.5px]">
                {([
                  ["Cases", s.cases], ["Handled by the agent alone", s.closed_by_agent], ["Sent to a person", s.to_a_person?.total ?? 0],
                  ["The model's suspect, tested", s.model ? `${s.model.confirmed} confirmed, ${s.model.contradicted} contradicted` : "n/a"],
                  ["Inspections (simulated)", s.inspections ? `${s.inspections.confirmed} found a cause the agent kept, ${s.inspections.contradicted} did not, ${s.inspections.pending} on the way` : "n/a"],
                  ["Median time to a decision", s.seconds_to_decision?.median == null ? "none yet" : `${Math.round(s.seconds_to_decision.median)} s`],
                  ["The agent's closures, checked after the fact", s.evaluation ? `${s.evaluation.correct} right, ${s.evaluation.wrong} wrong, ${s.evaluation.unknown} unknown` : (s.evaluation_why ?? "n/a")],
                ] as [string, string | number][]).map(([k, v]) => <div key={k} className="grid grid-cols-[1fr_1.2fr] gap-4 py-2.5"><dt className="text-muted">{k}</dt><dd className="num">{v}</dd></div>)}
              </dl>
            )}</Async>
          </Card>
          <Card>
            <CardHead title="What the trust layer adds" note="same verdicts, two ways of acting" />
            <Async q={res} what="the agent evaluation">{(r) => {
              const p1 = r.summary?.phase1, ag = r.summary?.agent;
              if (!r.available || !p1 || !ag) return <div className="p-5"><Unavailable what="the agent evaluation" reason={r.why ?? "no evaluation file on the service"} /></div>;
              const rows: [string, number | undefined, number | undefined][] = [["Real events or false alarms “repaired”", p1.wrong_repairs, ag.wrong_repairs], ["The true cause wrongly ruled out", p1.true_cause_ruled_out, ag.true_cause_ruled_out]];
              return (
                <div className="p-5 text-[13.5px]">
                  <table className="w-full"><thead><tr className="text-left text-[11px] uppercase tracking-wider text-muted"><th className="pb-2 font-semibold"> </th><th className="pb-2 font-semibold">Rule alone</th><th className="pb-2 font-semibold">Agent and policy</th></tr></thead>
                    <tbody>{rows.map(([k, a, b]) => <tr key={k} className="border-t border-line"><th scope="row" className="py-2.5 pr-3 text-left font-normal">{k}</th><td className="num">{a ?? "n/a"}</td><td className="num font-semibold text-ok">{b ?? "n/a"}</td></tr>)}</tbody></table>
                  <p className="mt-3 text-[12.5px] text-muted">The true cause stays open in {pct(ag.true_family_kept)} of events and is backed by evidence in {pct(ag.true_cause_supported)}. Measured on {r.summary?.events ?? "n/a"} events.</p>
                </div>
              );
            }}</Async>
          </Card>
        </div>

        <Card>
          <CardHead title="The detector, by anomaly type" note="step precision, recall and F1" />
          <Async q={res} what="the detector results">{(r) => {
            const d = r.detector_merged ?? r.detector;     // the 11 types the platform reports
            if (!d?.per_type) return <div className="p-5"><Unavailable what="the detector results" reason="no measurement file is configured on the service." /></div>;
            const rows = Object.entries(d.per_type).filter((e): e is [string, Exclude<PerType[string], string>] => typeof e[1] !== "string");
            return (
              <div className="grid grid-cols-[1.3fr_1fr] gap-8 p-5">
                <ul className="space-y-2.5">{rows.sort((a, b) => b[1].f1 - a[1].f1).map(([k, v]) => <Bar key={k} label={typeName(k)} v={v.f1} tone={v.f1 > 0.8 ? "bg-ok" : v.f1 > 0.5 ? "bg-brand" : "bg-warn-bar"} />)}</ul>
                <div className="space-y-3 text-[13.5px]">
                  <p>On <b>{d.houses}</b> houses and test blocks <b>{d.blocks?.join(", ")}</b>, an alarm is a real anomaly <b>{pct(d.detect?.precision)}</b> of the time and one is raised on <b>{pct(d.detect?.recall)}</b> of anomalous steps.</p>
                  {d.hard_negatives && <p className="text-muted">Of <b className="text-ink">{d.hard_negatives.windows}</b> normal events built to fool a detector (a cloud, a holiday), it alarmed on {d.hard_negatives.alarmed} ({pct(d.hard_negatives.alarmed_share)}). Each reaches the agent, which checks it against the physics before anything happens.</p>}
                  <Chip tone="neutral">false alarms per house and day: {d.false_alarms_per_house_day?.toFixed(2) ?? "n/a"}</Chip>
                </div>
              </div>
            );
          }}</Async>
        </Card>
      </div>
    </>
  );
}
