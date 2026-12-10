"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useMemo, useState } from "react";
import { KindChip } from "@/components/Alerts";
import { Async, Card, Chip, PageTitle, cx } from "@/components/ui";
import { familyOf, headline, phaseOf, PHASE_TEXT, resultOf, urgency, URGENCY, who, type Result } from "@/lib/domain";
import { useGet } from "@/lib/hooks";
import type { Incident } from "@/lib/types";
import { actionName, ago, houseName, modelCheckText, pct } from "@/lib/words";

// the cause families, for filtering only (agent/contracts HYPOTHESIS_FAMILY)
const ASSET = new Set(["pv_underperformance", "battery_charge_failure", "battery_discharge_failure"]);
const BENIGN = new Set(["benign_new_load", "benign_pv_ramp"]);
const MANIP = new Set(["falsified_reporting", "delay_or_replay"]);
type Filter = "all" | Result | "manip" | "equipment" | "benign";
const FILTERS: [Filter, string][] = [["all", "All kinds"], ["real", "Real grid event"], ["data", "Data problem"], ["manip", "Readings to verify on site"], ["check", "Handed to a technician"], ["pending", "Investigating"], ["equipment", "Home equipment"], ["benign", "Normal life"]];

function matches(r: Incident, f: Filter): boolean {
  const lead = r.causes?.supported ?? [];
  const has = (s: Set<string>) => lead.some((c) => s.has(c.split(":")[0]));
  if (f === "all") return true;
  if (f === "manip") return has(MANIP);
  if (f === "equipment") return r.audience === "customer" || has(ASSET);
  if (f === "benign") return has(BENIGN);
  return resultOf(r) === f && !has(MANIP);
}

const TONE = ["bg-danger", "bg-warn-bar", "bg-info", "bg-ok"];

export default function CasesPage() {
  const q = useGet<Incident[]>("/v1/platform/incidents", { refetchMs: 10000 });
  const router = useRouter();
  const [f, setF] = useState<Filter>("all");
  const [openOnly, setOpenOnly] = useState(true);
  const [text, setText] = useState("");
  const rows = useMemo(() => (q.data ?? [])
    .filter((r) => phaseOf(r) !== "superseded" && (!openOnly || urgency(r) < 3) && matches(r, f)
      && (!text || `${r.node} ${headline(r)} ${houseName(r.node ?? "")}`.toLowerCase().includes(text.toLowerCase())))
    .sort((a, b) => urgency(a) - urgency(b) || (b.updated_at > a.updated_at ? 1 : -1)), [q.data, f, openOnly, text]);

  return (
    <>
      <PageTitle title="Cases" sub="Every case the agent opened, home equipment included. The live alert column shows only what STEG acts on." />
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <div role="group" aria-label="Kind of case" className="flex flex-wrap gap-2">
          {FILTERS.map(([k, label]) => (
            <button key={k} aria-pressed={f === k} onClick={() => setF(k)}
              className={cx("rounded-lg border px-3 py-1.5 text-[13px] font-medium transition-colors", f === k ? "border-brand bg-brand text-white" : "border-line bg-white text-ink hover:bg-slate-50")}>{label}</button>
          ))}
        </div>
        <label className="ml-2 flex items-center gap-2 text-[13px]"><input type="checkbox" checked={openOnly} onChange={(e) => setOpenOnly(e.target.checked)} className="h-4 w-4 accent-brand" />open only</label>
        <label className="ml-auto"><span className="sr-only">Search a house or a cause</span>
          <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Search a house or a cause" className="w-64 rounded-lg border border-line bg-white px-3 py-2 text-[13px] outline-none focus:border-brand" /></label>
      </div>
      <Card>
        <div className="border-b border-line px-5 py-3.5 text-[13px] text-muted"><span className="num">{rows.length}</span> case{rows.length === 1 ? "" : "s"}</div>
        <Async q={q} what="the cases">{() => (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[13.5px]">
              <thead>
                <tr className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">
                  {["Urgency", "House", "What", "Kind", "Confidence", "Actions", "State", "Opened"].map((h) => <th key={h} scope="col" className="border-b border-line px-4 py-3 first:pl-5 last:pr-5">{h}</th>)}
                </tr>
              </thead>
              <tbody>
                {rows.slice(0, 200).map((r) => (
                  <tr key={r.investigation_id} className="cursor-pointer border-b border-line last:border-0 hover:bg-brand-soft/40"
                    // the whole row opens the case, like a house on the map; the headline link stays for the keyboard
                    onClick={(e) => { if (!(e.target as HTMLElement).closest("a")) router.push(`/steg/case/?id=${encodeURIComponent(r.investigation_id)}`); }}>
                    <td className="whitespace-nowrap py-3 pl-5 pr-4"><span className="flex items-center gap-2"><span aria-hidden className={cx("h-2 w-2 rounded-full", TONE[urgency(r)])} />{URGENCY[urgency(r)].name === "Being checked" ? "Being checked" : URGENCY[urgency(r)].name.replace(/s$/, "")}</span></td>
                    <td className="whitespace-nowrap px-4 py-3 font-medium">{who(r)}</td>
                    <td className="px-4 py-3"><Link className="hover:text-brand hover:underline" href={`/steg/case/?id=${encodeURIComponent(r.investigation_id)}`}>{headline(r)}</Link></td>
                    <td className="px-4 py-3"><KindChip kind={familyOf(r)} /></td>
                    <td className="num whitespace-nowrap px-4 py-3">{r.confidence == null ? "n/a" : pct(r.confidence)}
                      {r.model_check && (() => { const m = modelCheckText(r.model_check); return m && <span className="mt-1 block" title={m.long}><Chip tone={m.tone}>{m.short}</Chip></span>; })()}</td>
                    <td className="px-4 py-3 text-muted">{r.actions.slice(0, 2).map(actionName).join(", ") || "none"}</td>
                    <td className="px-4 py-3"><Chip tone={phaseOf(r) === "person" ? "warn" : phaseOf(r) === "closed" ? "ok" : "brand"}>{PHASE_TEXT[phaseOf(r)]}</Chip></td>
                    <td className="num whitespace-nowrap py-3 pl-4 pr-5 text-muted">{ago(r.updated_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {!rows.length && <p className="p-6 text-[13px] text-muted">No case matches.</p>}
          </div>
        )}</Async>
      </Card>
    </>
  );
}
