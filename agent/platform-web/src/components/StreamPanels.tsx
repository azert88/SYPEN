"use client";
import type { UseQueryResult } from "@tanstack/react-query";
import { useMemo } from "react";
import TimeChart from "@/components/TimeChart";
import { Async, Card, Unavailable, cx } from "@/components/ui";
import { kindOf, MANIP_CAUSES, MANIP_TEXT, type Kind } from "@/lib/domain";
import type { Replay, Step } from "@/lib/types";
import { cap, causeName, houseShort, LABELS } from "@/lib/words";

type Cell = Kind | "normal" | "manip";
const CELL: Record<Cell, string> = { normal: "bg-[#bfe0cf]", data: "bg-warn-bar", real: "bg-danger", unknown: "bg-[#7c5cc4]", manip: "bg-[#0e7c86]" };
const CELL_WORD: Record<Cell, string> = { normal: "normal", data: "data problem", real: "real grid event", unknown: "unsure", manip: MANIP_TEXT.title.toLowerCase() };

/** The detector's answer for one house at one step: normal, or the kind its label and probability give. */
const cellOf = (s: Step, h: string): Cell | null => {
  const x = s.scores?.[h];
  if (!x) return null;
  if (x.label === "normal") return "normal";
  const k = kindOf(x.label, x.p);
  // a "grid event" whose fault is falsified reporting is never drawn as a real grid event
  return k === "real" && x.fault && MANIP_CAUSES.has(x.fault.split(":")[0]) ? "manip" : k;
};
/** The dataset's own wall-clock time: the first 19 characters, never converted to the browser's zone. */
const wall = (iso: string) => new Date(iso.slice(0, 19));
const fmt = (iso: string) => wall(iso).toLocaleString("en-GB", { day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
const stamp = (iso: string) => wall(iso).toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
const hhmm = (iso: string) => iso.slice(11, 16);
const total = (s: Step) => Object.values(s.power_kw ?? {}).reduce((a, b) => a + b, 0);
const flagWord = (s: Step, h: string) => {
  const x = s.scores?.[h];
  return x?.fault ? cap(causeName(x.fault)) : x ? (LABELS[x.label] ?? x.label.replaceAll("_", " ")) : "";
};

function Waiting({ r }: { r: Replay }) {
  return <div className="p-5"><Unavailable what="the stream steps" reason={r.strip === undefined
    ? "the replay service does not report its recent steps"
    : r.state === "running" ? "the stream has not scored a step yet" : `the stream is ${r.state}: no step was scored`} /></div>;
}

export function StreamHeat({ q }: { q: UseQueryResult<Replay, Error> }) {
  return (
    <Card className="mt-5" aria-label="The stream is live">
      <Async q={q} what="the stream">{(r) => {
        const strip = r.strip ?? [];
        const houses = [...new Set(strip.flatMap((s) => [...Object.keys(s.scores ?? {}), ...Object.keys(s.power_kw ?? {})]))].sort();
        const live = r.state === "running";
        const cur = r.current;
        return (
          <>
            <header className="flex flex-wrap items-baseline gap-x-5 gap-y-1 px-5 py-4 text-[13px]">
              <h2 className="flex items-center gap-2 text-[15px] font-semibold"><span aria-hidden className={cx("h-2.5 w-2.5 rounded-full", live ? "animate-pulse bg-ok" : "bg-slate-300")} />{live ? "The stream is live" : `The stream is ${r.state}`}</h2>
              {r.position && <span className="text-muted">dataset clock <b className="num text-ink">{stamp(r.position)}</b></span>}
              {r.pace === "investigation" && <span className="text-muted">slowed down while the agent investigates</span>}
              {r.pace === "catching up" && <span className="text-muted">catching up</span>}
              {cur?.nodes?.length ? <span>investigating <b>{cur.nodes.map(houseShort).join(", ")}</b>{cur.types?.length ? ` · ${cur.types.map((x) => cap(x.replaceAll("_", " "))).join(", ")}` : ""}</span> : null}
            </header>
            {!strip.length ? <Waiting r={r} /> : (
              <div className="overflow-x-auto px-5 pb-5">
                <div role="img" aria-label={`Heat map of the last ${strip.length} steps for ${houses.length} houses: ${strip.at(-1)!.flagged.length ? `${strip.at(-1)!.flagged.map(houseShort).join(", ")} flagged now` : "none flagged now"}`}
                  className="inline-grid gap-x-[3px] gap-y-[3px]" style={{ gridTemplateColumns: `34px repeat(${strip.length}, 16px)` }}>
                  {houses.map((h) => (
                    <div key={h} className="contents">
                      <span className="num pr-1 text-[10.5px] leading-4 text-muted">{houseShort(h)}</span>
                      {strip.map((s) => {
                        const c = cellOf(s, h), flagged = s.flagged.includes(h), x = s.scores?.[h];
                        return <span key={s.time} title={`${houseShort(h)} · ${fmt(s.time)}${c ? ` · ${CELL_WORD[c]}${x?.p != null ? `, p ${x.p.toFixed(2)}` : ""}` : " · no answer"}`}
                          className={cx("h-4 rounded-[3px]", c ? CELL[c] : "bg-slate-100", flagged && "ring-2 ring-inset ring-ink")} />;
                      })}
                    </div>
                  ))}
                  <span />
                  {strip.map((s, i) => <span key={s.time} className="num text-[10px] text-muted">{i % 4 === 0 ? <span className="relative block w-0 whitespace-nowrap">{hhmm(s.time)}</span> : null}</span>)}
                </div>
                <ul className="mt-5 flex flex-wrap items-center gap-x-5 gap-y-1 text-[12px] text-muted" aria-label="Legend">
                  {(Object.keys(CELL) as Cell[]).map((k) => <li key={k} className="flex items-center gap-1.5"><span aria-hidden className={cx("h-3 w-3 rounded-[3px]", CELL[k])} />{CELL_WORD[k]}</li>)}
                  <li className="flex items-center gap-1.5"><span aria-hidden className="h-3 w-3 rounded-[3px] ring-2 ring-inset ring-ink" />flagged by the model</li>
                </ul>
              </div>
            )}
          </>
        );
      }}</Async>
    </Card>
  );
}

export function DataEntering({ q }: { q: UseQueryResult<Replay, Error> }) {
  const strip = q.data?.strip;
  const t = useMemo(() => (strip ?? []).map((s) => wall(s.time).getTime() / 1000), [strip]);
  const lines = useMemo(() => [{ label: "Feeder power", values: (strip ?? []).map(total), color: "#1d5fd1", fill: true }], [strip]);
  return (
    <Card className="mt-5" aria-label="Data entering the platform">
      <Async q={q} what="the stream">{(r) => {
        const s = r.strip ?? [];
        const last = s.at(-1);
        return (
          <div className="p-5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-[15px] font-semibold">Data entering the platform</h2>
              {last && <p className="text-[12.5px] text-muted">last reading <b className="num text-ink">{stamp(last.time)}</b> (dataset time){last.scored_at ? ` · received ${new Date(last.scored_at).toLocaleTimeString("en-GB")}` : ""}</p>}
            </div>
            <p className="mt-1 text-[12.5px] text-muted">One reading per meter every 15 minutes of the dataset. Each new step adds a point on the right of the chart and a line at the top of the list.</p>
            {!last ? <div className="mt-4"><Waiting r={r} /></div> : (
              <>
                <div className="mt-4 flex items-baseline justify-between"><h3 className="text-[13px] font-semibold">Feeder power, step by step</h3><p className="num text-[22px] font-semibold">{total(last).toFixed(1)} kW</p></div>
                <TimeChart t={t} lines={lines} unit="kW" decimals={1} height={200} now={`now ${hhmm(last.time)}`} include={[0, 0]} />
                <ul className="mt-4 grid grid-cols-[repeat(auto-fill,minmax(112px,1fr))] gap-2" aria-label="Each house now">
                  {Object.keys({ ...last.scores, ...last.power_kw }).sort().map((h) => {
                    const flagged = last.flagged.includes(h), x = last.scores?.[h], p = last.power_kw?.[h];
                    return (
                      <li key={h} className={cx("rounded-lg border px-3 py-2", flagged ? "border-warn-bar/60 bg-warn-soft" : "border-line bg-slate-50")}>
                        <p className="text-[11.5px] text-muted">{houseShort(h)}{flagged ? " · flagged" : ""}</p>
                        <p className="num text-[15px] font-semibold">{p == null ? "no reading" : `${p.toFixed(2)} kW`}</p>
                        <p className="num text-[11.5px] text-muted" title="the detector's probability for its answer">{x?.p == null ? "p: not scored" : `p ${x.p.toFixed(2)}`}</p>
                      </li>
                    );
                  })}
                </ul>
                <h3 className="mb-2 mt-5 text-[13px] font-semibold">Steps received</h3>
                <ol className="max-h-[260px] overflow-y-auto rounded-lg border border-line text-[13px]" aria-label="Steps received">
                  {[...s].reverse().map((x) => (
                    <li key={x.time} className="flex items-baseline gap-4 border-b border-line px-4 py-2 last:border-0">
                      <span className="num w-[150px] shrink-0 text-ink">{stamp(x.time)}</span>
                      <span className="w-[100px] shrink-0 text-muted">{Object.keys(x.power_kw ?? {}).length} meters read</span>
                      <span className="min-w-0 flex-1">{x.flagged.length ? x.flagged.map((h) => <span key={h} className="mr-3"><b className="text-warn">{houseShort(h)} flagged</b> <span className="text-muted">({flagWord(x, h)})</span></span>) : <span className="text-muted">none flagged</span>}</span>
                      <span className="num shrink-0 text-muted">{total(x).toFixed(1)} kW</span>
                    </li>
                  ))}
                </ol>
              </>
            )}
          </div>
        );
      }}</Async>
    </Card>
  );
}
