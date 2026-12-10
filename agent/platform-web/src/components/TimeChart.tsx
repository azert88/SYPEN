"use client";
import { useEffect, useRef } from "react";
import type uPlot from "uplot";

export type Line = { label: string; values: (number | null)[]; color: string; fill?: boolean; dash?: number[]; width?: number };
type Props = {
  t: (number | string)[]; lines: Line[]; unit: string; height?: number; band?: [number, number] | null;
  yRange?: [number, number]; decimals?: number; markers?: { at: number | string; label: string }[];
  /** coloured horizontal bands (e.g. the overload zone); `include` keeps a value range in view so a band is never off the chart */
  shade?: { from: number; to: number; color: string }[]; include?: [number, number];
  /** a dashed vertical line at the last point, labelled */
  now?: string;
};

const secs = (v: number | string) => (typeof v === "string" ? Date.parse(v) / 1000 : v > 1e11 ? v / 1000 : v);
const hhmm = (s: number) => new Date(s * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });

/** A time series on uPlot: light grid, an optional allowed band, a crosshair legend. Re-uses the plot when data changes. */
export default function TimeChart({ t, lines, unit, height = 200, band, yRange, decimals = 2, markers, shade, include, now }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const data = useRef<uPlot.AlignedData>([[]]);
  const shape = lines.map((l) => l.label).join("|") + (band ? band.join() : "") + unit + (yRange?.join() ?? "")
    + (shade ? JSON.stringify(shade) : "") + (include?.join() ?? "") + (now ?? "");

  // live data: keep the latest, and update the plot in place
  useEffect(() => {
    data.current = [t.map(secs), ...lines.map((l) => l.values)] as uPlot.AlignedData; const u = plot.current;
    if (!u) return;
    u.setData(data.current);
    if (u.cursor.idx == null) u.setLegend({ idx: null } as unknown as { idx: number }, false);   // not hovering: the legend follows the newest point
  }, [t, lines]);

  // build when the series layout changes
  useEffect(() => {
    let dead = false;
    const el = host.current;
    if (!el) return;
    import("uplot").then(({ default: U }) => {
      if (dead || !el) return;
      const mk: uPlot.Hooks.Arrays = {
        drawClear: [(u) => {
          if (!band) return;
          const { ctx } = u, { left, width } = u.bbox;
          const y1 = u.valToPos(band[1], "y", true), y0 = u.valToPos(band[0], "y", true);
          ctx.save(); ctx.fillStyle = "rgba(6,118,71,0.07)"; ctx.fillRect(left, y1, width, y0 - y1); ctx.restore();
        }, (u) => {
          const { ctx } = u, { left, top, width, height: h } = u.bbox;
          for (const b of shade ?? []) {
            const ya = Math.max(top, Math.min(top + h, u.valToPos(b.to, "y", true))), yb = Math.max(top, Math.min(top + h, u.valToPos(b.from, "y", true)));
            ctx.save(); ctx.fillStyle = b.color; ctx.fillRect(left, ya, width, yb - ya); ctx.restore();
          }
        }],
        draw: [(u) => {
          if (now) {
            const xs = u.data[0], x = u.valToPos(xs[xs.length - 1], "x", true), { top, height: h } = u.bbox;
            u.ctx.save(); u.ctx.strokeStyle = "rgba(11,37,71,0.55)"; u.ctx.setLineDash([3, 3]);
            u.ctx.beginPath(); u.ctx.moveTo(x, top); u.ctx.lineTo(x, top + h); u.ctx.stroke();
            u.ctx.setLineDash([]); u.ctx.fillStyle = "#0b2547"; u.ctx.font = "11px Inter Variable, sans-serif"; u.ctx.textAlign = "right"; u.ctx.fillText(now, x - 5, top + 12); u.ctx.restore();
          }
          if (!markers?.length) return;
          const { ctx } = u, { top, height: h } = u.bbox;
          ctx.save(); ctx.strokeStyle = "rgba(217,45,32,0.7)"; ctx.setLineDash([4, 4]); ctx.fillStyle = "#d92d20"; ctx.font = "11px Inter Variable, sans-serif";
          for (const m of markers) { const x = u.valToPos(secs(m.at), "x", true); ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + h); ctx.stroke(); ctx.fillText(m.label, x + 4, top + 12); }
          ctx.restore();
        }],
      };
      const opts: uPlot.Options = {
        width: el.clientWidth || 600, height, hooks: mk,
        legend: { live: true }, padding: [8, 30, 0, 0],
        cursor: { drag: { x: false, y: false }, points: { size: 7 } },
        scales: { x: { time: true }, y: { range: yRange ? () => yRange : (_u, min, max) => {
          const p = ((max - min) || 1) * 0.12;
          return [Math.min(min - p, include?.[0] ?? Infinity), Math.max(max + p, include?.[1] ?? -Infinity)];
        } } },
        axes: [
          { stroke: "#5a6a7e", font: "11.5px Inter Variable, sans-serif", grid: { stroke: "#edf1f6", width: 1 }, ticks: { show: false }, space: 72,
            // a tick at midnight names the day, so a 48-hour axis never repeats the same hours unlabelled
            values: (_u, v) => v.map((x) => (hhmm(x) === "00:00" ? new Date(x * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short" }) : hhmm(x))) },
          { stroke: "#5a6a7e", font: "11.5px Inter Variable, sans-serif", grid: { stroke: "#edf1f6", width: 1 }, ticks: { show: false }, size: 52,
            values: (_u, v) => v.map((x) => x.toFixed(decimals > 1 ? 1 : decimals)) },
        ],
        series: [{ label: "Time", value: (_u, v, _si, idx) => { const x = v ?? (idx == null ? (data.current[0] as number[]).at(-1) : undefined); return x == null ? "" : new Date(x * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }); } },
          ...lines.map((l) => ({ label: l.label, stroke: l.color, width: l.width ?? 1.6, dash: l.dash, spanGaps: false,
            fill: l.fill ? `${l.color}1f` : undefined, points: { show: false },
            // off the plot the legend shows the latest value; on a gap, a dash (never "n/a")
            value: (_u: uPlot, v: number | null, si: number, idx: number | null) => {
              const x = idx == null ? [...(data.current[si] as (number | null)[])].reverse().find((y) => y != null) ?? null : v;
              return x == null ? "no reading" : `${x.toFixed(decimals)} ${unit}`;
            } }))],
      };
      plot.current = new U(opts, data.current, el);
    });
    const ro = new ResizeObserver(() => { if (plot.current && el.clientWidth) plot.current.setSize({ width: el.clientWidth, height }); });
    ro.observe(el);
    return () => { dead = true; ro.disconnect(); plot.current?.destroy(); plot.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shape, height]);


  return <div ref={host} className="w-full" role="img" aria-label={`${lines.map((l) => l.label).join(", ")} over time, in ${unit}`} />;
}
