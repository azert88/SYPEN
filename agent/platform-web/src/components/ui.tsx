"use client";
import Link from "next/link";
import type { UseQueryResult } from "@tanstack/react-query";
import type { ButtonHTMLAttributes, ReactNode } from "react";
import { why } from "@/lib/api";
import { ABSTAIN_BELOW } from "@/lib/domain";

export const cx = (...a: (string | false | null | undefined)[]) => a.filter(Boolean).join(" ");

export function Card({ children, className, as: T = "section", ...rest }: { children: ReactNode; className?: string; as?: "section" | "div" | "article" } & React.HTMLAttributes<HTMLElement>) {
  return <T className={cx("rounded-xl border border-line bg-white shadow-card", className)} {...rest}>{children}</T>;
}
export function CardHead({ title, note, right }: { title: ReactNode; note?: ReactNode; right?: ReactNode }) {
  return (
    <header className="flex items-baseline justify-between gap-4 border-b border-line px-5 py-3.5">
      <h2 className="text-[15px] font-semibold tracking-tight">{title}</h2>
      <div className="flex items-baseline gap-3 text-[12.5px] text-muted">{note}{right}</div>
    </header>
  );
}

const TONES = {
  danger: "bg-danger-soft text-danger border-danger/25", info: "bg-info-soft text-info border-info/25",
  warn: "bg-warn-soft text-warn border-warn/25", ok: "bg-ok-soft text-ok border-ok/25",
  neutral: "bg-slate-100 text-slate-600 border-slate-200", brand: "bg-brand-soft text-brand border-brand/25",
} as const;
export type Tone = keyof typeof TONES;
export function Chip({ tone = "neutral", children, className }: { tone?: Tone; children: ReactNode; className?: string }) {
  return <span className={cx("inline-flex items-center gap-1 whitespace-nowrap rounded-md border px-2 py-0.5 text-[11.5px] font-medium leading-5", TONES[tone], className)}>{children}</span>;
}

export function Kpi({ label, value, sub, tone, icon, alarm }: { label: string; value: ReactNode; sub?: ReactNode; tone?: Tone; icon?: ReactNode; alarm?: boolean }) {
  const color = tone === "danger" ? "text-danger" : tone === "warn" ? "text-warn" : tone === "ok" ? "text-ok" : tone === "info" ? "text-info" : "";
  return (
    <div className={cx("min-w-0 rounded-xl border bg-white px-4 py-3 shadow-card transition-colors", alarm ? "em-alarm border-danger/50 bg-danger-soft/30" : "border-line")}>
      <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">{label}</p>
      <p className={cx("num mt-1 flex items-center gap-2 text-[26px] font-semibold leading-none tracking-tight", color)}>{icon}{value}</p>
      {sub && <p className="mt-1.5 truncate text-[12px] text-muted">{sub}</p>}
    </div>
  );
}

export function Btn({ variant = "ghost", className, ...p }: { variant?: "primary" | "ghost" | "danger" | "ok" } & ButtonHTMLAttributes<HTMLButtonElement>) {
  const v = {
    primary: "bg-brand text-white hover:bg-[#174fb0] border-transparent",
    ok: "bg-ok text-white hover:bg-[#055c38] border-transparent",
    danger: "bg-white text-danger border-danger/40 hover:bg-danger-soft",
    ghost: "bg-white text-ink border-line hover:bg-slate-50",
  }[variant];
  return <button {...p} className={cx("inline-flex items-center justify-center gap-1.5 rounded-lg border px-3.5 py-2 text-[13px] font-semibold transition-colors", v, className)} />;
}

export function Unavailable({ reason, what }: { reason: string; what?: string }) {
  return (
    <div role="status" className="flex items-start gap-3 rounded-lg border border-dashed border-slate-300 bg-slate-50 px-4 py-3 text-[13px]">
      <span aria-hidden className="mt-0.5 inline-block h-2 w-2 shrink-0 rounded-full bg-slate-400" />
      <p className="text-slate-600"><b className="font-semibold text-slate-700">Unavailable{what ? `: ${what}` : ""}.</b> {reason}</p>
    </div>
  );
}
export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div role="status" aria-live="polite" className="space-y-2 p-5">
      <span className="sr-only">{label}</span>
      {[70, 90, 55].map((w) => <div key={w} className="h-3 animate-pulse rounded bg-slate-100" style={{ width: `${w}%` }} />)}
    </div>
  );
}
/** One query's three states; `children` only sees data. */
export function Async<T>({ q, what, children }: { q: UseQueryResult<T, Error>; what: string; children: (d: T) => ReactNode }) {
  if (q.isPending) return <Loading label={`Loading ${what}`} />;
  if (q.isError) return <div className="p-4"><Unavailable what={what} reason={why(q.error)} /></div>;
  return <>{children(q.data)}</>;
}

/** The detector's confidence with the "unsure below 55 %" tick (the investigation then gives the result). */
export function ConfidenceBar({ value, tone }: { value: number | null; tone?: Tone }) {
  const v = value == null ? 0 : Math.max(0, Math.min(1, value));
  const low = value != null && value < ABSTAIN_BELOW;
  const fill = low ? "bg-warn-bar" : tone === "danger" ? "bg-danger" : tone === "info" ? "bg-info" : "bg-ok";
  return (
    <div>
      <div className="relative h-2.5 rounded-full bg-slate-100" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(v * 100)}
        aria-label={`Confidence ${Math.round(v * 100)} percent; below ${Math.round(ABSTAIN_BELOW * 100)} percent the detector alone is unsure and the investigation decides`}>
        <div className={cx("h-full rounded-full transition-[width] duration-700", fill)} style={{ width: `${v * 100}%` }} />
        <span aria-hidden className="absolute -top-1 h-[18px] w-0.5 rounded bg-ink/70" style={{ left: `${ABSTAIN_BELOW * 100}%` }} />
      </div>
      <p className="mt-1.5 text-[11.5px] text-muted" style={{ marginLeft: `calc(${ABSTAIN_BELOW * 100}% - 52px)` }}>detector unsure below {Math.round(ABSTAIN_BELOW * 100)} %</p>
    </div>
  );
}

export function Crumbs({ items }: { items: { href?: string; label: string }[] }) {
  return (
    <nav aria-label="Breadcrumb" className="mb-3 text-[12.5px] text-muted">
      {items.map((c, i) => (
        <span key={i}>
          {i > 0 && <span aria-hidden className="mx-1.5 text-slate-300">/</span>}
          {c.href ? <Link href={c.href} className="hover:text-brand hover:underline">{c.label}</Link> : <span aria-current="page" className="text-ink/80">{c.label}</span>}
        </span>
      ))}
    </nav>
  );
}

export function PageTitle({ title, sub, right }: { title: string; sub?: ReactNode; right?: ReactNode }) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-[26px] font-semibold leading-tight tracking-tight">{title}</h1>
        {sub && <p className="mt-1 max-w-3xl text-[13.5px] text-muted">{sub}</p>}
      </div>
      {right}
    </div>
  );
}

export function Seg<T extends string>({ value, onChange, options, label }: { value: T; onChange: (v: T) => void; options: [T, string][]; label: string }) {
  return (
    <div role="group" aria-label={label} className="inline-flex rounded-lg border border-line bg-white p-0.5 text-[12.5px]">
      {options.map(([v, text]) => (
        <button key={v} type="button" aria-pressed={v === value} onClick={() => onChange(v)}
          className={cx("rounded-md px-3 py-1.5 font-medium transition-colors", v === value ? "bg-navy text-white" : "text-muted hover:text-ink")}>{text}</button>
      ))}
    </div>
  );
}

export const Dot = ({ tone }: { tone: Tone | "idle" }) => (
  <span aria-hidden className={cx("inline-block h-2 w-2 shrink-0 rounded-full",
    tone === "danger" ? "bg-danger" : tone === "warn" ? "bg-warn-bar" : tone === "info" ? "bg-info" : tone === "ok" ? "bg-ok" : "bg-slate-300")} />
);
