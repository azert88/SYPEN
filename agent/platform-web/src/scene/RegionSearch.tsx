"use client";
import { useId, useMemo, useState } from "react";
import { cx } from "@/components/ui";
import { FEEDER_GOV, GOVERNORATES, type Gov } from "@/lib/geo";

const norm = (s: string) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
const text = (g: Gov) => (g.name === FEEDER_GOV.name ? `${g.name} · feeder FDR-1 · live` : g.name);

/** An accessible combobox (ARIA 1.2 list autocomplete): pick a governorate, or the feeder, to fly to. */
export default function RegionSearch({ onPick }: { onPick: (g: Gov) => void }) {
  const id = useId(), list = `${id}-list`;
  const [q, setQ] = useState(""), [open, setOpen] = useState(false), [act, setAct] = useState(0);
  const items = useMemo(() => GOVERNORATES.filter((g) => norm(`${text(g)} fdr-1 feeder`).includes(norm(q.trim()))), [q]);
  const pick = (g: Gov) => { setQ(""); setOpen(false); onPick(g); };

  function key(e: React.KeyboardEvent) {
    if (e.key === "ArrowDown") { e.preventDefault(); setOpen(true); setAct((a) => Math.min(items.length - 1, a + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setAct((a) => Math.max(0, a - 1)); }
    else if (e.key === "Enter" && open && items[act]) { e.preventDefault(); pick(items[act]); }
    else if (e.key === "Escape") setOpen(false);
  }

  return (
    <div className="relative w-[260px]" onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false); }}>
      <label htmlFor={`${id}-in`} className="sr-only">Search a governorate or a feeder to control</label>
      <input id={`${id}-in`} role="combobox" aria-expanded={open} aria-controls={list} aria-autocomplete="list" autoComplete="off"
        aria-activedescendant={open && items[act] ? `${id}-o${act}` : undefined}
        value={q} onChange={(e) => { setQ(e.target.value); setAct(0); setOpen(true); }} onFocus={() => setOpen(true)} onKeyDown={key}
        placeholder="Search a governorate or feeder"
        className="w-full rounded-lg border border-line bg-white/95 px-3 py-2 text-[12.5px] shadow-card outline-none backdrop-blur focus:border-brand" />
      {open && (
        <ul id={list} role="listbox" aria-label="Governorates and feeders" className="absolute right-0 z-20 mt-1 max-h-64 w-full overflow-y-auto rounded-lg border border-line bg-white py-1 text-[12.5px] shadow-pop">
          {items.length ? items.map((g, i) => (
            <li key={g.name} id={`${id}-o${i}`} role="option" aria-selected={i === act} onMouseDown={(e) => e.preventDefault()} onClick={() => pick(g)} onMouseEnter={() => setAct(i)}
              className={cx("cursor-pointer px-3 py-1.5", i === act ? "bg-brand-soft text-brand" : "text-ink", g.name === FEEDER_GOV.name && "font-semibold")}>{text(g)}</li>
          )) : <li role="option" aria-selected="false" aria-disabled="true" className="px-3 py-1.5 text-muted">No match</li>}
        </ul>
      )}
    </div>
  );
}
