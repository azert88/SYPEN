"use client";
import { tr } from "@/lib/i18n";
import Link from "next/link";
import { useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";
import { Async, Btn, Card, CardHead, Chip, PageTitle, cx } from "@/components/ui";
import { del, post, why } from "@/lib/api";
import type { Equipment, Home, Messages } from "@/lib/customer";
import { DEVICE, deviceName, kwhWeek } from "@/lib/devices";
import { useGet } from "@/lib/hooks";
import { ago } from "@/lib/words";

const EQ = "/v1/customer/equipment";
const input = "mt-1.5 w-full rounded-lg border border-line px-3 py-2 text-[13.5px] font-normal outline-none focus:border-brand";

function AddDevice({ kinds }: { kinds: string[] }) {
  const qc = useQueryClient();
  const [kind, setKind] = useState(kinds[0] ?? "other");
  const [name, setName] = useState(deviceName(kinds[0] ?? "other"));
  const [w, setW] = useState(String(DEVICE[kinds[0]]?.w ?? 500)), [h, setH] = useState(String(DEVICE[kinds[0]]?.h ?? 1));
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<{ ok: boolean; t: string } | null>(null);
  const pick = (k: string) => { setKind(k); setName(deviceName(k)); setW(String(DEVICE[k]?.w ?? 500)); setH(String(DEVICE[k]?.h ?? 1)); };
  async function add(ev: FormEvent) {
    ev.preventDefault(); setBusy(true); setNote(null);
    try {
      await post(EQ, { kind, name: name.trim(), power_w: Number(w), hours_per_day: Number(h) });
      setNote({ ok: true, t: `${name.trim()} added. Your weekly report now counts it.` });
      qc.invalidateQueries({ predicate: (q) => String(q.queryKey[0]).startsWith("/v1/customer") });
    } catch (e) { setNote({ ok: false, t: why(e) }); }
    setBusy(false);
  }
  const est = Number(w) > 0 && Number(h) >= 0 ? kwhWeek(Number(w), Number(h)) : null;
  return (
    <Card>
      <CardHead title={tr("Add a device")} />
      <form onSubmit={add} className="space-y-3 p-5">
        <label className="block text-[12.5px] font-semibold">{tr("Kind")}
          <select value={kind} onChange={(e) => pick(e.target.value)} className={input}>{kinds.map((k) => <option key={k} value={k}>{deviceName(k)}</option>)}</select></label>
        <label className="block text-[12.5px] font-semibold">{tr("Name")}
          <input value={name} onChange={(e) => setName(e.target.value)} maxLength={80} required className={input} /></label>
        <div className="grid grid-cols-2 gap-3">
          <label className="block text-[12.5px] font-semibold">{tr("Power (W)")}
            <input type="number" min={1} max={50000} value={w} onChange={(e) => setW(e.target.value)} required className={input} /></label>
          <label className="block text-[12.5px] font-semibold">{tr("Hours a day")}
            <input type="number" min={0} max={24} step={0.25} value={h} onChange={(e) => setH(e.target.value)} required className={input} /></label>
        </div>
        <p className="text-[12.5px] text-muted">{est == null ? tr("Enter the power and the hours.") : tr("About {n} kWh a week. The label on the device gives its power.", { n: est.toFixed(1) })}</p>
        <Btn variant="primary" disabled={busy || !name.trim()}>{tr("Add")}</Btn>
        {note && <p role="status" className={cx("text-[13px]", note.ok ? "text-ok" : "text-danger")}>{note.t}</p>}
      </form>
    </Card>
  );
}

function Declared() {
  const qc = useQueryClient();
  const q = useGet<Equipment>(EQ, { refetchMs: 30000 });
  const [err, setErr] = useState<string | null>(null);
  async function remove(id: string) {
    setErr(null);
    try { await del(`${EQ}/${encodeURIComponent(id)}`); } catch (e) { setErr(why(e)); }
    qc.invalidateQueries({ predicate: (x) => String(x.queryKey[0]).startsWith("/v1/customer") });
  }
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_360px] items-start gap-5">
      <Card>
        <CardHead title={tr("Devices in my home")} note={tr("What you declared. Only you and STEG see it.")} />
        <Async q={q} what="your devices">{(d) => d.items.length ? (
          <table className="w-full text-[13.5px]">
            <thead><tr className="border-b border-line text-left text-[11.5px] uppercase tracking-[0.08em] text-muted">
              <th className="px-5 py-2.5 font-semibold">{tr("Device")}</th><th className="px-3 py-2.5 text-right font-semibold">{tr("Power")}</th>
              <th className="px-3 py-2.5 text-right font-semibold">{tr("Hours a day")}</th><th className="px-3 py-2.5 text-right font-semibold">{tr("kWh a week")}</th><th className="px-5 py-2.5" /></tr></thead>
            <tbody className="divide-y divide-line">{d.items.map((e) => (
              <tr key={e.item_id}>
                <td className="px-5 py-3"><b className="font-semibold">{e.name}</b><span className="block text-[12px] text-muted">{deviceName(e.kind)} · added {ago(e.created_at) || "just now"}</span></td>
                <td className="num px-3 py-3 text-right">{e.power_w.toLocaleString()} W</td>
                <td className="num px-3 py-3 text-right">{e.hours_per_day}</td>
                <td className="num px-3 py-3 text-right">{kwhWeek(e.power_w, e.hours_per_day).toFixed(1)}</td>
                <td className="px-5 py-3 text-right"><Btn onClick={() => remove(e.item_id)} aria-label={`Remove ${e.name}`}>{tr("Remove")}</Btn></td>
              </tr>))}</tbody>
          </table>
        ) : <p className="p-5 text-[13.5px] text-muted">{tr("No device yet. Add your main appliances: your weekly report then shows what each one weighs in your consumption.")}</p>}</Async>
        {err && <p role="alert" className="px-5 pb-4 text-[13px] text-danger">{err}</p>}
      </Card>
      {q.data && <AddDevice kinds={q.data.kinds} />}
    </div>
  );
}

export default function EquipmentPage() {
  const home = useGet<Home>("/v1/customer/home", { refetchMs: 20000 });
  const msgs = useGet<Messages>("/v1/customer/messages", { refetchMs: 20000 });
  // the service labels a case about the customer's own equipment as audience "customer" (cause family: asset)
  const issues = (msgs.data?.messages ?? []).filter((m) => m.audience === "customer" && m.status === "open");
  return (
    <>
      <PageTitle title={tr("My equipment")} sub={tr("What your meter shows is installed, the devices you declare, and any issue the AI found on them.")} />
      <Async q={home} what="your equipment">{(h) => {
        const cards = [
          { name: tr("Smart meter"), present: true, detail: h.missing.main ? `no power reading: ${h.missing.main}` : tr("reporting every 15 minutes"), issue: !!h.missing.main },
          { name: tr("Solar panels"), present: h.equipment.has_pv, detail: tr("seen by the meter"), issue: issues.length > 0 },
          { name: tr("Battery"), present: h.equipment.has_battery, detail: tr("seen by the meter"), issue: issues.length > 0 },
        ];
        return (
          <div className="mb-5 grid grid-cols-3 gap-4">
            {cards.map((c) => (
              <Card key={c.name} className="p-5">
                <p className="text-[15px] font-semibold">{c.name}</p>
                <p className="mt-1 text-[13.5px] text-muted">{c.present ? c.detail : tr("Not seen at your home")}</p>
                <p className="mt-3">{c.present ? (c.issue ? <Chip tone="warn">{tr("see the alert below")}</Chip> : <Chip tone="ok">{tr("No issue found")}</Chip>) : <Chip>{tr("none")}</Chip>}</p>
              </Card>
            ))}
          </div>
        );
      }}</Async>
      <Declared />
      <Card className="mt-5">
        <CardHead title={tr("Issues on your equipment")} note={tr("Only you and STEG see these")} />
        <Async q={msgs} what="your equipment issues">{() => issues.length ? (
          <ul>{issues.map((i) => (
            <li key={i.id}><Link href={`/customer/message/?id=${encodeURIComponent(i.id)}`} className="flex items-start justify-between gap-4 border-b border-l-[3px] border-b-line border-l-warn-bar px-5 py-3.5 last:border-b-0 hover:bg-brand-soft/40">
              <span><b className="block text-[14.5px]">{i.title}</b><span className="mt-0.5 block text-[13.5px] text-muted">{i.what_happened}</span></span>
              <span className="num shrink-0 text-[12px] text-muted">{ago(i.at) || "just now"}</span></Link></li>
          ))}</ul>
        ) : <p className="p-5 text-[13.5px] text-muted">{tr("No issue found on your equipment.")}</p>}</Async>
      </Card>
    </>
  );
}
