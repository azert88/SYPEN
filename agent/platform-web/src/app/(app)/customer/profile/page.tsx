"use client";
import { useState, type FormEvent } from "react";
import { Btn, Card, CardHead, PageTitle } from "@/components/ui";
import { saveContact, useContact, type Contact } from "@/lib/contact";
import { LANGS, setLang, tr, useLang } from "@/lib/i18n";
import { useMe } from "@/lib/session";
import { houseName } from "@/lib/words";

const input = "mt-1.5 w-full rounded-lg border border-line px-3 py-2 text-[13.5px] font-normal outline-none focus:border-brand";

function Form({ house, saved }: { house: string; saved: Contact }) {
  const [c, setC] = useState<Contact>(saved);
  const [note, setNote] = useState<string | null>(null);
  const set = <K extends keyof Contact>(k: K, v: Contact[K]) => { setC({ ...c, [k]: v }); setNote(null); };
  const okPhone = !c.phone || /^\+?[0-9 ]{8,16}$/.test(c.phone.trim());
  const okMail = !c.email || /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(c.email.trim());
  function save(ev: FormEvent) {
    ev.preventDefault();
    if (!okPhone || !okMail) return;
    saveContact(house, { ...c, phone: c.phone.trim(), email: c.email.trim(), name: c.name.trim() });
    setNote(tr("Saved. New alerts on your home now reach you on these channels."));
  }
  return (
    <form onSubmit={save} className="space-y-4 p-5">
      <label className="block text-[12.5px] font-semibold">{tr("Your name")}
        <input value={c.name} onChange={(e) => set("name", e.target.value)} maxLength={80} className={input} autoComplete="name" /></label>
      <div className="grid grid-cols-2 gap-4">
        <label className="block text-[12.5px] font-semibold">{tr("Mobile phone")}
          <input value={c.phone} onChange={(e) => set("phone", e.target.value)} placeholder="+216 20 123 456" inputMode="tel" autoComplete="tel" className={input} aria-invalid={!okPhone} />
          {!okPhone && <span className="mt-1 block font-normal text-danger">{tr("8 to 16 digits, a + allowed in front.")}</span>}</label>
        <label className="block text-[12.5px] font-semibold">{tr("E-mail")}
          <input value={c.email} onChange={(e) => set("email", e.target.value)} placeholder="name@example.tn" inputMode="email" autoComplete="email" className={input} aria-invalid={!okMail} />
          {!okMail && <span className="mt-1 block font-normal text-danger">{tr("This does not look like an e-mail address.")}</span>}</label>
      </div>
      <fieldset>
        <legend className="text-[12.5px] font-semibold">{tr("Tell me about an alert on my home by")}</legend>
        <div className="mt-2 flex gap-5 text-[13.5px]">
          <label className="flex items-center gap-2"><input type="checkbox" checked={c.sms} onChange={(e) => set("sms", e.target.checked)} className="h-4 w-4 accent-[#1d5fd1]" />SMS</label>
          <label className="flex items-center gap-2"><input type="checkbox" checked={c.mail} onChange={(e) => set("mail", e.target.checked)} className="h-4 w-4 accent-[#1d5fd1]" />{tr("E-mail")}</label>
        </div>
      </fieldset>
      <div className="flex items-center gap-3"><Btn variant="primary" disabled={!okPhone || !okMail}>{tr("Save")}</Btn>{note && <span role="status" className="text-[13px] text-ok">{note}</span>}</div>
    </form>
  );
}

export default function ProfilePage() {
  const me = useMe();
  const house = me?.house ?? "";
  const saved = useContact(house);
  const lang = useLang();
  return (
    <>
      <PageTitle title={tr("My details")} sub={tr("How STEG reaches you when an alert opens on your home, and the language of your space.")} />
      <div className="grid grid-cols-[minmax(0,1fr)_340px] items-start gap-5">
        <Card>
          <CardHead title={tr("Contact")} note={`${houseName(house)} · ${tr("demo: kept in this browser, nothing is sent")}`} />
          <Form key={JSON.stringify(saved)} house={house} saved={saved} />
        </Card>
        <Card>
          <CardHead title={tr("Language")} />
          <div className="space-y-2 p-5" role="radiogroup" aria-label={tr("Language")}>
            {LANGS.map(([l, name]) => (
              <button key={l} type="button" role="radio" aria-checked={lang === l} onClick={() => setLang(l)}
                className={`flex w-full items-center justify-between rounded-xl border px-4 py-3 text-[14px] ${lang === l ? "border-brand bg-brand-soft/60 font-semibold" : "border-line hover:bg-slate-50"}`}>
                <span lang={l}>{name}</span>{lang === l && <span aria-hidden className="text-brand">✓</span>}
              </button>
            ))}
            <p className="pt-1 text-[12px] text-muted">{tr("The agent's own technical reasoning stays in the language it was written in.")}</p>
          </div>
        </Card>
      </div>
    </>
  );
}
