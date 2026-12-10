"use client";
import { useRouter } from "next/navigation";
import { useEffect, useState, type FormEvent } from "react";
import Logo from "@/components/Logo";
import { Btn } from "@/components/ui";
import { ApiError } from "@/lib/api";
import { signIn, SPACE_HOME, spaceOf, useMe } from "@/lib/session";

export default function SignIn() {
  const router = useRouter();
  const me = useMe();
  const [key, setKey] = useState("");
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => { if (me) router.replace(SPACE_HOME[spaceOf(me.role)]); }, [me, router]);

  async function submit(ev: FormEvent) {
    ev.preventDefault();
    setBusy(true); setErr("");
    try {
      const m = await signIn(key);
      router.replace(SPACE_HOME[spaceOf(m.role)]);
    } catch (e) {
      setErr(e instanceof ApiError && e.status === 401 ? "This key is not known to the agent service."
        : e instanceof ApiError && e.status === 404 ? "The service does not offer /v1/me yet: it cannot tell which space this key opens."
        : e instanceof ApiError && e.status === 0 ? "The agent service does not answer. Check that it is running."
        : `The agent service refused: ${(e as Error).message}`);
      setBusy(false);
    }
  }

  return (
    <div className="grid min-h-screen grid-cols-1 lg:grid-cols-[1.1fr_1fr]">
      <section className="relative hidden overflow-hidden bg-navy px-14 py-12 text-white lg:flex lg:flex-col lg:justify-between">
        <div aria-hidden className="pointer-events-none absolute -right-40 -top-40 h-[560px] w-[560px] rounded-full bg-[radial-gradient(circle,#2563eb55,transparent_65%)]" />
        <div aria-hidden className="pointer-events-none absolute -bottom-48 -left-24 h-[420px] w-[420px] rounded-full bg-[radial-gradient(circle,#0ea5e933,transparent_65%)]" />
        <Logo size={34} />
        <div className="relative max-w-xl">
          <p className="text-[12px] font-semibold uppercase tracking-[0.18em] text-[#7dd3fc]">AI trust layer for STEG&apos;s smart meters</p>
          <h1 className="mt-3 text-[38px] font-semibold leading-[1.12] tracking-tight">Every meter alarm, checked against the physics of the grid.</h1>
          <p className="mt-4 text-[15.5px] leading-relaxed text-white/85">
            A detector flags unusual readings. The SYPEN agent then investigates each one like an engineer would, explains the
            cause in plain words, and acts only within a policy STEG controls.
          </p>
          <ol className="mt-8 grid grid-cols-3 gap-3">
            {[
              ["Detect", "Every house is scored every 15 minutes."],
              ["Investigate", "Physics laws, a check meter and the neighbours test the suspicion."],
              ["Act", "The best action first. Repairs always wait for a person."],
            ].map(([t, d], i) => (
              <li key={t} className="rounded-xl border border-white/10 bg-white/[0.06] p-4">
                <span className="num flex h-7 w-7 items-center justify-center rounded-full bg-[#2563eb] text-[13px] font-semibold">{i + 1}</span>
                <b className="mt-3 block text-[14.5px] font-semibold">{t}</b>
                <span className="mt-1 block text-[12.5px] leading-snug text-white/75">{d}</span>
              </li>
            ))}
          </ol>
          <dl className="mt-8 flex gap-10">
            {[["84 %", "of anomalous steps raise an alarm"], ["79 %", "of alarms are a real anomaly"], ["13", "houses on a live Tunis feeder"]].map(([v, l]) => (
              <div key={l}><dt className="sr-only">{l}</dt><dd className="num text-[28px] font-semibold text-[#7dd3fc]">{v}</dd><dd className="max-w-[150px] text-[12px] leading-snug text-white/70">{l}</dd></div>
            ))}
          </dl>
          <ul className="mt-8 space-y-2.5 text-[13.5px] text-white/85">
            <li className="flex gap-3"><span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-[#fde047]" /><span><b className="font-semibold text-white">STEG operator</b> · the live neighbourhood, every case, work orders and client requests</span></li>
            <li className="flex gap-3"><span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-[#fde047]" /><span><b className="font-semibold text-white">Technical manager</b> · security of shared knowledge, and the measured results</span></li>
            <li className="flex gap-3"><span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-[#fde047]" /><span><b className="font-semibold text-white">Customer</b> · their own home only, in plain words, in English, French or Arabic</span></li>
          </ul>
        </div>
      </section>
      <section className="flex items-center justify-center bg-canvas p-8">
        <form onSubmit={submit} className="em-in w-full max-w-sm rounded-2xl border border-line bg-white p-8 shadow-pop">
          <div className="mb-6 text-navy lg:hidden"><Logo accent="#2563eb" /></div>
          <h2 className="text-[22px] font-semibold tracking-tight">Sign in</h2>
          <p className="mt-1 text-[13.5px] text-muted">Your access key decides which space opens: operator, technical manager or customer.</p>
          <label htmlFor="key" className="mt-6 block text-[12.5px] font-semibold">Access key</label>
          <input id="key" type="password" autoComplete="off" autoFocus required value={key} onChange={(e) => setKey(e.target.value)}
            aria-describedby={err ? "keyErr" : undefined} className="mt-1.5 w-full rounded-lg border border-line bg-white px-3 py-2.5 text-[14px] outline-none focus:border-brand focus:ring-2 focus:ring-brand/20" />
          {err && <p id="keyErr" role="alert" className="mt-3 rounded-lg bg-danger-soft px-3 py-2 text-[13px] text-danger">{err}</p>}
          <Btn variant="primary" className="mt-5 w-full py-2.5" disabled={busy || !key.trim()}>{busy ? "Checking" : "Open my space"}</Btn>
          <p className="mt-4 text-[12px] leading-relaxed text-muted">The key stays in this browser tab only and is sent to the agent service with every request.</p>
        </form>
      </section>
    </div>
  );
}
