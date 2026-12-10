// A case told in plain words, from its own evidence only (verdict, laws, checks, causes): shown when the written
// explanation is the technical template. Every sentence restates one recorded result; nothing is inferred here.
import type { Detail } from "./types";
import { cap, causeName, checkName, lawName } from "./words";

const BROKEN: Record<string, string> = {
  L1: "the meter's voltage, current and power do not agree with each other", L2: "the meter's power values do not agree with each other",
  L3: "the frequency is not the grid's", L4: "the houses' readings do not add up to what the transformer delivers",
  L6: "the voltage lost between the transformer and the house is not normal", L8: "the energy counter does not match the power",
  L10: "the solar output is impossible for that moment", L12: "the transformer is overloaded", L14: "the battery's energy does not add up",
  L17: "the solar output is not like the neighbours'", L18: "some readings are missing",
};
const HELD: Record<string, string> = {
  L1: "the meter agrees with itself", L4: "the power on the feeder adds up", L6: "the voltage lost in the cable is normal", L7: "the voltage moves like the neighbours'",
  L8: "the energy counter matches the power", L10: "the solar output is plausible", L12: "the transformer is not overloaded",
  L14: "the battery's energy adds up", L17: "the solar output is like the neighbours'", L18: "no reading is missing",
};
const CHECK: Record<string, string> = {
  neighbours_moved: "The neighbours saw the same change, so it comes from the grid.", neighbours_normal: "The neighbours saw nothing, so it is local to this house.",
  meters_agree: "The check meter reads the same, so the reading is right.", meters_disagree: "The check meter reads something else, so the main meter is suspect.",
  no_replay: "The readings are new, not a copy of old ones.", not_frozen: "The meter is not stuck on one value.",
  no_planned_maintenance: "No maintenance was planned.", planned_maintenance: "Maintenance was planned at that time.", within_known_pattern: "The home's use looks usual.",
};
const CAUSE: Record<string, string> = {
  outage: "a power cut", grid_voltage_event: "a voltage problem on the grid", transformer_overload: "an overloaded transformer", service_connection_fault: "a fault on the house's connection",
  sensor_bias: "a sensor that reads wrong", sensor_drift: "a sensor that slowly drifts", sensor_scale: "a sensor with the wrong scale", sensor_noise: "a noisy sensor",
  frozen_or_dropout: "a stuck or silent meter", delay_or_replay: "late or repeated readings", falsified_reporting: "readings that do not match reality",
  battery_charge_failure: "a battery that does not charge", battery_discharge_failure: "a battery that does not discharge", pv_underperformance: "solar panels that produce too little",
  demand_change: "a change in how the home uses power", benign_new_load: "a new appliance", benign_pv_ramp: "a normal change in sunlight",
};
const VERDICT: Record<string, string> = { physical_event: "something really happened on the grid", measurement_problem: "a meter is measuring wrong" };
const WHY: Record<string, string> = {
  budget_exhausted: "The agent used every check it is allowed", deadline: "The agent ran out of time", ambiguous_hypotheses: "The evidence does not point to one cause",
  tool_failure: "The agent could not settle it",
};
const list = (xs: string[], last = "and") => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} ${last} ${xs.at(-1)}`);
const uniq = (xs: string[]) => [...new Set(xs)];

export function plainCase(d: Detail): { title: string; text: string }[] {
  const out: { title: string; text: string }[] = [], v = d.verdict ?? {}, p = d.resource.proposal;
  if (v.confidence != null) out.push({ title: "What raised the alarm", text: VERDICT[v.label ?? ""] ? `The detector is ${(v.confidence * 100).toFixed(1).replace(".0", "")} % sure that ${VERDICT[v.label!]}.` : "The detector saw something unusual, but could not say what." });
  const laws = d.law_report?.results ?? [], id = (x: string) => x.split("_")[0];
  const broken = laws.filter((x) => x.status === "violated").map((x) => {
    const o = x.check?.observed;
    if (id(x.law_id) === "L7") return o == null ? "the voltage does not move like the neighbours'" : `the voltage ${o < 0 ? "fell" : "rose"} ${Math.abs(o) < 10 ? Math.abs(o).toFixed(1) : Math.round(Math.abs(o))} V compared with the neighbours, where almost no difference is normal`;
    return BROKEN[id(x.law_id)] ?? `“${lawName(x.law_id)}” does not hold`;
  });
  const held = laws.filter((x) => x.status === "verified").map((x) => HELD[id(x.law_id)] ?? `“${lawName(x.law_id)}” holds`);
  if (broken.length) out.push({ title: "What is not normal", text: `${cap(list(broken))}.` });
  const checks = (d.checks_run ?? []).filter((x) => x.check_id !== "law_screen");
  const said = uniq(checks.map((x) => CHECK[x.outcome ?? ""]).filter(Boolean)), undecided = uniq(checks.filter((x) => x.outcome === "unsupported").map((x) => checkName(x.check_id)));
  const normal = [held.length ? `${cap(list(held))}.` : "", ...said, undecided.length ? `The agent looked at: ${list(undecided)}. The data there could not decide.` : ""].filter(Boolean).join(" ");
  if (normal) out.push({ title: "What was checked", text: normal });
  const sup = uniq((p?.hypotheses ?? []).filter((h) => h.status === "supported").map((h) => CAUSE[h.kind] ?? causeName(h.kind)));
  if (sup.length) out.push({ title: "What it could be", text: `${cap(sup.length > 4 ? `${sup.slice(0, 4).join(", ")}, or ${sup.length - 4} other causes` : list(sup, "or"))}.` });
  const why = WHY[p?.escalation_reason ?? ""];
  if (why && !p?.weighed) out.push({ title: "What happens now", text: `${why}, so the agent does not guess: a person decides.` });
  return out;
}
