// How the interface names things: plain words for the system's identifiers (display copy only; ported from the classic UI).
import { tr } from "./i18n";

export const FAMILIES: [string, string][] = [
  ["grid", "The grid"], ["measurement", "The meter"], ["asset", "The customer's equipment"], ["benign", "Normal life"],
];

const CHANNEL: Record<string, string> = { v: "voltage", p: "active power", q: "reactive power", i: "current", s: "apparent power",
  pv: "solar output", soc: "battery charge", meter2: "check meter", irradiance: "roof irradiance sensor" };

export function causeName(name: string): string {
  const [kind, channel] = String(name).split(":");
  const base = kind.replaceAll("_", " ");
  if (!channel) return base;
  return `${base} (${CHANNEL[channel.split("_")[0]] || channel})`;
}
export const cap = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

/** The investigation's word on the detector's suspect, shown beside the detector's confidence. */
export function modelCheckText(m: { suspect: string; check: string | null; result: string }) {
  const sus = causeName(m.suspect), chk = (m.check ?? "").replaceAll("_", " ");
  return {
    confirmed: { short: "confirmed by a check", tone: "ok" as const, long: `The ${chk} check confirmed the detector's suspect (${sus}).` },
    contradicted: { short: "contradicted by a check", tone: "danger" as const, long: `The ${chk} check contradicted the detector's suspect (${sus}). A person decides.` },
    not_tested: { short: "not checked yet", tone: "neutral" as const, long: `The ${chk} check that tests the detector's suspect (${sus}) has not run yet.` },
    no_check: { short: "no check can test it", tone: "neutral" as const, long: `No check on this feeder can test the detector's suspect (${sus}): the number is the detector's alone.` },
  }[m.result] ?? null;
}

const LAWS: Record<string, string> = {
  L1: "Ohm's law at the meter", L2: "Power triangle", L3: "Frequency agreement", L4: "Kirchhoff, active power",
  L5: "Kirchhoff, reactive power", L6: "Cable voltage drop", L7: "Voltage sensitivity", L8: "Energy register",
  L10: "Solar output bounds", L12: "Transformer loading", L13: "Device limits", L14: "Battery energy balance",
  L15: "Battery charging", L16: "Backup supply", L17: "Solar against neighbours", L18: "Data completeness",
};
export function lawName(id: string): string {
  const short = String(id).split("_")[0];
  return LAWS[short] ? `${LAWS[short]} (${short})` : String(id).replaceAll("_", " ");
}

const CHECKS: Record<string, string> = {
  neighbour_voltage_consistency: "neighbours' voltage", upstream_voltage_consistency: "transformer voltage",
  feeder_power_balance: "feeder power balance", neighbour_pv_consistency: "neighbours' solar",
  load_context: "load pattern", phase_balance: "phase balance", frozen_run: "frozen register",
  replay_match: "replayed values", noise_level: "noise level", check_meter_agreement: "check meter",
  maintenance_window: "planned maintenance",
};
export const checkName = (id: string) => CHECKS[id] || String(id).replaceAll("_", " ");

const RELATIONS: Record<string, string> = { supply_path: "its supply path", zone: "the houses around it", same_bus: "its bus",
  meters: "its meters", equipment: "its equipment" };
const WINDOWS: Record<string, string> = { incident: "during the incident", hour_before: "in the hour before", day_before: "a day earlier" };

export const ACTIONS: Record<string, string> = {
  flag_sample: "Flag the readings", advisory_estimate: "Publish an estimate", quarantine_channel: "Quarantine the channel",
  request_inspection: "Send an inspector", recalibrate_meter: "Recalibrate the meter", isolate_load: "Isolate the load",
};
export const actionName = (a: string) => ACTIONS[a] || cap(String(a).replaceAll("_", " "));

type Args = Record<string, unknown> & { node_id?: string; node_ids?: string[]; channels?: string[]; laws?: string[] };

// one line per agent turn: what it chose to do, in its own terms
export function toolSentence(tool: string, a: Args = {}): string {
  const node = a.node_id ? String(a.node_id) : "";
  switch (tool) {
    case "get_node_context": return `Read the grid around ${node}`;
    case "explore_grid": return `Walked the graph: ${RELATIONS[String(a.relation)] || a.relation} of ${node}`;
    case "get_measurements": {
      const n = (a.node_ids || []).length;
      return `Pulled ${[...new Set((a.channels || []).map((c) => CHANNEL[c.split("/")[0]] || c))].join(", ")} for ${n} house${n === 1 ? "" : "s"} ${WINDOWS[String(a.window)] || ""}`.trim();
    }
    case "evaluate_laws": return (a.laws || []).length ? `Checked ${a.laws!.map(lawName).join(", ")}` : `Checked every physical law the grid around ${node} allows`;
    case "run_check": return a.check_id === "check_meter_agreement" ? "Check meter" : `Ran the ${checkName(String(a.check_id))} check`;
    case "simulate_hypothesis": return `Simulated ${causeName(String(a.hypothesis))} on the grid model`;
    case "search_cases": return `Searched reviewed cases for “${a.query}”`;
    case "get_explanation": return "Read what drove the detector's score";
    case "note": return "Wrote down its reasoning";
    case "submit_proposal": return "Concluded";
    default: return cap(String(tool || "Thought it over").replaceAll("_", " "));
  }
}

export const LABELS: Record<string, string> = { measurement_problem: "a measurement problem", physical_event: "a real grid event",
  unresolved: "unsure", normal: "normal" };

export const pct = (x: number | null | undefined) => (x == null ? "" : `${Math.round(x * 100)} %`);
export const houseName = (h: string) => cap(String(h).replace(/^house_?/i, "House ").replaceAll("_", " "));
export const houseShort = (h: string) => `H${String(h).replace(/\D/g, "").padStart(2, "0")}`;

export function ago(iso?: string | null): string {
  if (!iso) return "";
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return tr("just now");
  if (s < 3600) return tr("{n} min ago", { n: Math.round(s / 60) });
  if (s < 86400) return tr("{n} h ago", { n: Math.round(s / 3600) });
  return tr("{n} d ago", { n: Math.round(s / 86400) });
}

type AuditEvent = Record<string, unknown> & { type: string };
const list = (xs: unknown) => ((xs as string[]) || []).map(causeName).join(", ");
const S = (x: unknown) => String(x ?? "");

// the audit trail told in words, one sentence per recorded step (the log itself is hash-chained on the server)
export function sentence(e: AuditEvent): string | null {
  const x: Record<string, unknown> = e;
  switch (e.type) {
    case "hypotheses_initial": return x.source === "equipment"
      ? `The house's meter shows its own equipment, so its faults are considered too: ${list(x.causes)}.`
      : x.source === "physics" ? `A broken physical law opened the case; every rival cause is open (${((x.causes as unknown[]) || []).length}).`
        : `The detector's verdict opened the case; every rival cause is open (${((x.causes as unknown[]) || []).length}).`;
    case "context": return `Read the grid around the house from ${x.source === "node_context" ? "the grid graph" : S(x.source)}.`;
    case "grid_context_unavailable": return `The grid context was unavailable (${S(x.error)}); the investigation continued with less.`;
    case "inventory": return `Physical laws this grid data allows: ${((x.applicable as string[]) || []).map(lawName).join(", ") || "none"}.`;
    case "law_screen": {
      const laws = Object.entries(e).filter(([k, v]) => /^L\d+_/.test(k) && v !== "not_applicable");
      return `Physical laws checked: ${laws.map(([k, v]) => `${lawName(k)} ${S(v)}`).join(", ") || "none could be evaluated"}.`;
    }
    case "hypotheses_updated": {
      const cut = (x.eliminated as string[]) || [], sup = (x.supported as string[]) || [];
      return `Evidence ${S(x.evidence_id)} from ${S(x.source).replaceAll("_", " ")}: ${sup.length ? `supports ${list(sup)}` : ""}${sup.length && cut.length ? "; " : ""}${cut.length ? `rules out ${list(cut)}` : ""}${!sup.length && !cut.length ? "changes nothing" : ""}.`;
    }
    case "agent_turn": return `Agent turn ${S(x.n)}: ${x.tool ? toolSentence(S(x.tool), (x.args as Args) || {}) : "thought it over"}${x.ok === false ? `, refused: ${S(x.error)}` : ""}.`;
    case "agent_finished": return x.submitted ? `The agent concluded after ${S(x.turns)} turns and ${S(x.tokens)} tokens.` : `The agent could not conclude: ${S(x.unavailable)}.`;
    case "agent_unavailable": return `The model could not answer: ${S(x.reason)}.`;
    case "agent_not_finished": return `Not finished yet: ${((x.checks as string[]) || []).map(checkName).join(", ")} could still rule out ${list(x.open)}. The agent was sent back to check.`;
    case "inspection_reported": return x.finding ? `Inspection (simulated): the inspector found ${causeName(S(x.finding))}${x.confirmed ? ", which the agent had kept" : ", which the agent had ruled out or not considered"}.` : "Inspection (simulated): the inspector found nothing wrong.";
    case "belief_updated": return `The evidence weighs (estimates): ${((x.top as [string, number][]) || []).map(([k, p]) => `${k === "no_fault" ? "no fault" : causeName(k)} ${Math.round(p * 100)} %`).join(", ")}.`;
    case "model_lead_tested": return `The detector suspected ${causeName(S(x.suspect))}; the ${checkName(S(x.check))} check ${x.result === "confirmed" ? "confirmed it" : "contradicted it: a person decides"}.`;
    case "agent_recommendation": return `The agent recommended ${actionName(S(x.proposed))}: ${S(x.outcome)}, ${S(x.reason)}.`;
    case "claim_check": return x.passed ? "The agent's explanation passed the claim check." : `The claim check rejected the agent's explanation${x.repair ? ", which got one turn to correct it" : ""}.`;
    case "operator_question": return `An operator asked the agent: “${S(x.question)}”.`;
    case "plan": return x.next === "run_check" ? `Planned the ${checkName(S(x.check))} check.` : `Planned to stop: ${S(x.reason).replaceAll("_", " ")}.`;
    case "tool_call": return `Called ${S(x.tool).replaceAll("_", " ")}${x.check_id ? ` (${checkName(S(x.check_id))})` : ""}: ${S(x.status)}.`;
    case "llm_call": return `A model call (${S(x.purpose)}): ${x.accepted ? "used" : "not used"}.`;
    case "proposal": return `Wrote the proposal (${S(x.status)}): ${((x.actions as string[]) || []).map(actionName).join(", ")}.`;
    case "policy_decision": return `The policy on ${actionName(S(x.action))}: ${S(x.outcome)}, ${S(x.reason)}.`;
    case "execution_intent": return `About to apply ${actionName(S(x.action))}.`;
    case "execution_result": return `Applied ${actionName(S(x.action))}: ${S(x.state || x.status)}.`;
    case "shadow_not_executed": return `Shadow mode: ${actionName(S(x.action))} would run; nothing was executed.`;
    case "superseded": return `A newer version of the incident replaced this one (${S(x.reason).replaceAll("_", " ")}).`;
    case "more_evidence_requested": return "A person asked for more evidence.";
    case "action_rejected": return `A person rejected an action: ${S(x.reason)}.`;
    case "action_expired": return "An action expired before anyone decided.";
    case "action_approved": return `A person approved ${actionName(S(x.action))}.`;
    case "action_overridden": return `A person overrode ${actionName(S(x.action))} with another action.`;
    case "value_computed": return x.computable
      ? `Value of ${actionName(S(x.action))}: ${S(x.amount)} ${S(x.unit)}${((x.assumptions as string[]) || []).length ? ` (assumes ${(x.assumptions as string[]).join(", ")})` : ""}.`
      : `The value of ${actionName(S(x.action))} is not computable: ${S(x.reason)}.`;
    case "value_claim_check": return `The value of ${actionName(S(x.action))} failed the claim check and was dropped.`;
    case "workorder_opened": return `Work order ${S(x.work_order_id)} opened for ${actionName(S(x.action))} at ${S(x.node_id)}, due ${S(x.due)}.`;
    case "workorder_status": return `Work order ${S(x.work_order_id)} is now ${S(x.to)}${x.via === "inspection_report" ? ", closed by the inspection report" : ""}.`;
    case "effect_reverted": return "A person reverted an applied action.";
    case "outcome_reviewed": return `A person recorded the true cause: ${causeName(S(x.verified_cause))}. It can become a shared lesson.`;
    case "customer_reply": return `The customer answered: ${x.agree ? "agrees" : "does not agree"}${x.comment ? ` (“${S(x.comment)}”)` : ""}.`;
    case "watchdog_fallback": return "A stalled investigation received the safe fallback from the watchdog.";
    case "input_rejected": return `The verdict was refused: ${S(x.reason)}.`;
    case "investigation_timing": return `The automatic part took ${S(x.seconds)} s.`;
    case "card_approved": return `A lesson was approved by the ${S(x.role)}; it is not shared until it is published.`;
    case "card_published": return `A card was published by the ${S(x.role)}: sealed for the chosen sites.`;
    case "card_declined": return `A candidate card was declined by the ${S(x.role)}.`;
    case "card_revoked": return `A shared card was withdrawn: ${S(x.reason)}.`;
    case "security_alert": return `Security alert: ${S(x.alert_kind).replaceAll("_", " ")} (${S(x.severity)}).`;
    case "security_scan": return `A security scan ran: ${S(x.failed)} card(s) failed.`;
    case "security_demo": return `Demo control used: ${S(x.action).replaceAll("-", " ")}.`;
    default: return null;
  }
}
