// The audit trail of one incident, every recorded step told in words (the log itself is hash-chained on the server).
import { marker } from "./goals.js";

import { esc, causeName, lawName, checkName, actionName, toolSentence } from "./words.js";

const list = (xs) => (xs || []).map((x) => esc(causeName(x))).join(", ");

export function sentence(e) {
  switch (e.type) {
    case "hypotheses_initial": return e.source === "equipment"
      ? `The house's meter shows its own equipment, so its faults are considered too: ${list(e.causes)}.`
      : e.source === "physics" ? `A broken physical law opened the case; every rival cause is open (${(e.causes || []).length}).`
        : `The detector's verdict opened the case; every rival cause is open (${(e.causes || []).length}).`;
    case "context": return `Read the grid around the house from ${esc(e.source === "node_context" ? "the grid graph" : e.source)}${(e.gaps || []).length ? `; missing: ${esc(e.gaps.slice(0, 2).join("; "))}` : ""}.`;
    case "grid_context_unavailable": return `The grid context was unavailable (${esc(e.error)}); the investigation continued with less.`;
    case "inventory": return `Physical laws this grid data allows: ${esc((e.applicable || []).map(lawName).join(", ") || "none")}.`;
    case "law_screen": {
      const laws = Object.entries(e).filter(([k, v]) => /^L\d+_/.test(k) && v !== "not_applicable");
      return `Physical laws checked: ${laws.map(([k, v]) => `${esc(lawName(k))} ${esc(v)}`).join(", ") || "none could be evaluated"}.`;
    }
    case "hypotheses_updated": {
      const cut = e.eliminated || [], sup = e.supported || [];
      return `Evidence ${esc(e.evidence_id || "")} from ${esc(String(e.source || "").replaceAll("_", " "))}: ${sup.length ? `supports ${list(sup)}` : ""}${sup.length && cut.length ? "; " : ""}${cut.length ? `rules out ${list(cut)}` : ""}${!sup.length && !cut.length ? "changes nothing" : ""}.`;
    }
    case "agent_turn": return `Agent turn ${esc(e.n)}: ${e.tool ? toolSentence(e.tool, e.args || {}) : "thought it over"}${e.ok === false ? `, refused: ${esc(e.error)}` : ""}.`;
    case "agent_finished": return e.submitted ? `The agent concluded after ${esc(e.turns)} turns and ${esc(e.tokens)} tokens.` : `The agent could not conclude: ${esc(e.unavailable)}.`;
    case "agent_unavailable": return `The model could not answer: ${esc(e.reason)}.`;
    case "agent_not_finished": return `Not finished yet: ${(e.checks || []).map((x) => esc(checkName(x))).join(", ")} could still rule out ${list(e.open)}. The agent was sent back to check.`;
    case "inspection_reported": return e.finding ? `Inspection (simulated): the inspector found ${esc(causeName(e.finding))}${e.confirmed ? ", which the agent had kept" : ", which the agent had ruled out or not considered"}.` : "Inspection (simulated): the inspector found nothing wrong.";
    case "belief_updated": return `The evidence weighs (estimates): ${(e.top || []).map(([k, p]) => `${esc(k === "no_fault" ? "no fault" : causeName(k))} ${Math.round(p * 100)} %`).join(", ")}${e.source === "detector" ? ", from the detector's own probabilities" : ` after ${esc(checkName(e.source))}`}.`;
    case "model_lead_tested": return `The detector suspected ${esc(causeName(e.suspect))}; the ${esc(checkName(e.check))} check ${e.result === "confirmed" ? "confirmed it" : "contradicted it: a person decides"}.`;
    case "agent_recommendation": return `The agent recommended ${esc(actionName(e.proposed))}: ${esc(e.outcome)}, ${esc(e.reason)}.`;
    case "claim_check": return e.passed ? "The agent's explanation passed the claim check." : `The claim check rejected the agent's explanation${e.repair ? ", which got one turn to correct it" : ""}.`;
    case "operator_question": return `An operator asked the agent: “${esc(e.question)}”.`;
    case "plan": return e.next === "run_check" ? `Planned the ${esc(checkName(e.check))} check.` : `Planned to stop: ${esc(String(e.reason || "").replaceAll("_", " "))}.`;
    case "tool_call": return `Called ${esc(String(e.tool).replaceAll("_", " "))}${e.check_id ? ` (${esc(checkName(e.check_id))})` : ""}: ${esc(e.status)}.`;
    case "llm_call": return `A model call (${esc(e.purpose)}): ${e.accepted ? "used" : "not used"}.`;
    case "proposal": return `Wrote the proposal (${esc(e.status)}): ${esc((e.actions || []).map(actionName).join(", "))}.`;
    case "policy_decision": return `The policy on ${esc(actionName(e.action))}: ${esc(e.outcome)}, ${esc(e.reason)}.`;
    case "execution_intent": return `About to apply ${esc(actionName(e.action))}.`;
    case "execution_result": return `Applied ${esc(actionName(e.action))}: ${esc(e.state || e.status || "")}.`;
    case "shadow_not_executed": return `Shadow mode: ${esc(actionName(e.action))} would run; nothing was executed.`;
    case "superseded": return `A newer version of the incident replaced this one (${esc(String(e.reason || "").replaceAll("_", " "))}).`;
    case "more_evidence_requested": return "A person asked for more evidence.";
    case "action_rejected": return `A person rejected an action: ${esc(e.reason)}.`;
    case "action_expired": return "An action expired before anyone decided.";
    case "action_approved": return `A person approved ${esc(actionName(e.action))}.`;
    case "action_overridden": return `A person overrode ${esc(actionName(e.action))} with another action.`;
    case "value_computed": return e.computable
      ? `Value of ${esc(actionName(e.action))}: ${esc(e.amount)} ${esc(e.unit)}${(e.assumptions || []).length ? ` (assumes ${esc(e.assumptions.join(", "))})` : ""}, from ${esc((e.evidence_ids || []).join(", "))}.`
      : `The value of ${esc(actionName(e.action))} is not computable: ${esc(e.reason)}.`;
    case "value_claim_check": return `The value of ${esc(actionName(e.action))} failed the claim check and was dropped: ${esc((e.failures || []).join("; "))}.`;
    case "workorder_opened": return `Work order ${esc(e.work_order_id)} opened for ${esc(actionName(e.action))} at ${esc(e.node_id)}, due ${esc(e.due)}.`;
    case "workorder_status": return `Work order ${esc(e.work_order_id)} is now ${esc(e.to)}${e.via === "inspection_report" ? ", closed by the inspection report" : ""}.`;
    case "effect_reverted": return "A person reverted an applied action.";
    case "outcome_reviewed": return "A reviewed outcome was recorded; it can become a shared lesson.";
    case "watchdog_fallback": return "A stalled investigation received the safe fallback from the watchdog.";
    case "input_rejected": return `The verdict was refused: ${esc(e.reason)}.`;
    case "input_salvaged": return `Unusable parts of the verdict were dropped and named: ${esc((e.gaps || []).slice(0, 2).join("; "))}.`;
    case "certificate_ignored": return `Past cases were not used (${esc(e.reason)}).`;
    case "checkpoints_pruned": return `Maintenance pruned ${esc(e.count)} finished checkpoints.`;
    case "investigation_timing": return `The automatic part took ${esc(e.seconds)} s.`;
    default: return null;
  }
}

export function trailHtml(events) {
  const rows = (events || []).map((e) => [e, sentence(e)]).filter(([, s]) => s);
  if (!rows.length) return "";
  return `<details class="trail"><summary>The audit trail (${rows.length} recorded steps) ${marker(2)}</summary>
    <ol class="list">${rows.map(([e, s]) => `<li><span class="note">${esc(String(e.ts || "").slice(11, 19))}</span> ${s}</li>`).join("")}</ol></details>`;
}
