// The incident rail: every investigation, newest first, with where it stands. Refreshed when the stream says so.

import { get } from "./api.js";
import { esc, ago } from "./words.js";

const WORKING = new Set(["evidence_received", "investigating", "retrieving", "proposing", "policy_evaluated"]);

export function phaseOf(row) {
  if (WORKING.has(row.state)) return "investigating";
  if (row.state === "awaiting_approval") return "person";
  if (row.state === "closed") return "closed";
  if (row.state === "superseded") return "superseded";
  return row.proposal_status === "fallback" ? "fallback" : "closed";
}

const PHASE_TEXT = { investigating: "The agent is investigating", person: "Waiting for a person",
  closed: "Closed", superseded: "Replaced by a newer version", fallback: "Flagged, the agent could not conclude" };

export function createRail(list, empty, { onSelect }) {
  let rows = [], selected = null;

  const render = () => {
    const shown = rows.filter((r) => r.state !== "superseded" || r.investigation_id === selected);
    empty.hidden = shown.length > 0;
    list.innerHTML = shown.map((r) => `<li><button class="incident" data-id="${esc(r.investigation_id)}"
        data-phase="${phaseOf(r)}" aria-current="${r.investigation_id === selected}">
      <span class="dot" aria-hidden="true"></span>
      <span class="who">${esc(r.node || r.incident_id)}${(r.nodes || []).length > 1 ? ` and ${r.nodes.length - 1} more` : ""}</span>
      <span class="what">${esc(PHASE_TEXT[phaseOf(r)])}${r.llm_calls ? `, ${esc(r.llm_calls)} agent turn${r.llm_calls === 1 ? "" : "s"}` : ""}. ${esc(ago(r.updated_at))}</span>
      </button></li>`).join("");
    list.querySelectorAll("button.incident").forEach((b) => b.onclick = () => onSelect(b.dataset.id));
  };

  return {
    rows: () => rows,
    select(id) { selected = id; render(); },
    async refresh() {
      rows = await get("/v1/platform/incidents");
      render();
      return rows;
    },
  };
}
