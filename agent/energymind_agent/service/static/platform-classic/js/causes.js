// The causes board: every cause still in play, grouped by who would be at fault. A cause moves only when the system
// applies evidence (the audit's hypotheses_updated); the agent's words never move one.

import { FAMILIES, causeName, esc } from "./words.js";

export function newCauses() { return new Map(); }

export function applyEvent(model, e) {
  const moved = [];
  if (e.type === "hypotheses_initial") {
    for (const c of e.causes || []) if (!model.has(c)) model.set(c, { status: "open", ev: null });
  } else if (e.type === "hypotheses_updated") {
    for (const c of e.still_open || []) if (!model.has(c)) model.set(c, { status: "open", ev: null });
    for (const c of e.supported || []) { model.set(c, { status: "supported", ev: e.evidence_id }); moved.push(c); }
    for (const c of e.eliminated || []) { model.set(c, { status: "eliminated", ev: e.evidence_id }); moved.push(c); }
  }
  return moved;
}

export function fromProposal(model, hypotheses) {
  for (const h of hypotheses || []) {
    const name = h.channel ? `${h.kind}:${h.channel}` : h.kind;
    const ev = h.status === "eliminated" ? (h.contradicting_evidence_ids || []).at(-1)
      : (h.supporting_evidence_ids || []).at(-1);
    model.set(name, { status: h.status, ev: ev || null });
  }
}

export function renderCauses(node, model, families, moved = []) {
  if (!model.size) {
    node.innerHTML = `<div class="causes-head"><h2>Possible causes</h2></div>
      <p class="causes-empty">The causes appear when an investigation opens.</p>`;
    return;
  }
  const groups = new Map(FAMILIES.map(([f]) => [f, []]));
  for (const [name, c] of model) {
    let fam = families[name.split(":")[0]] || "measurement";
    if (fam === "model") fam = "measurement";
    (groups.get(fam) || groups.get("measurement")).push([name, c]);
  }
  const rank = { supported: 0, open: 1, eliminated: 2 };
  const counts = [...model.values()].reduce((a, c) => ({ ...a, [c.status]: (a[c.status] || 0) + 1 }), {});
  node.innerHTML = `
    <div class="causes-head"><h2>Possible causes</h2>
      <p>${counts.supported || 0} supported by evidence, ${counts.open || 0} still open, ${counts.eliminated || 0} ruled out</p></div>
    <div class="families">${FAMILIES.map(([f, title]) => `
      <div class="family"><h3>${esc(title)}</h3><ul>${(groups.get(f) || [])
        .sort((a, b) => rank[a[1].status] - rank[b[1].status] || a[0].localeCompare(b[0]))
        .map(([name, c]) => `<li class="cause${moved.includes(name) ? " moved" : ""}" data-status="${c.status}"
            title="${c.status === "open" ? "Not decided by the evidence yet" : `${c.status === "supported" ? "Supported" : "Ruled out"} by ${esc(c.ev)}`}">
            <span>${esc(causeName(name))}</span>${c.status !== "open" ? `<span class="ev">${c.status === "supported" ? "supported" : "ruled out"}</span>` : ""}</li>`).join("")
        || `<li class="causes-empty" style="font-size:12.5px">none considered</li>`}</ul></div>`).join("")}
    </div>`;
}
