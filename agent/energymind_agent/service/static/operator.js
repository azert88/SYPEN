// Operator console: reads the agent's operator API; decisions go to the approval service through the agent, signed by
// the operator's own key. Nothing here decides: the page only shows evidence and sends a person's decision.
"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let selected = null;

function key() {
  try { return sessionStorage.getItem("op-key") || ""; } catch { return ""; }
}
$("key").addEventListener("change", (e) => {
  try { sessionStorage.setItem("op-key", e.target.value.trim()); } catch { /* storage may be blocked */ }
  loadQueue();
});
$("key").value = key();

async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { "X-API-Key": key(), "Content-Type": "application/json" } });
  if (!r.ok) throw new Error(`${r.status}: ${(await r.text()).slice(0, 200)}`);
  return r.json();
}

function statePill(state, proposal) {
  if (state === "awaiting_approval") return '<span class="pill warn">waiting for you</span>';
  if (proposal === "unresolved" || proposal === "fallback") return `<span class="pill bad">${esc(proposal)}</span>`;
  if (state === "closed") return '<span class="pill ok">closed</span>';
  return `<span class="pill muted">${esc(state)}</span>`;
}

// who opened the case: a broken physical law, the detector, or both (the page only shows it; the engine decided)
const ORIGINS = { physics: "physics", both: "physics + model", model: "model only" };
function originBadge(origin) {
  const o = ORIGINS[origin] ? origin : "model";
  return `<span class="pill origin-${o}" title="who opened this case">${ORIGINS[o]}</span>`;
}

// a case opened by physics alone has no detector verdict: say so instead of printing a label and a confidence it lacks
function scoreLine(label, confidence) {
  if (!label) return "no detector score";
  return `${esc(label)} · confidence ${confidence != null ? (confidence * 100).toFixed(0) + " %" : "?"}`;
}

async function loadQueue() {
  if (!key()) return;
  try {
    const rows = await api("/v1/operator/queue");
    $("conn").textContent = "connected"; $("conn").className = "pill ok";
    $("queue").innerHTML = rows.length ? rows.map((x) => `
      <li tabindex="0" data-id="${esc(x.investigation_id)}" class="${x.investigation_id === selected ? "sel" : ""}">
        <div class="row-top"><strong>${esc(x.node)}</strong>${statePill(x.state, x.proposal_status)}</div>
        <div class="sub">${originBadge(x.origin)} ${scoreLine(x.label, x.confidence)}
          ${x.laws && x.laws.status === "ok" ? ` · laws ${x.laws.violated} violated / ${x.laws.verified} held` : ""}</div>
        <div class="sub">${esc(x.incident_id)} v${x.version} · ${esc(x.updated_at.slice(0, 16).replace("T", " "))}</div>
      </li>`).join("") : '<li class="empty">No incident.</li>';
    for (const li of $("queue").querySelectorAll("li[data-id]")) {
      const open = () => { selected = li.dataset.id; loadQueue(); loadDetail(); };
      li.addEventListener("click", open);
      li.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
    }
  } catch (e) {
    $("conn").textContent = "key refused or service down"; $("conn").className = "pill bad";
  }
}

function lawRows(report, notCheckable) {
  const out = [];
  for (const x of (report && report.results) || []) {
    if (x.status === "not_applicable") continue;
    const ch = x.check, unit = ch.unit && ch.unit !== "1" ? " " + ch.unit : "";
    out.push(`<tr><td>${esc(x.law_id)}</td><td><span class="pill ${x.status === "verified" ? "ok" : "bad"}">${esc(x.status)}</span></td>
      <td class="num">${esc(ch.observed)}${esc(unit)}</td><td class="num">${esc(ch.expected_lo)} … ${esc(ch.expected_hi)}${esc(unit)}</td>
      <td class="sub">${esc(ch.note)}</td></tr>`);
  }
  for (const [law, missing] of Object.entries(notCheckable || {})) {
    out.push(`<tr><td>${esc(law)}</td><td><span class="pill na">not checkable</span></td><td colspan="3" class="sub">${esc(missing.join("; "))}</td></tr>`);
  }
  return out.join("");
}

function attributionBlock(a) {
  // the ML owner's SHAP/LIME: what moved the MODEL, shown after the physics and never as a cause (report 7.3)
  if (!a || !a.items || !a.items.length) return "";
  const max = Math.max(...a.items.map(([, x]) => Math.abs(x))) || 1;
  const rows = a.items.map(([f, x]) => `<tr><td>${esc(f)}</td><td class="num">${x > 0 ? "+" : ""}${esc(x)}</td>
    <td><span class="bar ${x >= 0 ? "pos" : "neg"}" style="width:${Math.round(100 * Math.abs(x) / max)}%"></span></td></tr>`).join("");
  const meta = [a.method || "method not stated", a.fidelity != null ? "fidelity " + a.fidelity : "",
    a.background ? "relative to " + a.background : "", a.source === "posted" ? "arrived after the verdict" : ""].filter(Boolean);
  return `<h3>Model behaviour <span class="sub">(not a physical cause)</span></h3>
    <div class="sub">${meta.map(esc).join(" · ")}</div>
    <div class="scroll"><table class="attr"><tbody>${rows}</tbody></table></div>
    ${a.limits && a.limits.length ? `<div class="sub">Limits: ${a.limits.map(esc).join("; ")}</div>` : ""}`;
}

function causes(hyps) {
  const cls = { supported: "warn", open: "muted", eliminated: "ok" };
  return hyps.map((h) => `<span class="pill ${cls[h.status]}" title="${esc((h.status === "eliminated" ? h.contradicting_evidence_ids : h.supporting_evidence_ids).join(", "))}">
    ${esc(h.kind)}${h.channel ? ":" + esc(h.channel) : ""} · ${esc(h.status)}</span>`).join("");
}

async function loadDetail() {
  if (!selected) return;
  const d = await api(`/v1/operator/investigations/${encodeURIComponent(selected)}`);
  const res = d.resource, p = res.proposal, v = d.verdict || {};
  const pending = new Set(res.pending_approval_action_hashes);
  const actions = p ? p.proposed_actions.map((a) => {
    const dec = (d.decisions[a.action_hash] || {}).outcome;
    const done = d.executed.includes(a.action_hash);
    const others = p.proposed_actions.filter((b) => b.action_hash !== a.action_hash);
    return `<div class="action"><strong>${esc(a.action)}</strong> on ${esc(a.scope.node_id)} ${esc((a.scope.channels || []).join(", "))}
      · policy: ${esc(dec || "-")} ${done ? '<span class="pill ok">executed</span>' : ""}
      <div class="sub">${esc(a.rationale)} · expires ${esc(a.expires_at || "")}</div>
      ${pending.has(a.action_hash) ? `<div class="controls">
        <button class="primary" data-d="approved" data-h="${a.action_hash}">Approve</button>
        <button data-d="rejected" data-h="${a.action_hash}">Reject</button>
        <button data-d="more_evidence" data-h="${a.action_hash}">Ask for more evidence</button>
        ${others.length ? `<button data-d="overridden" data-h="${a.action_hash}">Replace with</button>
          <select id="ov-${a.action_hash}">${others.map((b) => `<option value="${b.action_hash}">${esc(b.action)}</option>`).join("")}</select>` : ""}
      </div><textarea id="why-${a.action_hash}" placeholder="Reason (required to reject or replace)"></textarea>
      <div class="msg" id="msg-${a.action_hash}"></div>` : ""}</div>`;
  }).join("") : "";
  $("detail").innerHTML = `
    <h2>${esc(v.node_id)} · ${esc(res.incident_id)} v${res.incident_version} ${statePill(res.state, p && p.status)}</h2>
    <div class="sub">${originBadge(d.origin)} ${v.label
      ? `Verdict: ${esc(v.label)}, confidence ${v.confidence != null ? (v.confidence * 100).toFixed(1) + " %" : "?"} (copied from the detector)`
      : "no detector score"} · context: ${esc(d.context_source)}${p ? " · escalation: " + esc(p.escalation_reason) : ""}</div>
    <h3>Causes</h3><div class="causes">${p ? causes(p.hypotheses) : ""}</div>
    <h3>Physical laws</h3><div class="scroll"><table><thead><tr><th>Law</th><th>Result</th><th>Observed</th><th>Expected</th><th>Detail</th></tr></thead>
      <tbody>${lawRows(d.law_report, d.laws_not_checkable) || '<tr><td colspan="5" class="sub">No law screen ran.</td></tr>'}</tbody></table></div>
    ${attributionBlock(d.attribution)}
    <h3>Checks</h3><div class="sub">${d.checks_run.map((x) => esc(x.check_id) + ": " + esc(x.outcome)).join(" · ") || "none"}</div>
    <h3>Explanation</h3><pre class="expl">${esc(p ? p.explanation.text : "")}</pre>
    <div class="sub">Written by ${esc(p ? p.explanation.generator : "")}; claims checked: ${esc(p ? p.explanation.claim_check : "")}</div>
    ${[...d.input_gaps, ...d.context_gaps].length ? `<h3>Data the agent could not use</h3><div class="sub">${[...d.input_gaps, ...d.context_gaps].map(esc).join("<br>")}</div>` : ""}
    <h3>Proposed actions</h3>${actions || '<div class="sub">None.</div>'}`;
  for (const b of $("detail").querySelectorAll("button[data-d]")) b.addEventListener("click", () => decide(b.dataset.h, b.dataset.d, p));
}

async function decide(hash, decision, p) {
  const why = $("why-" + hash).value.trim(), msg = $("msg-" + hash);
  if ((decision === "rejected" || decision === "overridden") && !why) { msg.textContent = "Write the reason first."; msg.className = "msg bad"; return; }
  let override = null;
  if (decision === "overridden") override = p.proposed_actions.find((a) => a.action_hash === $("ov-" + hash).value);
  try {
    await api("/v1/operator/decisions", { method: "POST", body: JSON.stringify({ investigation_id: selected, action_hash: hash, decision, reason: why, override_action: override }) });
    msg.textContent = "Decision recorded by the approval service."; msg.className = "msg ok";
    setTimeout(() => { loadQueue(); loadDetail(); }, 800);
  } catch (e) { msg.textContent = "Not recorded: " + e.message; msg.className = "msg bad"; }
}

loadQueue();
setInterval(() => { loadQueue(); if (selected) loadDetail().catch(() => {}); }, 5000);
