// EnergyMind test bench console: plain JS, no build step. Everything shown comes from the running service.
const $ = (id) => document.getElementById(id);
const STEPS = ["validate", "context", "assess", "investigate", "propose", "policy", "dispatch", "await"];
let current = null, examples = [], history = [], streamAbort = null;

function key() { return $("key").value.trim(); }
try { $("key").value = localStorage.getItem("em_tb_key") || ""; } catch (e) {}
$("key").addEventListener("change", () => { try { localStorage.setItem("em_tb_key", key()); } catch (e) {} boot(); });

async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { "Content-Type": "application/json", "X-API-Key": key(), ...(opts.headers || {}) } });
  const text = await r.text();
  let body; try { body = JSON.parse(text); } catch (e) { body = text; }
  if (!r.ok) throw new Error(`${r.status}: ${typeof body === "string" ? body : JSON.stringify(body.detail || body)}`);
  return body;
}
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---------------------------------------------------------------- graph
function drawGraph(active, doneUpTo) {
  const svg = $("graph");
  const w = 70, gap = 8, y = 40;
  let html = '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" opacity=".4"/></marker></defs>';
  STEPS.forEach((s, i) => {
    const x = 6 + i * (w + gap);
    const cls = s === active ? "active" : (i <= doneUpTo ? "done" : "");
    html += `<g class="node ${cls}"><rect x="${x}" y="${y}" width="${w}" height="40"></rect><text x="${x + w / 2}" y="${y + 20}" font-size="10">${s.replace("_", " ")}</text></g>`;
    if (i < STEPS.length - 1) html += `<line class="edge" x1="${x + w}" y1="${y + 20}" x2="${x + w + gap}" y2="${y + 20}"></line>`;
  });
  html += `<text x="430" y="18" text-anchor="middle" fill="currentColor" opacity=".6" font-size="11">validate → node context → what can be checked → physical laws → plan ⇄ act (≤ 3 diagnostics) → retrieve → propose → policy → dispatch → await a human</text>`;
  svg.innerHTML = html;
}

// ---------------------------------------------------------------- boot
async function boot() {
  drawGraph(null, -1);
  if (!key()) return;
  try {
    examples = await api("/v1/testbench/examples");
    $("examples").innerHTML = examples.map((e, i) => `<option value="${i}">${esc(e.name)}</option>`).join("");
    if (examples.length && !$("spec").value) $("spec").value = JSON.stringify(examples[0].body, null, 2);
    refreshRuns();
  } catch (e) { $("spec").value = `// ${e.message}`; }
}
$("examples").addEventListener("change", () => { $("spec").value = JSON.stringify(examples[+$("examples").value].body, null, 2); });
$("schemas").addEventListener("click", async () => { $("spec").value = JSON.stringify(await api("/v1/testbench/schemas"), null, 2); });

async function refreshRuns() {
  const runs = await api("/v1/testbench/runs");
  $("runs").innerHTML = runs.reverse().map((r) => `<li data-id="${r.run_id}" class="${r.run_id === current ? "sel" : ""}">${esc(r.run_id)} · ${esc(r.kind)} · ${esc(r.status)}</li>`).join("");
  $("runs").querySelectorAll("li").forEach((li) => li.addEventListener("click", () => open(li.dataset.id)));
}

$("run").addEventListener("click", async () => {
  let body;
  try { body = JSON.parse($("spec").value); } catch (e) { alert("The input is not valid JSON: " + e.message); return; }
  try {
    const r = await api("/v1/testbench/runs", { method: "POST", body: JSON.stringify(body) });
    open(r.run_id);
  } catch (e) { alert(e.message); }
});

// ---------------------------------------------------------------- a run
async function open(runId) {
  current = runId;
  $("runId").textContent = runId;
  $("timeline").innerHTML = ""; $("truth").textContent = ""; $("travelOut").textContent = "";
  if (streamAbort) streamAbort.abort();
  streamAbort = new AbortController();
  refreshRuns();
  const r = await fetch(`/v1/testbench/runs/${runId}/events`, { headers: { "X-API-Key": key() }, signal: streamAbort.signal });
  const reader = r.body.getReader(); const dec = new TextDecoder(); let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
      const ev = (chunk.match(/^event: (.*)$/m) || [])[1]; const data = (chunk.match(/^data: (.*)$/m) || [])[1];
      if (!data) continue;
      const obj = JSON.parse(data);
      if (ev === "step") addStep(obj);
      if (ev === "state") renderState(obj);
      if (ev === "done") { renderRun(); loadHistory(); refreshRuns(); }
    }
  }
}

function describe(e) {
  switch (e.kind) {
    case "scenario": return `Scenario: <b>${esc(e.fault.type)}</b> (severity ${e.fault.severity}) on ${esc(e.house)} at ${esc(e.at)}`;
    case "mounted": return `Real incident built on the dataset and mounted on the feeder service (${e.verdicts} verdict(s))`;
    case "verdict": return `Detector verdict for ${esc(e.node)}: <b>${esc(e.label)}</b>, confidence ${e.confidence}, channels ${esc((e.channels || []).join(", "))}`;
    case "investigation": return `Investigation ${esc(e.thread)} accepted (incident ${esc(e.incident)} v${e.version})`;
    case "tool_call": return `Tool <b>${esc(e.tool)}</b> → ${esc(e.status)}${e.evidence_id ? " · evidence " + esc(e.evidence_id) : ""}${e.error ? " · " + esc(e.error) : ""}`;
    case "llm_call": return `LLM <b>${esc(e.purpose)}</b> (${esc(e.model || "no answer")}) → ${e.accepted ? "accepted" : "rejected"}${e.prompt_tokens ? ` · ${e.prompt_tokens + e.completion_tokens} tokens` : ""}${e.why ? " · " + esc(e.why) : ""}`;
    case "proposal": return `Proposal written: <b>${esc(e.status)}</b>`;
    case "policy_decision": return `Policy: <b>${esc(e.action)}</b> → ${esc(e.outcome)}`;
    case "execution_intent": return `Execution intent: ${esc(e.action)}`;
    case "execution_result": return `Executed: <b>${esc(e.action)}</b> → ${esc(e.state || "")} ${esc(e.detail || "")}`;
    case "decision": return `Human decision: <b>${esc(e.decision)}</b> (HTTP ${e.status})`;
    case "chaos": return e.service && e.down === false
      ? (e.restored ? `Chaos test over: the <b>${esc(e.service)}</b> service is back on`
                    : `<span class="warn-text">⚠ The <b>${esc(e.service)}</b> service could NOT be switched back on: later runs will see it down</span>`)
      : e.service
      ? `<span class="warn-text">⚠ Chaos test: the <b>${esc(e.service)}</b> service is switched OFF on purpose for this run. The agent cannot read context, laws or checks from it, so it must stay safe with almost nothing: expect every cause to stay open.</span>`
      : `<span class="warn-text">⚠ Chaos test: LLM ${esc(e.llm)}. Ordering and wording fall back to the rules and templates.</span>`;
    case "hypotheses_initial": return `Starting causes from the verdict (${esc(e.label)}, ${e.confidence}): <b>${(e.causes || []).length}</b> open: ${esc((e.causes || []).join(", "))}`;
    case "context": return `Node context from <b>${esc(e.source)}</b>${e.snapshot ? " · snapshot " + esc(e.snapshot) : ""}${(e.gaps || []).length ? ` · <span class="warn-text">could not use: ${esc(e.gaps.join("; "))}</span>` : ""}`;
    case "grid_context_unavailable": return `<span class="warn-text">Grid context unavailable (${esc(e.error)}): working from the verdict alone</span>`;
    case "input_salvaged": return `Verdict parts dropped as invalid (named, never invented): ${esc((e.gaps || []).join("; "))}`;
    case "inventory": return (e.applicable || []).length
      ? `Physical laws this context allows: <b>${esc(e.applicable.join(", "))}</b>`
      : `<span class="warn-text">No physical law can be checked with what arrived (the proposal will say what is missing)</span>`;
    case "agent_turn": return e.tool ? `Agent turn ${e.n}: <code>${esc(e.tool)}</code> → ${e.ok ? "ok" : esc(String(e.error || "error").slice(0, 100))}${e.evidence_id ? ` (${esc(e.evidence_id)})` : ""}` : `Agent turn ${e.n}: thinks aloud`;
    case "agent_finished": return e.submitted ? `The agent concluded after ${e.turns} turns (${e.tokens} tokens)` : `Agent unavailable: ${esc(e.unavailable || "")}`;
    case "agent_unavailable": return `The LLM could not answer: ${esc(e.reason || "")}`;
    case "agent_not_finished": return `Not finished yet: <code>${esc((e.checks || []).join(", "))}</code> could still rule out ${esc((e.open || []).join(", "))}`;
    case "belief_updated": return `Weighed after <code>${esc(e.source)}</code>: ${esc((e.top || []).map(([k, p]) => `${k} ${Math.round(p * 100)}%`).join(", "))}`;
    case "model_lead_tested": return `The detector's suspect <code>${esc(e.suspect)}</code> was tested by <code>${esc(e.check)}</code>: ${esc(e.result)}`;
    case "agent_recommendation": return `The agent recommends <code>${esc(e.proposed)}</code>: ${esc(e.outcome)} (${esc(e.reason || "")})`;
    case "claim_check": return e.passed ? "Explanation passed the claim checker" : `Claim checker rejected the agent's explanation${e.repair ? " (one repair turn)" : ""}`;
    case "operator_question": return `An operator asked the agent: ${esc(e.question || "")}`;
    case "law_screen": {
      const laws = Object.entries(e).filter(([k]) => /^L\d+_/.test(k));
      const mark = { verified: "held", violated: "VIOLATED", not_applicable: "n/a" };
      return `Law screen (evidence ${esc(e.evidence_id)}): ${laws.map(([k, v]) => `${esc(k)} <b>${mark[v] || esc(v)}</b>`).join(" · ")}`;
    }
    case "hypotheses_updated": return `<b>${esc(e.source)}</b> → ${esc(e.outcome || "")}${(e.eliminated || []).length ? ` · ruled out <b>${esc(e.eliminated.join(", "))}</b>` : ""}${(e.supported || []).length ? ` · supported <b>${esc(e.supported.join(", "))}</b>` : ""}${!(e.eliminated || []).length && !(e.supported || []).length ? " · changed nothing" : ""} · ${(e.still_open || []).length} cause(s) still open`;
    case "plan": return e.next === "run_check"
      ? `Plan: run <b>${esc(e.check)}</b> (chosen by ${esc(e.chosen_by)}): ${esc(e.reason)} · ${e.checks_left} diagnostic(s) left`
      : e.next === "simulate" ? `Plan: <b>simulate</b>: ${esc(e.reason)}`
      : `Plan: <b>stop</b>: ${esc(e.reason)}${(e.still_open || []).length ? " · still open: " + esc(e.still_open.join(", ")) : ""}`;
    case "input_rejected": return `<span class="warn-text">Verdict rejected (${esc(e.reason)}): outside this agent's scope</span>`;
    case "certificate_ignored": return `Retrieval certificate ignored (${esc(e.reason)}): past cases not used as hints`;
    case "shadow_not_executed": return `Shadow mode: <b>${esc(e.action)}</b> would be ${esc(e.authority)}, recorded but NOT executed`;
    case "action_approved": return `A person approved ${esc(e.action)}`;
    case "action_overridden": return `A person overrode ${esc(e.action)} with another action`;
    case "value_computed": return e.computable ? `Value of ${esc(e.action)}: ${esc(e.amount)} ${esc(e.unit)}` : `Value of ${esc(e.action)} not computable: ${esc(e.reason)}`;
    case "value_claim_check": return `<span class="warn-text">Value of ${esc(e.action)} failed the claim check and was dropped</span>`;
    case "workorder_opened": return `Work order ${esc(e.work_order_id)} opened for ${esc(e.action)} at ${esc(e.node_id)}`;
    case "action_expired": return `<span class="warn-text">Action ${esc((e.action_hash || "").slice(0, 10))} expired before a decision: nothing executed</span>`;
    case "more_evidence_requested": return `Operator ${esc(e.operator_id)} asked for more evidence: ${esc(e.reason || "")}. The agent investigates again`;
    case "superseded": return `Approval refused: ${esc((e.reason || "").replaceAll("_", " "))}. A new incident version is required`;
    case "watchdog_fallback": return `<span class="warn-text">Watchdog: the investigation stalled, the agent resumed it from its last checkpoint</span>`;
    case "checkpoints_pruned": return `Maintenance: ${e.count} finished investigation checkpoint(s) pruned`;
    case "investigation_timing": return `Investigation finished its automatic part in ${e.seconds} s → ${esc(e.state)}`;
    default: return `${esc(e.kind)}`;
  }
}
function addStep(e) {
  const li = document.createElement("li");
  li.className = "k-" + e.kind;
  const t = (e.t || "").slice(11, 19);
  li.innerHTML = `<span class="t">${esc(t)}</span>${describe(e)}<details><summary class="muted">details</summary><pre>${esc(JSON.stringify(e, null, 1))}</pre></details>`;
  $("timeline").appendChild(li);
  li.scrollIntoView({ block: "nearest" });
}

function renderState(s) {
  const st = $("status");
  st.textContent = s.status; st.className = "pill " + ({ done: "ok", awaiting_approval: "warn", error: "bad" }[s.status] || "");
  const inv = (s.investigations || [])[0];
  if (!inv) return;
  const stepName = inv.step === "done" ? null : inv.step;
  const idx = inv.step === "done" ? STEPS.length - 1 : STEPS.indexOf(inv.step) - 1;
  drawGraph(s.status === "awaiting_approval" ? "await" : stepName, idx);
  $("metrics").innerHTML = [["checks", `${inv.checks_used} / 3`], ["LLM calls", inv.llm_calls], ["state", inv.state],
    ["topology", inv.topology_snapshot_id || "–"]].map(([k, v]) => `<div class="metric"><b>${esc(v)}</b><span>${k}</span></div>`).join("");
  board(inv.hypotheses || []);
  proposal(s.investigations);
}

function board(hyps) {
  const lanes = { open: [], supported: [], eliminated: [] };
  hyps.forEach((h) => (lanes[h.status] || lanes.open).push(h));
  $("board").innerHTML = Object.entries(lanes).map(([k, xs]) => `<div class="lane"><h3>${k} (${xs.length})</h3>${xs.map((h) =>
    `<div class="card ${h.status}">${esc(h.kind)}${h.channel ? ":" + esc(h.channel) : ""}<div class="ev">${esc([...(h.supporting_evidence_ids || []).map((x) => "+" + x), ...(h.contradicting_evidence_ids || []).map((x) => "−" + x)].join(" "))}</div></div>`).join("")}</div>`).join("");
}

function proposal(invs) {
  $("proposal").innerHTML = (invs || []).map((inv) => {
    const p = inv.proposal;
    if (!p) return `<p class="muted">${esc(inv.thread)}: investigating…</p>`;
    const acts = p.actions.map((a) => `<div class="action ${a.pending ? "pending" : ""}">
      <b>${esc(a.action)}</b> on ${esc(a.node)} ${a.channels.length ? "(" + esc(a.channels.join(",")) + ")" : ""}
      · policy: <b>${esc(a.decision || "–")}</b> ${a.executed ? '<span class="pill ok">executed</span>' : ""} ${a.pending ? '<span class="pill warn">waiting for a human</span>' : ""}
      <div class="muted">${esc(a.rationale)}</div><div class="h">${esc(a.action_hash)}</div>
      ${a.pending ? `<div class="row"><button class="ok" onclick="decide('${a.action_hash}','approved')">Approve</button>
        <button class="bad" onclick="decide('${a.action_hash}','rejected')">Reject</button>
        <button onclick="decide('${a.action_hash}','more_evidence')">More evidence</button></div>` : ""}</div>`).join("");
    const ex = p.explanation;
    return `<p><span class="pill">${esc(p.status)}</span> escalation: <b>${esc(p.escalation_reason)}</b>
      ${p.recommended_check ? " · recommended: <b>" + esc(p.recommended_check) + "</b>" : ""}
      · detector ${esc(p.verdict_label)} ${p.confidence} (copied)</p>
      <div class="expl">${esc(ex.text)}</div>
      <p class="muted">explanation by <b>${esc(ex.generator)}</b>${ex.llm_model ? " (" + esc(ex.llm_model) + ")" : ""}, claim check <b>${esc(ex.claim_check)}</b>
      ${p.retrieved_case_ids.length ? " · past cases (hints): " + esc(p.retrieved_case_ids.join(", ")) : ""}</p>${acts}`;
  }).join("<hr>");
}

async function decide(hash, decision) {
  let reason = "";
  if (decision !== "approved") { reason = prompt("Reason (mandatory for a rejection):") || ""; if (decision === "rejected" && !reason) return; }
  try {
    const r = await api(`/v1/testbench/runs/${current}/decision`, { method: "POST",
      body: JSON.stringify({ kind: "decision", run_id: current, action_hash: hash, decision, reason }) });
    addStep({ kind: "decision", decision, status: r.status, t: new Date().toISOString() });
    setTimeout(renderRun, 800);
  } catch (e) { alert(e.message); }
}

async function renderRun() {
  if (!current) return;
  const run = await api(`/v1/testbench/runs/${current}`);
  renderState({ status: run.status, investigations: run.investigations });
  const llm = run.llm || {};
  $("llm").textContent = !llm.configured ? "LLM OFF on this agent (rules + templates only)" : llm.ok ? "LLM ok" : "LLM degraded";
  $("llm").className = "pill " + (!llm.configured ? "" : llm.ok ? "ok" : "bad");
  $("baseline").textContent = (run.baseline || []).map((b) =>
    `${b.node}: Phase 1 rule → ${b.phase1_action} (${b.phase1_automatic ? "AUTOMATIC" : "human"}) from ${b.label} ${b.confidence}`).join("\n") || "–";
  if (run.error) addStep({ kind: "error", error: run.error });
}

$("reveal").addEventListener("click", async () => {
  try {
    const r = await api(`/v1/testbench/runs/${current}/reveal`, { method: "POST" });
    const inc = (r.truth && r.truth.incidents || [])[0];
    const g = r.grade || {};
    $("truth").innerHTML = (inc ? `Injected: <b>${esc(inc.subtype)}</b> (${esc(inc.kind)}, family ${esc(inc.family)}), severity ${inc.severity}, on ${esc(inc.node)}\naffected: ${esc((inc.affected_nodes || []).join(", "))}\n` : "No incident injected (clean data).\n")
      + Object.entries(g.results || {}).map(([k, v]) => `${v ? "✔" : "✘"} ${k}`).join("\n")
      + (g.passed === true ? "\nALL EXPECTATIONS MET" : g.passed === false ? "\nSOME EXPECTATIONS FAILED" : "");
  } catch (e) { $("truth").textContent = e.message; }
});

async function loadHistory() {
  history = (await api(`/v1/testbench/runs/${current}/history`))[0]?.steps || [];
  const s = $("travel"); s.max = Math.max(0, history.length - 1); s.value = s.max; s.disabled = !history.length;
  showTravel();
}
function showTravel() {
  const h = history[+$("travel").value]; if (!h) return;
  $("travelOut").textContent = `checkpoint ${+$("travel").value + 1}/${history.length} · step ${h.step} · checks ${h.checks_used}` +
    `\nchecks run: ${(h.checks_run || []).map((c) => c.check_id + "=" + c.outcome).join(", ") || "–"}` +
    `\nopen causes: ${(h.hypotheses || []).filter((x) => x.status !== "eliminated").map((x) => x.kind).join(", ")}` +
    (h.proposal_status ? `\nproposal: ${h.proposal_status}` : "");
  board(h.hypotheses || []);
}
$("travel").addEventListener("input", showTravel);

$("tamper").addEventListener("click", async () => {
  try {
    const r = await api("/v1/testbench/tamper", { method: "POST", body: JSON.stringify({ entry: 3 }) });
    $("tamperOut").textContent = `edited entry ${r.edited_entry} of ${r.entries} (on a copy)\nchain valid after edit: ${r.chain_valid_after_edit}\nfirst broken entry: ${r.first_broken_entry}\nreal log still valid: ${r.real_log_valid}`;
  } catch (e) { $("tamperOut").textContent = e.message; }
});

boot();
