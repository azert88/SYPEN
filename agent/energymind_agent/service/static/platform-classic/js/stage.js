// The case column: what the detector said, every agent turn as it lands, what the agent concluded, and the gate
// (claim check, policy, you). Live turns come from the stream; the rest is read from the service.

import { get, post, ApiError } from "./api.js";
import { esc, toolSentence, causeName, lawName, checkName, actionName, LABELS, pct } from "./words.js";
import { trailHtml } from "./trail.js";
import { marker } from "./goals.js";

const turnFrom = (t) => ({
  n: t.n, tool: t.tool, args: t.args || {}, ok: t.ok !== false, error: t.error || "",
  evidence: t.evidence_id || null, tokens: t.tokens || 0, reasoning: t.reasoning || "",
  said: t.content || t.said || "", result: t.result_summary ?? t.result ?? "",
});

function parse(text) { try { return JSON.parse(text); } catch { return null; } }

// what the tool answered, said the way an engineer would read it
function found(tool, text) {
  const r = parse(text);
  if (!r) return "";                       // never raw text: the turn's tool line already says what was asked
  if (r.ok === false) return "";
  switch (tool) {
    case "evaluate_laws": {
      const laws = Object.entries(r.laws || {});
      const by = (s) => laws.filter(([, v]) => v.status === s).map(([k]) => esc(lawName(k)));
      const v = by("violated"), ok = by("verified"), na = laws.length - v.length - ok.length;
      return [v.length ? `<b>violated</b>: ${v.join(", ")}` : "no law violated",
        ok.length ? `held: ${ok.join(", ")}` : "", na ? `${na} could not be checked with this grid data` : ""]
        .filter(Boolean).join("; ");
    }
    case "run_check": {
      const moved = Object.entries(r.causes_changed || {}).map(([c, s]) =>
        `${s === "eliminated" ? "ruled out" : s} ${esc(causeName(c))}`);
      return `${esc(String(r.outcome || "").replaceAll("_", " "))}${moved.length ? `: ${moved.join(", ")}` : ""}`;
    }
    case "get_node_context":
      return `${esc(r.neighbours_total ?? (r.neighbours || []).length)} electrical neighbours, ${esc((r.supply_path || []).length)} cable sections to the transformer${r.own_meter ? `, meter ${esc(r.own_meter.meter_id)}` : ""}`;
    case "explore_grid":
      return r.path ? `${esc(r.path.length)} cable sections` : r.assets ? `${esc(r.assets.length)} houses nearby`
        : r.meters ? `${esc(r.meters.length)} meters` : "the graph answered";
    case "get_measurements": {
      const n = Object.keys(r.series || {}).length;
      return `${n} series${(r.unavailable || []).length ? `, ${r.unavailable.length} not measured` : ""}`;
    }
    case "search_cases": return `${esc((r.cases || []).length)} reviewed case${(r.cases || []).length === 1 ? "" : "s"}`;
    case "simulate_hypothesis": return `fit residual ${esc(r.fit_residual)}`;
    default: return "";
  }
}

function turnHtml(t, { landing = false } = {}) {
  const ans = found(t.tool, t.result);
  const final = t.tool === "submit_proposal";
  return `<li class="turn${landing ? " landing" : ""}${final ? " final" : ""}" data-ok="${t.ok}" data-n="${t.n}">
    <span class="n">${esc(t.n)}</span>
    <div>
      <div class="act">${t.tool ? toolSentence(t.tool, t.args) : "Thought it over"}</div>
      ${!t.tool && t.said ? (t.said.trim().startsWith("{")
        ? `<p class="note">It wrote its conclusion as text instead of submitting it; the system asked it to use the submit tool.</p>`
        : `<p class="thought">${esc(t.said.slice(0, 400))}</p>`) : ""}
      ${ans ? `<p class="found">${ans}${t.evidence ? ` <span class="ev">${esc(t.evidence)}</span>` : ""}</p>` : ""}
      ${!t.ok && t.error ? `<p class="err">${esc(t.error)}</p>` : ""}
      ${t.reasoning ? `<details><summary>Its reasoning</summary><p class="thought">${esc(t.reasoning)}</p></details>` : ""}
      ${t.tokens ? `<span class="cost">${esc(t.tokens.toLocaleString())} tokens</span>` : ""}
    </div></li>`;
}

export function houseList(t) {
  const a = t.args || {};
  return [a.node_id, ...(a.node_ids || [])].filter(Boolean);
}

export function createStage(root, { onLook, onDecided }) {
  let id = null, detail = null, trace = null, turns = new Map(), refreshTimer = null, injection = null;

  const subjectHtml = () => {
    const v = detail.verdict || {};
    const others = (detail.verdicts || []).filter((x) => x.node_id !== v.node_id).length;
    const opened = detail.origin === "physics" ? "a broken physical law" : "the detector";
    return `<header class="subject">
      <h2>${esc(v.node_id || "")} ${marker(1)}</h2>
      <p class="said">Opened by ${opened}${v.label ? `: it reads <b>${esc(LABELS[v.label] || v.label)}</b>${v.confidence != null ? ` at ${pct(v.confidence)}` : ""}` : ""}.
        ${others ? `${others} other house${others === 1 ? "" : "s"} alarmed in the same window.` : ""}</p>${detectorHtml(v)}</header>`;
  };

  // the v3 detector's own account of the verdict: the types it flagged, its SHAP reasons in the model's own words, and
  // its suggested action, which is shown only: the agent investigates and the policy decides
  const detectorHtml = (v) => {
    const d = (v.window || {}).detector;
    if (!d) return "";
    const why = String(v.explanation || "").split("; ").filter(Boolean).slice(0, 3);
    return `<div class="detector-said">
      <p class="note">The model flagged <b>${esc((d.types || []).map((t) => t.replaceAll("_", " ")).join(" and "))}</b>.</p>
      ${why.length ? `<p class="note">Why, by its SHAP attribution: ${marker(2)}</p><ul class="list">${why.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}
      ${d.suggests ? `<p class="note">The detector suggests: ${esc(d.suggests)} <i>(shown only: the policy decides)</i></p>` : ""}
    </div>`;
  };

  const conclusionHtml = () => {
    const d = trace?.draft;
    const res = detail.resource || {}, p = res.proposal || {};
    if (d?.summary) return `<section><h2>What the agent concluded</h2><p class="conclusion">${esc(d.summary)}</p></section>`;
    if (trace?.agent_unavailable) return `<section><h2>The agent could not conclude</h2>
      <p class="conclusion">${esc(trace.agent_unavailable)}. The readings are flagged and an inspection is requested, the safe minimum.</p></section>`;
    if (p.status && !d) return "";
    return `<p class="thinking" id="thinking">The agent is investigating.</p>`;
  };

  // design 5.8: the case told in order: the model's suspect tested by a check, what was ruled out and by what, how it ended
  const storyHtml = () => {
    const res = detail.resource || {}, p = res.proposal;
    if (!p) return "";
    const tr = detail.trace || [];
    const lead = tr.filter((e) => e.type === "model_lead_tested").at(-1);
    const nudged = tr.find((e) => e.type === "agent_not_finished");
    const insp = tr.filter((e) => e.type === "inspection_reported").at(-1);
    const out = (p.hypotheses || []).filter((h) => h.status === "eliminated");
    const executed = new Set(detail.executed || []), pending = res.pending_approval_action_hashes || [];
    const inspection = (p.proposed_actions || []).find((a) => a.action === "request_inspection");
    const sent = inspection && executed.has(inspection.action_hash);
    const ending = insp
      ? `<p class="${insp.confirmed ? "verdict-held" : "verdict-fault"}">Inspection (simulated): the inspector found
          <b>${esc(insp.finding ? causeName(insp.finding) : "nothing wrong")}</b>${insp.finding ? (insp.confirmed ? ", which the agent had kept." : ", which the agent had ruled out or not considered.") : "."}</p>`
      : sent ? `<p class="note">Inspection (simulated): an inspector is on the way; the finding closes the case.</p>`
      : pending.length ? `<p class="note">Waiting for you: the agent could not settle it alone.</p>`
      : p.weighed ? `<p class="verdict-held">Closed by the agent: ${esc(causeName(p.weighed.cause))} at ${Math.round(p.weighed.p * 100)} %
          (threshold ${Math.round(p.weighed.close_min * 100)} %, estimates from measured checks); only the reversible flag ran.</p>`
      : res.state === "closed" && (detail.executed || []).length ? `<p class="verdict-held">Closed by the agent: only reversible actions, no person needed.</p>`
      : res.state === "closed" ? `<p class="note">Closed with no action run (every action was refused).</p>` : "";
    // design 2026-11-28: the evidence weighed, the latest estimate per cause (belief_updated)
    const wb = tr.filter((e) => e.type === "belief_updated").at(-1);
    const bars = wb ? `<ul class="weigh">${(wb.top || []).map(([k, v]) => `<li><span class="weigh-name">${esc(k === "no_fault" ? "no fault" : causeName(k))}</span>
        <span class="weigh-bar"><span style="width:${Math.round(v * 100)}%"></span></span><span class="num">${Math.round(v * 100)} %</span></li>`).join("")}</ul>
        <p class="note">The evidence weighed: estimates from the measured outcomes of each check and law${p.weighed ? `; the agent closes alone at ${Math.round(p.weighed.close_min * 100)} %` : ""}.</p>` : "";
    return `<section class="story"><h2>How it was settled ${marker(3)}</h2><ol class="story-steps">
      ${lead ? `<li>The detector suspected <b>${esc(causeName(lead.suspect))}</b>; the ${esc(checkName(lead.check))} check
        <b>${lead.result === "confirmed" ? "confirmed it" : "contradicted it"}</b>.</li>` : ""}
      ${nudged ? `<li>The agent tried to conclude early and was sent back to run ${esc((nudged.checks || []).map(checkName).join(", "))}.</li>` : ""}
      ${out.length ? `<li>Ruled out by evidence: ${out.map((h) => `${esc(causeName(h.kind))} <span class="note">(${esc((h.contradicting_evidence_ids || []).slice(-1).join(""))})</span>`).join(", ")}.</li>`
        : `<li>Nothing could be ruled out with the checks available.</li>`}
      </ol>${bars}${ending}</section>`;
  };

  const gateHtml = () => {
    const res = detail.resource || {}, p = res.proposal;
    if (!p) return "";
    const checks = trace?.claim_checks || [];
    const lastCheck = checks.at(-1);
    const ex = p.explanation || {};
    const claim = ex.generator === "llm"
      ? `<p class="verdict-held">The agent's explanation passed: every number and identifier in it was found in the evidence.</p>
         ${checks.length > 1 ? `<p class="note">Its first draft was rejected (${esc((checks[0].failures || []).length)} problems) and it corrected it.</p>` : ""}`
      : lastCheck && !lastCheck.passed
        ? `<p class="verdict-fault">The agent's explanation was rejected, so the checked template is shown instead.</p>
           <ul>${(lastCheck.failures || []).slice(0, 3).map((f) => `<li>${esc(f)}</li>`).join("")}</ul>`
        : `<p class="note">No agent explanation to check: the template wording is shown.</p>`;
    const decisions = detail.decisions || {}, executed = new Set(detail.executed || []);
    const pending = new Set(res.pending_approval_action_hashes || []);
    const acts = (p.proposed_actions || []).map((a) => {
      const d = decisions[a.action_hash] || {};
      const o = executed.has(a.action_hash) ? "allow" : d.outcome || "review";
      const label = executed.has(a.action_hash) ? "done automatically" : o === "allow" ? "allowed" : o === "deny" ? "refused" : "waiting for you";
      return `<li class="action"><span>${esc(actionName(a.action))}</span><span class="outcome" data-o="${o}">${label}</span>
        ${d.reason ? `<span class="why">${esc(d.reason)}</span>` : ""}</li>`;
    }).join("");
    const mine = (p.proposed_actions || []).filter((a) => pending.has(a.action_hash));
    return `<div class="gate" id="gate">
      <section><h3>1. The claim check</h3>${claim}</section>
      <section><h3>2. The policy decides, not the model ${marker(3)}</h3><ul class="actions">${acts}</ul></section>
      <section class="you"><h3>3. You decide</h3>
        ${mine.length ? mine.map((a) => `<p>${esc(actionName(a.action))} on ${esc(a.scope?.node_id || "")}</p>
          <div class="decide"><button class="approve" data-dec="approved" data-h="${a.action_hash}">Approve<kbd>A</kbd></button>
          <button class="reject" data-dec="rejected" data-h="${a.action_hash}">Reject<kbd>R</kbd></button></div>`).join("")
          : `<p class="note">${res.state === "superseded" ? "A newer version of this incident replaced this one." : "Nothing waits for a decision."}</p>`}
        <form class="ask" id="ask"><input id="askIn" maxlength="500" placeholder="Ask the agent about this case" aria-label="Question for the agent">
          <button>Ask<kbd>Q</kbd></button></form>
        <p class="note" id="gateNote"></p>
      </section></div>`;
  };

  // a visitor's own fault (Try it): tagged at once; what it was is shown only after the agent has proposed
  const injectionHtml = () => {
    const r = injection;
    if (!r) return "";
    const when = String(r.data_start || "").slice(5, 16).replace("T", " ");
    if (!r.fault) {
      return `<p class="tag-you">Injected by you: a fault on ${esc(r.house)}, readings of ${esc(when)} onward.
        What it was appears here once the agent has proposed.</p>`;
    }
    const seen = ((detail.verdict || {}).window || {}).detector?.types || [];
    const d = trace?.draft;
    const kept = (detail.resource?.proposal?.hypotheses || []).filter((h) => h.status === "supported").map((h) => h.kind);
    const params = Object.entries(r.params || {}).filter(([k]) => k !== "seed")
      .map(([k, v]) => `${k.replaceAll("_", " ")} ${Array.isArray(v) ? v.join(", ") : typeof v === "number" ? v.toFixed(2) : v}`);
    return `<section class="revealed"><h2>What was injected</h2>
      <p><b>${esc(r.fault.replaceAll("_", " "))}</b> on ${esc(r.house)}, readings of ${esc(when)} onward${params.length ? ` (${esc(params.join("; "))})` : ""}.</p>
      <p class="note">${esc(r.description || "")}</p>
      <dl class="kv">
        <dt>Our detector flagged</dt><dd>${seen.length ? esc(seen.map((t) => t.replaceAll("_", " ")).join(", ")) : "no type"}</dd>
        <dt>The agent backed</dt><dd>${kept.length ? esc(kept.map((k) => k.replaceAll("_", " ")).join(", ")) : "no cause yet"}</dd>
      </dl>
      ${d?.summary ? `<p class="note">The agent's conclusion: ${esc(d.summary)}</p>` : ""}
    </section>`;
  };

  // challenge goal 4: once the case is decided, a person records what the cause really was; it becomes a candidate
  // card that a reviewer may publish to the case library (Noosphere page). Never before the agent has proposed.
  const recordHtml = () => {
    const res = detail.resource || {}, p = res.proposal;
    if (!p || (res.pending_approval_action_hashes || []).length) return "";
    const done = (detail.trace || []).find((e) => e.type === "outcome_reviewed");
    if (done) {
      return `<section class="record"><h2>The true cause ${marker(4)}</h2>
        <p>Recorded: <b>${esc(causeName(done.verified_cause))}</b> (${esc(done.source)}). A candidate card went to the case
          library; a reviewer publishes it on the <a href="#noosphere">Noosphere</a> page.</p></section>`;
    }
    const hyps = (p.hypotheses || []).slice().sort((a, b) => (a.status === "supported" ? 0 : a.status === "open" ? 1 : 2)
      - (b.status === "supported" ? 0 : b.status === "open" ? 1 : 2));
    const kinds = [...new Set(hyps.map((h) => h.kind))];
    return `<section class="record"><h2>Record the true cause ${marker(4)}</h2>
      <p class="note">What did the inspection or your own judgement find? It becomes a card other sites can retrieve as a
        hint once a reviewer publishes it. No house and no time leave this site.</p>
      <form class="form-row" id="recordForm">
        <label>The cause <select id="recCause">${kinds.map((k) => `<option value="${esc(k)}">${esc(causeName(k))}</option>`).join("")}</select></label>
        <label>Found by <select id="recSource"><option value="inspection">an inspection</option>
          <option value="operator">operator judgement</option></select></label>
        <button class="primary">Record</button>
      </form>
      <p class="note" id="recOut"></p></section>`;
  };

  const explanationHtml = () => {
    const ex = (detail.resource?.proposal || {}).explanation;
    if (!ex?.text) return "";
    return `<section><h2>The explanation for the operator ${marker(2)}</h2><p class="thought">${esc(ex.text)}</p></section>`;
  };

  const render = () => {
    if (!detail) return;
    const list = [...turns.values()].sort((a, b) => a.n - b.n || (a.tool === "submit_proposal") - (b.tool === "submit_proposal"));
    root.innerHTML = `${subjectHtml()}${injectionHtml()}
      <section><h2>How the agent investigated</h2>
        <ol class="turns" id="turns">${list.map((t) => turnHtml(t)).join("")}</ol></section>
      ${conclusionHtml()}${storyHtml()}${gateHtml()}${recordHtml()}${explanationHtml()}${trailHtml(detail.trace)}`;
    wire();
  };

  const wire = () => {
    root.querySelectorAll("button[data-dec]").forEach((b) => b.onclick = () => decide(b.dataset.h, b.dataset.dec));
    const ask = root.querySelector("#ask");
    if (ask) ask.onsubmit = (ev) => { ev.preventDefault(); askAgent(); };
    const rec = root.querySelector("#recordForm");
    if (rec) rec.onsubmit = async (ev) => {
      ev.preventDefault();
      const out = root.querySelector("#recOut");
      try {
        await post(`/v1/platform/incidents/${encodeURIComponent(id)}/outcome`, {
          verified_cause: root.querySelector("#recCause").value, source: root.querySelector("#recSource").value });
        out.innerHTML = `<span class="state-ok">Recorded. A candidate card waits for review on the Noosphere page.</span>`;
        setTimeout(load, 600);
      } catch (e) {
        out.innerHTML = `<span class="state-bad">${e instanceof ApiError && e.status === 403 ? "Recording needs the operator key." : esc(e.message)}</span>`;
      }
    };
  };

  const note = (html) => { const n = root.querySelector("#gateNote"); if (n) n.innerHTML = html; };

  async function decide(hash, decision) {
    let reason = "";
    if (decision === "rejected") {
      reason = window.prompt("Why do you reject it? It is recorded in the audit trail.") || "";
      if (!reason.trim()) return;
    }
    try {
      await post("/v1/operator/decisions", { investigation_id: id, action_hash: hash, decision, reason });
      note(`<span class="state-ok">Recorded by the approval service.</span>`);
      onDecided && onDecided();
      setTimeout(load, 900);
    } catch (e) {
      note(`<span class="state-bad">${e instanceof ApiError && e.status === 403 ? "Deciding needs the operator key." : esc(e.message)}</span>`);
    }
  }

  async function askAgent() {
    const q = (root.querySelector("#askIn")?.value || "").trim();
    if (!q) return;
    try {
      const r = await post(`/v1/investigations/${encodeURIComponent(id)}/questions`, { question: q });
      note(`<span class="state-ok">The agent opens version ${esc(r.incident_version)} with your question.</span>`);
      onDecided && onDecided(r.investigation_id);
    } catch (e) {
      note(`<span class="state-bad">${e instanceof ApiError && e.status === 403 ? "Asking needs the operator key." : esc(e.message)}</span>`);
    }
  }

  async function load() {
    if (!id) return;
    const [d, t, tries] = await Promise.all([get(`/v1/platform/incidents/${encodeURIComponent(id)}`),
      get(`/v1/investigations/${encodeURIComponent(id)}/trace`).catch(() => null),
      get("/v1/platform/try").catch(() => [])]);
    detail = d; trace = t;
    injection = tries.find((r) => (r.investigation_ids || []).includes(id)) || null;
    for (const x of (t?.turns || [])) turns.set(`${x.n}:${x.tool}`, turnFrom(x));
    render();
    onLook && onLook([...turns.values()].flatMap(houseList), { pulse: false });
  }

  return {
    get id() { return id; },
    async open(investigationId) {
      id = investigationId; turns = new Map(); detail = null; trace = null;
      root.innerHTML = `<p class="thinking">Opening ${esc(investigationId)}</p>`;
      await load();
    },
    detail: () => detail,
    // the visitor's injections changed (Try it): reload if this case is one of them
    async refreshInjection() {
      if (!id) return;
      const tries = await get("/v1/platform/try").catch(() => []);
      const next = tries.find((r) => (r.investigation_ids || []).includes(id)) || null;
      if (JSON.stringify(next) !== JSON.stringify(injection)) { injection = next; render(); }
    },
    // a live audit event for this incident
    onEvent(e) {
      if (!detail || e.incident_id !== detail.resource?.incident_id) return;
      if (e.type === "agent_turn") {
        const t = turnFrom(e);
        const key = `${t.n}:${t.tool}`;
        if (turns.has(key)) return;
        turns.set(key, t);
        const ol = root.querySelector("#turns");
        if (ol) {
          ol.insertAdjacentHTML("beforeend", turnHtml(t, { landing: true }));
          ol.lastElementChild.scrollIntoView({ block: "nearest", behavior: "smooth" });
        }
        onLook && onLook(houseList(t), { pulse: true });
        return;
      }
      if (["proposal", "policy_decision", "claim_check", "agent_finished", "agent_recommendation",
           "execution_result", "superseded", "action_rejected"].includes(e.type)) {
        clearTimeout(refreshTimer);
        refreshTimer = setTimeout(load, 400);
      }
    },
    keys(ev) {
      if (!id || ev.target.closest("input, textarea")) return;
      const k = ev.key.toLowerCase();
      if (k === "a") root.querySelector('button[data-dec="approved"]')?.click();
      else if (k === "r") root.querySelector('button[data-dec="rejected"]')?.click();
      else if (k === "q") { ev.preventDefault(); root.querySelector("#askIn")?.focus(); }
    },
  };
}
