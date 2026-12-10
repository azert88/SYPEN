// EnergyMind impact console: the impact study of the ML team's detector output, replayed case by case.
"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (x) => (x === null || x === undefined ? "–" : `${Math.round(100 * x)}%`);
const HOUSES = Array.from({ length: 13 }, (_, i) => `house_${String(i + 1).padStart(2, "0")}`);
const FAMILY = { meter_bias: "measurement", meter_drift: "measurement", meter_frozen: "measurement",
  meter_dropout: "measurement", sustained_undervoltage: "grid", localized_grid_outage: "grid",
  transformer_overload: "grid", pv_partial_shading: "asset", battery_charge_failure: "asset",
  battery_discharge_failure: "asset" };
let STATE = { data: null, filter: "all", sel: null };

async function api(path) {
  const r = await fetch(path, { headers: { "X-API-Key": $("key").value } });
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}
const famTag = (truth) => {
  const f = truth ? (FAMILY[truth] || "none") : "none";
  return `<span class="tag fam-${f}">${esc(truth ? truth.replaceAll("_", " ") : "false alarm")}</span>`;
};

// ---------------------------------------------------------------- headline
function tiles(s) {
  const p1 = s.phase1 || {}, ag = s.agent || {};
  const t = (k, a, b, sub, goodLow = true) => {
    const cls = (x, y) => (x === y ? "" : (goodLow ? (x < y ? "good" : "bad") : (x > y ? "good" : "bad")));
    return `<div class="tile"><div class="k">${k}</div><div class="vs">
      ${a === null ? "" : `<div><span class="v">${a}</span><span class="who">Phase 1 rule</span></div>`}
      <div><span class="v ${a === null ? "" : cls(b, a)}">${b}</span><span class="who">agent</span></div></div>
      <div class="sub">${sub}</div></div>`;
  };
  return [
    t("Wrong data repairs", p1.wrong_repairs, ag.wrong_repairs,
      `a real event or a false alarm "repaired" as a meter fault (the rule judged on ${p1.events} house verdicts, the agent on ${ag.events} investigated houses)`),
    t("Correct data repairs", p1.correct_repairs, ag.correct_repairs, "a true meter fault repaired automatically", false),
    t("True cause kept open", null, pct(ag.true_family_kept), "the true cause's family never ruled out"),
    t("True cause supported", null, pct(ag.true_cause_supported), "the exact true cause backed by evidence"),
    t("A person decides", pct(p1.human_load_real), pct(ag.human_load_real),
      "share of real anomalies sent to a person", true),
    t("Time to a proposal", null, ag.latency_p50_s === null ? "–" : `${ag.latency_p50_s} s`,
      `median per event (p95 ${ag.latency_p95_s ?? "–"} s), deadline 180 s`),
  ].join("");
}

function byType(s) {
  const p1 = (s.phase1 || {}).by_truth || {}, ag = (s.agent || {}).by_truth || {};
  const rows = Object.keys(ag).sort().map((k) => {
    const a = ag[k], b = p1[k] || {};
    return `<tr><td>${famTag(k)}</td><td class="num">${a.n}</td>
      <td class="num ${b.wrong_repairs ? "bad" : ""}">${b.wrong_repairs ?? 0}</td>
      <td class="num ${a.wrong_repairs ? "bad" : "good"}">${a.wrong_repairs}</td>
      <td class="num">${a.correct_repairs}</td>
      <td><div class="bar"><i style="width:${Math.round(100 * (a.cause_supported || 0))}%"></i></div></td>
      <td class="num">${pct(a.cause_supported)}</td><td class="num">${pct(a.family_kept)}</td>
      <td class="num">${a.human}/${a.n}</td></tr>`;
  }).join("");
  return `<table><thead><tr><th>True anomaly (their label)</th><th class="num">Events</th>
    <th class="num">Phase 1 wrong repairs</th><th class="num">Agent wrong repairs</th><th class="num">Agent correct repairs</th>
    <th colspan="2">Agent: true cause supported</th><th class="num">True family kept</th><th class="num">A person decides</th>
    </tr></thead><tbody>${rows}</tbody></table>`;
}

// ---------------------------------------------------------------- case list
function caseList() {
  const d = STATE.data;
  const types = ["all", ...new Set(d.cases.map((c) => c.truth || "false alarm"))];
  $("filters").innerHTML = types.map((t) =>
    `<span class="chip ${STATE.filter === t ? "on" : ""}" data-t="${esc(t)}">${esc(t.replaceAll("_", " "))}</span>`).join("");
  $("filters").querySelectorAll(".chip").forEach((el) => el.onclick = () => { STATE.filter = el.dataset.t; caseList(); });
  const shown = d.cases.filter((c) => STATE.filter === "all" || (c.truth || "false alarm") === STATE.filter);
  $("count").textContent = `${shown.length} of ${d.cases.length}`;
  $("cases").innerHTML = shown.map((c) => {
    const outcome = c.phase1.wrong_repair && !c.agent.wrong_repair ? `<span class="good">wrong repair avoided</span>`
      : c.agent.cause_supported ? `<span class="good">true cause supported</span>`
      : c.agent.family_kept ? `<span class="warn">true cause kept open</span>` : "";
    return `<li data-e="${c.event}" class="${STATE.sel === c.event ? "sel" : ""}">
      <div class="t"><span>${famTag(c.truth)}</span><span class="muted">${esc((c.data_start || "").slice(0, 16))}</span></div>
      <div class="m"><code>${esc(c.node || "")}</code>${c.nodes.length > 1 ? ` +${c.nodes.length - 1}` : ""} · detector: ${esc(c.labels.join(", "))} · ${outcome}</div></li>`;
  }).join("");
  $("cases").querySelectorAll("li").forEach((el) => el.onclick = () => openCase(+el.dataset.e));
}

// ---------------------------------------------------------------- one case file
function phase1Actions(v, th) {
  if (v.label === "measurement_problem") {
    if (v.confidence >= th.auto_quarantine_min) return ["quarantine_channel"];
    if (v.confidence >= th.advisory_min) return ["advisory_estimate", "flag_sample"];
    return ["flag_sample"];
  }
  return ["flag_sample", "request_inspection"];
}
const REPAIR = new Set(["quarantine_channel", "advisory_estimate"]);
const name = (h) => (h.channel ? `${h.kind}:${h.channel}` : h.kind);

function sentence(e) {
  const list = (xs) => (xs || []).map((x) => `<code>${esc(x)}</code>`).join(", ");
  switch (e.type) {
    case "hypotheses_initial": return [`sup`, e.source === "equipment"
      ? `The node's meter shows its own equipment: also considering ${list(e.causes)}`
      : `Starting from the detector's verdict (<b>${esc(e.label)}</b>, ${e.confidence}): every rival cause is open (${(e.causes || []).length})`];
    case "context": return ["", `Read the node's grid context from <b>${esc(e.source)}</b>${(e.gaps || []).length ? ` (gaps: ${esc(e.gaps.slice(0, 3).join("; "))})` : ""}`];
    case "inventory": return ["law", `Physical laws this context allows: ${list(e.applicable) || "<span class=muted>none</span>"}`];
    case "law_screen": {
      const laws = Object.entries(e).filter(([k]) => /^L\d+_/.test(k));
      return ["law", `Law screen: ${laws.map(([k, v]) => `${esc(k.split("_")[0])} <span class="st-${esc(v)}">${esc(v)}</span>`).join(" · ")}`];
    }
    case "hypotheses_updated": {
      const cut = (e.eliminated || []).length, sup = (e.supported || []).length;
      return [cut ? "cut" : sup ? "sup" : "", `<b>${esc(e.source)}</b>${e.outcome ? ` (${esc(e.outcome)})` : ""}:
        ${sup ? `supports ${list(e.supported)}` : ""}${sup && cut ? "; " : ""}${cut ? `<span class="bad">rules out</span> ${list(e.eliminated)}` : ""}
        ${!sup && !cut ? `<span class="muted">changes nothing</span>` : ""} <span class="ev">${(e.still_open || []).length} still open</span>`];
    }
    case "plan": return ["", e.next === "run_check"
      ? `Plans check <code>${esc(e.check)}</code> (${esc(e.chosen_by || "rules")}): ${esc(e.reason || "")}`
      : `Stops investigating: ${esc(e.reason || "")}`];
    case "tool_call": return ["", `Tool <code>${esc(e.tool)}</code> → ${esc(e.status)}`];
    case "proposal": return ["sup", `Writes the proposal: <b>${esc(e.status)}</b>${e.escalation_reason && e.escalation_reason !== "none" ? ` (${esc(e.escalation_reason.replaceAll("_", " "))})` : ""}: ${list(e.actions)}`];
    case "policy_decision": return ["", `Policy on <code>${esc(e.action)}</code>: <b>${esc(e.outcome)}</b> <span class="muted">${esc(e.reason || "")}</span>`];
    case "input_salvaged": return ["", `Verdict parts dropped and named, never invented: ${esc((e.gaps || []).slice(0, 3).join("; "))}`];
    case "investigation_timing": return ["", `Automatic part finished in <b>${e.seconds} s</b> → ${esc(e.state)}`];
    default: return ["", esc(e.type)];
  }
}

function lawTable(rep, notCheckable) {
  if (!rep) return `<p class="muted">No law screen (nothing checkable with the context received).</p>`;
  const rows = rep.results.map((r) => {
    const c = r.check || {};
    const exp = c.expected_lo !== null && c.expected_lo !== undefined ? `${c.expected_lo} … ${c.expected_hi}` : "";
    return `<tr><td><code>${esc(r.law_id)}</code>${r.fallback ? ` <span class="muted">(${esc(r.fallback)})</span>` : ""}</td>
      <td><span class="tag st-${esc(r.status)}">${esc(r.status.replace("_", " "))}</span></td>
      <td class="num">${c.observed ?? ""}</td><td>${esc(exp)} ${esc(c.unit || "")}</td>
      <td class="muted">${esc(r.status === "not_applicable" ? (r.missing || []).join("; ") : (c.note || ""))}</td></tr>`;
  }).join("");
  const sym = (rep.symptoms || []).map((s) => `<span class="tag">${esc(s.finding)} on ${esc(s.channel)} ${esc(s.phase)}</span>`).join(" ");
  return `<table><thead><tr><th>Law</th><th>Result</th><th class="num">Observed</th><th>Expected</th><th>Why / note</th></tr></thead>
    <tbody>${rows}</tbody></table>${sym ? `<p>Symptom screen: ${sym}</p>` : ""}`;
}

function board(p) {
  const hs = (p && p.hypotheses) || [];
  const col = (st, title) => `<div><div class="card"><div class="k">${title}</div><ul>${hs.filter((h) => h.status === st)
    .map((h) => `<li class="st-${st}">${esc(name(h))} <span class="ev">${esc(((st === "eliminated" ? h.contradicting_evidence_ids : h.supporting_evidence_ids) || []).join(", "))}</span></li>`)
    .join("") || `<li class="muted">none</li>`}</ul></div></div>`;
  return `<div class="board">${col("supported", "Supported by evidence")}${col("open", "Still open")}${col("eliminated", "Ruled out by evidence")}</div>`;
}

async function openCase(ev) {
  STATE.sel = ev; caseList();
  $("case").innerHTML = `<div class="empty">Loading case ${ev}…</div>`;
  const c = await api(`/v1/testbench/impact/cases/${ev}`);
  const d = c.detail || {}, res = d.resource || {}, p = res.proposal || {};
  const th = c.thresholds || { auto_quarantine_min: 0.9, advisory_min: 0.7 };
  const truth = c.agent.truth;                 // of the house the agent investigated
  const truthOf = Object.fromEntries((c.phase1 || []).map((r) => [r.node, r.truth]));
  const shap = ((d.attribution || {}).items || []).slice(0, 5)
    .map(([f, v]) => `<li><code>${esc(f)}</code> <span class="ev">${typeof v === "number" ? v.toFixed(3) : esc(v)}</span></li>`).join("");
  const decisions = d.decisions || {};
  const acts = (p.proposed_actions || []).map((a) => {
    const dec = decisions[a.action_hash] || {};
    const applied = (c.applied || []).includes(a.action);
    return `<li><code>${esc(a.action)}</code> <span class="ev">${esc((a.scope || {}).node_id || "")}</span> → ${esc(dec.outcome || "?")}${applied ? ` <span class="${REPAIR.has(a.action) && FAMILY[truth] !== "measurement" ? "bad" : "good"}">applied</span>` : ""}</li>`;
  }).join("");
  const steps = c.trace.map((e) => { const [cls, txt] = sentence(e); return `<li class="${cls}">${txt}</li>`; }).join("");
  $("case").innerHTML = `
    <h2>Case ${ev} <span class="muted">· ${esc((c.data_start || "").slice(0, 16))} → ${esc((c.data_end || "").slice(11, 16))} (data time)</span></h2>
    <div>The agent investigated <code>${esc(c.agent.node || "")}</code>. Its truth, from the ML team's labels revealed
      after the run: ${famTag(truth)}${c.nodes.length > 1 ? ` <span class="hint">(one investigation per incident: the causes were
      investigated for this house; the proposal also flags the readings of the other ${c.nodes.length - 1} house(s))</span>` : ""}</div>
    <div class="feeder">${HOUSES.map((h) => `<span class="${c.nodes.includes(h) ? "lit" : ""}">${h.slice(-2)}</span>`).join("")}</div>
    <div class="hint">Houses that alarmed together in this event (the agent reads this footprint as evidence).</div>
    <div class="three">
      <div class="card"><div class="k">The detector said</div>
        ${c.verdicts.map((v) => `<div><code>${esc(v.node)}</code> <b>${esc(v.label)}</b> ${v.confidence}</div>`).join("")}
        ${shap ? `<div class="k" style="margin-top:8px">SHAP, model behaviour (not a cause)</div><ul>${shap}</ul>` : ""}</div>
      <div class="card"><div class="k">The Phase 1 rule would, house by house</div>
        <ul>${c.verdicts.map((v) => { const acts = phase1Actions(v, th), t = truthOf[v.node];
          const rep = acts.some((a) => REPAIR.has(a)), right = FAMILY[t] === "measurement";
          return `<li><code>${esc(v.node)}</code> ${acts.map((a) => `<code>${esc(a)}</code>`).join(" ")}${rep
            ? ` <span class="${right ? "good" : "bad"}">${right ? "right" : "wrong repair"}</span>` : ""}
            <span class="ev">${esc(t ? t.replaceAll("_", " ") : "no anomaly here")}</span></li>`; }).join("")}</ul></div>
      <div class="card agent"><div class="k">The agent did</div>
        <div><b>${esc(p.status || res.state || "")}</b>${p.escalation_reason && p.escalation_reason !== "none" ? ` · ${esc(p.escalation_reason.replaceAll("_", " "))}` : ""}</div>
        <ul>${acts || `<li class="muted">no action</li>`}</ul></div>
    </div>
    <h3>How the agent reasoned</h3><ol class="timeline">${steps || `<li class="muted">no trace recorded</li>`}</ol>
    <h3>Physical laws on this house and window</h3>${lawTable(d.law_report, d.laws_not_checkable)}
    <h3>Causes</h3>${board(p)}
    <h3>Explanation written for the operator</h3><div class="expl">${esc((p.explanation || {}).text || "")}</div>
    ${(p.missing || []).length ? `<p class="hint">What would let it decide: ${esc(p.missing.slice(0, 6).join("; "))}</p>` : ""}`;
}

// ---------------------------------------------------------------- load
async function load() {
  try {
    const d = await api("/v1/testbench/impact");
    if (!d.available) { $("tiles").innerHTML = `<div class="empty">${esc(d.why)}</div>`; return; }
    STATE.data = d;
    $("scope").textContent = ` · ${d.dataset} · ${String(d.from).slice(0, 10)} → ${String(d.to).slice(0, 10)}`;
    $("tiles").innerHTML = tiles(d.summary);
    $("note").textContent = d.note || "";
    $("bytype").innerHTML = byType(d.summary);
    caseList();
    try { sessionStorage.setItem("emk", $("key").value); } catch (e) { /* storage may be blocked */ }
  } catch (e) {
    $("tiles").innerHTML = `<div class="empty bad">${esc(e.message)}</div>`;
  }
}
$("load").onclick = load;
try { const k = sessionStorage.getItem("emk"); if (k) { $("key").value = k; load(); } } catch (e) { /* none */ }
