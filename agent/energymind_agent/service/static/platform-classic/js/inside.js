// Inside: the pieces the agent works with, each queried live: the grid graph, the shared lessons, the model
// budget, the policy, what is plugged in, and a verdict you can send yourself.

import { get, post, ApiError } from "./api.js";
import { esc, actionName, causeName } from "./words.js";
import { marker } from "./goals.js";

const RELATIONS = [["supply_path", "Its supply path"], ["zone", "Houses around it"], ["same_bus", "Its bus"],
  ["meters", "Its meters"], ["equipment", "Its equipment"]];

function exploreHtml(r) {
  if (r.path) return `<table class="compare"><thead><tr><th>Cable</th><th>Type</th><th>R (Ω)</th><th>X (Ω)</th><th>Length (km)</th></tr></thead>
    <tbody>${r.path.map((b) => `<tr><td>${esc(b.branch)}</td><td>${esc(b.type)}</td><td class="num">${esc(b.r_ohm)}</td>
    <td class="num">${esc(b.x_ohm)}</td><td class="num">${esc(b.length_km ?? "")}</td></tr>`).join("")}</tbody></table>
    <p class="note">Boundary meter: ${esc(r.boundary_meter || "none")}</p>`;
  if (r.assets) return `<ul class="list">${r.assets.map((a) => `<li>${esc(a.asset)}: ${esc(a.hops)} cable hops,
    ${a.meter ? `meter ${esc(a.meter)}` : "no meter"}${a.pv_kwp ? `, ${esc(a.pv_kwp)} kWp solar` : ""}</li>`).join("") || "<li>none</li>"}</ul>`;
  if (r.meters) return `<ul class="list">${r.meters.map((m) => `<li><b>${esc(m.meter)}</b> (${esc(m.role)}):
    ${esc((m.channels || []).join(", "))}</li>`).join("")}</ul>`;
  if (r.equipment) return `<dl class="kv">${Object.entries(r.equipment).map(([k, v]) =>
    `<dt>${esc(k.replaceAll("_", " "))}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
  return `<p class="note">${esc(JSON.stringify(r).slice(0, 300))}</p>`;
}

function spark(points) {
  if (points.length < 2) return `<p class="note">The budget line fills in as the stream reports it.</p>`;
  const t0 = points[0].t, t1 = points.at(-1).t || t0 + 1, lim = Math.max(...points.map((p) => p.l));
  const d = points.map((p, i) => `${i ? "L" : "M"}${((p.t - t0) / Math.max(1, t1 - t0)) * 600} ${60 - (p.r / lim) * 56}`).join(" ");
  return `<svg class="spark" viewBox="0 0 600 60" preserveAspectRatio="none" role="img" aria-label="Model budget over time"><path d="${d}"/></svg>`;
}

// the detector bundle's leakage audit: a single feature that alone separates an anomaly type is a leak unless the
// anomaly defines it (an outage zeroes the voltage)
function gateLine(d) {
  const g = d.gate || {};
  if (!g.audited) return `<p class="state-bad">Detector: no leakage audit, the bundle is refused.</p>`;
  if (g.stale) return `<p class="state-bad">Detector: the model changed after its leakage audit (${esc(g.ran_at)}), it is refused.</p>`;
  const cls = g.suspect ? "state-bad" : "state-ok";
  return `<p><b>Leakage audit of the detector</b> (${esc(d.model || "model")}):
    <span class="${cls}">${esc(g.suspect)} suspect feature${g.suspect === 1 ? "" : "s"}</span>
    <span class="note">, ${esc(g.expected)} feature/anomaly pairs separate by definition, on ${esc(Number(g.rows).toLocaleString("en"))}
    validation steps, run ${esc(String(g.ran_at).slice(0, 10))}</span></p>`;
}

export async function render(node, { S }) {
  const houses = (S.feeder?.houses || []).map((h) => h.house);
  const [cases, ints] = await Promise.all([get("/v1/platform/cases").catch((e) => ({ available: false, why: e.message, cards: [], retrievals: [] })),
    get("/v1/platform/integrations").catch(() => null)]);
  const a = S.agent || {};
  node.innerHTML = `
    <h1>What the agent works with</h1>
    <p class="standfirst">Everything on this page is queried live from the services the agent itself calls.</p>

    <section class="sheet">
      <h2>The grid graph</h2>
      <p>The feeder lives in a graph database: buses, cables with their impedance, houses, meters and their channels.
        Ask it what the agent asks it.</p>
      <form class="form-row" id="explore">
        <label>House <select id="exHouse">${houses.map((h) => `<option>${esc(h)}</option>`).join("")}</select></label>
        <label>Question <select id="exRel">${RELATIONS.map(([v, t]) => `<option value="${v}">${esc(t)}</option>`).join("")}</select></label>
        <button class="primary">Ask the graph</button>
      </form>
      <div class="explore-out" id="exOut"></div>
    </section>

    <div class="two">
      <section class="sheet">
        <h2>Shared lessons ${marker(4)}</h2>
        <p>A reviewed outcome becomes a card other sites can retrieve as a hint, never as proof. Raw readings never
          leave the house. The case library, what is shared and what stays local are on the
          <a href="#noosphere">Noosphere</a> page.</p>
      </section>
      <section class="sheet">
        <h2>The model</h2>
        <dl class="kv">
          <dt>Model</dt><dd>${esc(a.model || "none configured")}</dd>
          <dt>Turns per investigation</dt><dd>up to ${esc(a.max_turns)}</dd>
          <dt>Time per investigation</dt><dd>up to ${esc(a.deadline_s)} s</dd>
          <dt>Tools it may call</dt><dd>${esc((a.tools || []).join(", "))}</dd>
        </dl>
        <h2 style="margin-top:24px">Budget this session</h2>
        <div id="sparkBox">${spark(S.budgets)}</div>
      </section>
    </div>

    <div class="two">
      <section class="sheet">
        <h2>The policy</h2>
        <p>Authority comes from this versioned file, never from the model. Anything not listed is refused.</p>
        ${ints ? `<dl class="kv"><dt>Version</dt><dd>${esc(ints.policy.version)}</dd>
          ${Object.entries(ints.policy.thresholds || {}).map(([k, v]) => `<dt>${esc(k.replaceAll("_", " "))}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`
          : `<p class="note">The policy could not be read.</p>`}
      </section>
      <section class="sheet">
        <h2>What is plugged in</h2>
        ${ints ? `<ul class="list">${ints.ports.map((p) => `<li><b>${esc(p.title)}</b>:
          <span class="${["ok", "built-in"].includes(p.status) ? "state-ok" : p.status === "missing" ? "" : "state-bad"}">${esc(p.plugged)}</span>
          ${p.detail ? `<span class="note">, ${esc(p.detail)}</span>` : ""}</li>`).join("")}</ul>` : ""}
        ${ints && ints.detector ? gateLine(ints.detector) : ""}
      </section>
    </div>

    <section class="sheet">
      <h2>Send a verdict yourself</h2>
      <p>It enters exactly like the detector's: the agent investigates it on the real grid. Needs the ops key.</p>
      <form class="form-row" id="send">
        <label>House <select id="vHouse">${houses.map((h) => `<option>${esc(h)}</option>`).join("")}</select></label>
        <label>The detector says <select id="vLabel"><option value="measurement_problem">a measurement problem</option>
          <option value="physical_event">a real grid event</option><option value="unresolved">unsure</option></select></label>
        <label>Confidence <input id="vConf" type="number" min="0.34" max="0.99" step="0.01" value="0.9"></label>
        <label>Minutes ago <input id="vAgo" type="number" min="5" max="120" value="20"></label>
        <button class="primary">Send to the agent</button>
      </form>
      <p class="note" id="vOut"></p>
    </section>`;

  node.querySelector("#explore").onsubmit = async (ev) => {
    ev.preventDefault();
    const out = node.querySelector("#exOut");
    out.innerHTML = `<p class="note">Asking the graph.</p>`;
    try {
      const r = await get(`/v1/platform/explore/${encodeURIComponent(node.querySelector("#exHouse").value)}?relation=${node.querySelector("#exRel").value}&depth=2`);
      out.innerHTML = exploreHtml(r);
    } catch (e) { out.innerHTML = `<p class="note state-bad">${esc(e.message)}</p>`; }
  };
  document.addEventListener("em:budget", () => { const b = node.querySelector("#sparkBox"); if (b) b.innerHTML = spark(S.budgets); });
  node.querySelector("#send").onsubmit = async (ev) => {
    ev.preventDefault();
    const label = node.querySelector("#vLabel").value, conf = +node.querySelector("#vConf").value;
    const end = new Date(Date.now() - +node.querySelector("#vAgo").value * 60000), start = new Date(end.getTime() - 15 * 60000);
    const rest = +((1 - conf) / 2).toFixed(4), idx = { measurement_problem: 1, physical_event: 2, unresolved: 1 }[label];
    const probs = [rest, rest, rest]; probs[idx] = +(1 - 2 * rest).toFixed(4);
    const out = node.querySelector("#vOut");
    try {
      const r = await post("/v1/verdicts", { verdict: { incident_id: "pending", node_id: node.querySelector("#vHouse").value,
        start: start.toISOString(), end: end.toISOString(), probs, label, confidence: probs[idx], channels: [], hypotheses: [],
        model_version: "platform-form" }, source_tz: "UTC" });
      out.innerHTML = `<span class="state-ok">Accepted as ${esc(r.incident_id)}. Watch it on the Live page.</span>`;
    } catch (e) {
      out.innerHTML = `<span class="state-bad">${e instanceof ApiError && e.status === 403 ? "Sending a verdict needs the ops key." : esc(e.message)}</span>`;
    }
  };
}
