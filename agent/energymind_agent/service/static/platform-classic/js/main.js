// The control room: sign-in, pages, the live stream, and the stage (diagram, incidents, causes, case).

import { get, key, setKey, ApiError } from "./api.js";
import { openStream } from "./stream.js";
import { drawFeeder, titleBlock } from "./feeder.js";
import { createRail, phaseOf } from "./incidents.js";
import { createStage } from "./stage.js";
import { newCauses, applyEvent, fromProposal, renderCauses } from "./causes.js";
import { esc } from "./words.js";
import { createTryIt } from "./tryit.js";
import { installGoalCards, startGuide } from "./goals.js";

const $ = (id) => document.getElementById(id);
const S = { agent: null, families: {}, feeder: null, drawn: null, follow: true, causes: newCauses(), budgets: [],
  stream: null };

// ---------------------------------------------------------------- sign-in
async function signIn() {
  if (key()) {
    try { S.agent = await get("/v1/platform/agent"); return; } catch (e) { if (!(e instanceof ApiError) || e.status !== 401) throw e; }
  }
  const dlg = $("signin");
  dlg.showModal();
  await new Promise((resolve) => {
    $("signinForm").onsubmit = async (ev) => {
      ev.preventDefault();
      setKey($("keyIn").value.trim());
      try { S.agent = await get("/v1/platform/agent"); dlg.close(); resolve(); } catch (e) {
        $("keyErr").textContent = e instanceof ApiError && e.status === 401 ? "This key is not known to the agent service."
          : e instanceof ApiError && e.status === 403 ? "This key may not read the control room: use the operator or ops key."
          : `The agent service did not answer (${e.message}).`;
      }
    };
  });
}

// ---------------------------------------------------------------- pages
const PAGES = ["live", "results", "inside", "noosphere"];
const LIVE_DATA = new Set(["noosphere"]);     // redrawn on every visit: cards and candidates change while you work
const loaded = new Set();
async function route() {
  const asked = (location.hash || "#live").slice(1);
  const page = PAGES.includes(asked) ? asked : "live";
  for (const p of PAGES) $(`page-${p}`).hidden = p !== page;
  document.querySelectorAll(".pages a").forEach((a) => a.setAttribute("aria-current", a.dataset.page === page ? "page" : "false"));
  if (page !== "live" && (!loaded.has(page) || LIVE_DATA.has(page))) {
    loaded.add(page);
    const mod = await import(`./${page}.js`);
    await mod.render($(`page-${page}`), { S });
  }
}

// ---------------------------------------------------------------- header
function showAgent() {
  const a = S.agent || {};
  $("agentState").innerHTML = a.model ? `Agent ready on <b>${esc(a.model)}</b>` : `<b>No agent</b>: set GROQ_API_KEY`;
}
function showBudget(b) {
  if (!b || b.tokens_limit == null) return;
  const share = Math.max(0, Math.min(1, b.tokens_remaining / b.tokens_limit));
  $("budgetFill").style.width = `${share * 100}%`;
  $("budget").dataset.low = String(share < 0.25);
  const k = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));
  $("budgetNum").textContent = `${k(b.tokens_remaining)} of ${k(b.tokens_limit)}`;
  const keys = (b.keys || []).map((x) => `key ${x.key}: ${x.resting_s ? `resting ${Math.round(x.resting_s)} s` : `${k(x.tokens_remaining)} left`}`);
  $("budget").title = `Tokens the agent may still send to ${b.model} this minute${b.waiting ? `; ${b.waiting} turn(s) waiting` : ""}`
    + (keys.length ? `
${keys.length} keys, rotated: ${keys.join("; ")}` : "");
  S.budgets.push({ t: Date.now(), r: b.tokens_remaining, l: b.tokens_limit });
  if (S.budgets.length > 600) S.budgets.shift();
  document.dispatchEvent(new CustomEvent("em:budget", { detail: b }));
}
function showLink(state) {
  const l = $("link");
  l.dataset.state = state;
  l.textContent = state === "live" ? "Live" : state === "down" ? "Disconnected" : "Connecting";
}

// ---------------------------------------------------------------- the stage
let rail, stage, railTimer;

function paintHouses(rows) {
  if (!S.drawn) return;
  for (const h of S.drawn.houses) S.drawn.setState(h, "quiet");
  const state = { investigating: "investigating", person: "person", closed: "closed", fallback: "person" };
  for (const r of [...rows].reverse()) {                       // oldest first, the newest wins
    if (r.state === "superseded") continue;
    const ph = phaseOf(r);
    for (const n of r.nodes || []) S.drawn.setState(n, n === r.node ? state[ph] : ph === "closed" ? "closed" : "alarm");
  }
  for (const q of S.stream?.queue || []) for (const n of q.nodes || []) S.drawn.setState(n, "alarm");   // detected, waiting
}

// ---------------------------------------------------------------- the stream: what is detected now, and the clock
const dataTime = (s) => {
  const d = new Date(String(s || "").slice(0, 19));
  return isNaN(d) ? "" : d.toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
};
const typeWords = (q) => (q.types?.length ? q.types : q.labels || []).map((t) => t.replaceAll("_", " ")).join(", ");

function showStream(st) {
  S.stream = st;
  const line = $("nowLine"), box = $("queue");
  if (!st || !["running", "starting", "stopping"].includes(st.state)) {
    line.textContent = st?.state === "done" ? "The live stream reached the end of its range." : "";
    box.hidden = true;
    return;
  }
  const q = st.queue || [];
  const sum = st.summary || {}, scored = Object.keys(sum.power_kw || {}).length;
  const pace = st.pace === "fast" ? `fast, a step every ${Math.round(st.step_s || 5)} s`
    : st.pace === "catching up" ? "catching up: scoring takes longer than a step"
    : st.pace ? `investigation pace, a step every ${Math.round((st.step_s || 0) / 60 * 10) / 10} min` : "";
  const found = (sum.flagged || []).length ? `${sum.flagged.length} flagged (${sum.flagged.join(", ")})`
    : scored ? `${scored} houses scored, all normal` : "";
  const at = sum.scored_at ? new Date(sum.scored_at).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : "";
  const parts = [at ? `Scored at ${at}` : "Our detector is scoring the first step",
    pace, found, st.current ? `1 case under investigation${q.length ? `, ${q.length} waiting` : ""}` : (q.length ? `${q.length} waiting` : "")];
  line.textContent = [...parts.filter(Boolean), "readings from the simulated feeder"].join(" · ");
  line.title = st.position ? `Data time of the simulated feeder (2018 weather): ${dataTime(st.position)}` : "";
  for (const [h, kw] of Object.entries(sum.power_kw || {})) S.drawn?.setPower?.(h, kw);
  for (const [h, v] of Object.entries(sum.scores || {})) S.drawn?.setVerdict?.(h, v);
  drawStrip(st.strip || []);
  box.hidden = !q.length;
  box.innerHTML = `<h2>Detected, waiting for the agent</h2><ol class="incident-list">${q.slice(0, 4).map((x) => `<li>
    <div class="incident" data-phase="detected"><span class="dot" aria-hidden="true"></span>
      <span class="who">${esc((x.nodes || []).join(", "))}${x.injected ? ` <span class="tag-you">injected by you</span>` : ""}</span>
      <span class="what" title="data time ${esc(dataTime(x.data_start))}">${esc(typeWords(x))}</span></div></li>`).join("")}</ol>
    ${q.length > 4 ? `<p class="note">and ${q.length - 4} more</p>` : ""}`;
  paintHouses(rail.rows());
}

// the recent steps of the feeder clock, oldest first: green normal, red flagged, purple a visitor's fault
function drawStrip(steps) {
  const box = $("strip");
  if (!box) return;
  if (!steps.length) { box.hidden = true; return; }
  box.hidden = false;
  const mark = (s) => (s.injected || []).length ? "injected" : (s.flagged || []).length ? "flagged" : "normal";
  const clock = (s) => s.scored_at ? new Date(s.scored_at).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : "";
  box.innerHTML = `<div class="strip-marks">${steps.map((s) => `<span class="mark" data-k="${mark(s)}"
      title="${esc(clock(s))} (data time ${esc(dataTime(s.time))}): ${esc((s.flagged || []).length ? `flagged ${s.flagged.join(", ")}` : "all normal")}"></span>`).join("")}</div>
    <div class="strip-axis"><span>${esc(clock(steps[0]))}</span><span>${esc(clock(steps.at(-1)))}</span></div>`;
}

// design 5.8: who handled what, and how the model and the agent are doing, measured in the open (the scorecard)
async function pollScore() {
  const line = $("scoreline");
  try {
    const s = await get("/v1/platform/scorecard");
    const waiting = rail.rows().filter((r) => r.state === "awaiting_approval").length;
    const m = s.model || {}, i = s.inspections || {};
    line.innerHTML = [`<b>${esc(s.closed_by_agent)}</b> handled by the agent`, `<b>${esc(waiting)}</b> waiting for you`,
      m.tested ? `the model's suspect confirmed ${esc(m.confirmed)} of ${esc(m.tested)} times` : "",
      (i.confirmed || i.contradicted || i.pending) ? `inspections (simulated): ${esc(i.confirmed)} was among the causes the agent kept, ${esc(i.contradicted)} did not, ${esc(i.pending)} on the way` : ""]
      .filter(Boolean).join(" · ");
  } catch { line.textContent = ""; }
  setTimeout(pollScore, 10000);
}

async function pollStream() {
  try { showStream(await get("/v1/platform/replay")); } catch { showStream(null); }
  setTimeout(pollStream, S.stream?.pace === "fast" ? 2000 : 4000);      // a fast clock ticks every 5 s
}

async function refreshRail() {
  const rows = await rail.refresh();
  paintHouses(rows);
  if (S.follow) {
    const next = rows.find((r) => phaseOf(r) === "investigating") || rows.find((r) => r.state !== "superseded");
    if (next && next.investigation_id !== stage.id) select(next.investigation_id, { auto: true });
  }
}

async function select(id, { auto = false } = {}) {
  if (!auto) S.follow = false;
  rail.select(id);
  S.drawn?.clearLooks();
  await stage.open(id);
  const d = stage.detail();
  S.causes = newCauses();
  for (const e of d?.trace || []) applyEvent(S.causes, e);
  if (d?.resource?.proposal) fromProposal(S.causes, d.resource.proposal.hypotheses);
  renderCauses($("causes"), S.causes, S.families);
  S.drawn?.setSubject(d?.verdict?.node_id);
}

function onAudit(e) {
  if (["agent_turn", "proposal", "policy_decision", "superseded", "agent_finished", "context",
       "hypotheses_initial", "execution_result", "action_rejected"].includes(e.type)) {
    clearTimeout(railTimer);
    railTimer = setTimeout(refreshRail, e.type === "agent_turn" ? 1200 : 300);
  }
  stage.onEvent(e);
  const d = stage.detail();
  if (d && e.incident_id === d.resource?.incident_id && (e.type === "hypotheses_updated" || e.type === "hypotheses_initial")) {
    const moved = applyEvent(S.causes, e);
    renderCauses($("causes"), S.causes, S.families, moved);
  }
}

async function loadFeeder() {
  try {
    S.feeder = await get("/v1/platform/feeder");
  } catch (e) {
    S.feeder = { source: `unavailable (${e.message})`, houses: [], branches: [] };
  }
  S.drawn = drawFeeder($("feeder"), S.feeder, {
    onPick: (house) => {
      const row = rail.rows().find((r) => (r.nodes || []).includes(house) && r.state !== "superseded");
      if (row) select(row.investigation_id);
    },
  });
  const fig = $("feeder").parentElement;
  fig.querySelector(".drawing-note")?.remove();
  if (!S.drawn) {
    fig.insertAdjacentHTML("beforeend", `<div class="drawing-note"><p>The grid graph does not answer, so the feeder
      cannot be drawn. Incidents are still listed and investigated.</p>
      <details><summary>Why</summary><p class="note">${esc(S.feeder.source)}</p></details></div>`);
  }
  titleBlock($("titleBlock"), S.feeder, S.drawn);
  $("place").textContent = S.drawn ? `Low-voltage feeder, ${S.drawn.houses.length} houses` : "Low-voltage feeder";
}

async function footer() {
  try {                                    // only the replay stack answers this: the footer then names the recording
    const run = await get("/v1/platform/run");
    const d = new Date(run.from);
    $("footer").textContent = `Recorded run ${run.folder}, ${d.toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" })}.`;
    return;
  } catch { /* the live platform: no recorded run */ }
  try {
    const i = await get("/v1/platform/integrations");
    $("footer").textContent = `Contract ${i.contract}. Policy ${i.policy.version}. Every step is written to a hash-chained audit log.`
      + (i.demo_recorded ? ` The finished cases from ${i.demo_recorded} were recorded on this platform and ship with the repository; new ones run live.` : "");
  } catch { /* the footer is optional */ }
}

// ---------------------------------------------------------------- start
async function start() {
  await signIn();
  S.families = S.agent.families || {};
  showAgent();
  showBudget(S.agent);
  rail = createRail($("incidentList"), $("railEmpty"), { onSelect: (id) => select(id) });
  stage = createStage($("case"), {
    onLook: (houses, opts) => S.drawn?.look(houses, opts),
    onDecided: (newId) => { refreshRail(); if (newId) select(newId); },
  });
  renderCauses($("causes"), S.causes, S.families);
  await Promise.all([loadFeeder(), refreshRail()]);   // a slow graph never holds the incident list back
  paintHouses(rail.rows());
  pollScore();
  pollStream();
  createTryIt($("tryit"), { houses: () => S.drawn?.houses || (S.feeder?.houses || []).map((h) => h.house),
    onChange: () => stage.refreshInjection?.() }).start();
  footer();
  openStream({ onAudit, onBudget: showBudget, onState: showLink });
  document.addEventListener("keydown", (ev) => { if (!$("page-live").hidden) stage.keys(ev); });
  window.addEventListener("hashchange", route);
  route();
  installGoalCards();
  $("guideLink").onclick = (ev) => { ev.preventDefault(); location.hash = "#live"; startGuide({ force: true }); };
  setTimeout(() => startGuide(), 2500);          // first visit only, once the stage has something to point at
}

start().catch((e) => {
  document.querySelector("main").innerHTML = `<section class="page"><div class="sheet"><h2>The control room could not start</h2>
    <p>${esc(e.message)}</p><p>Check that the agent service is running, then reload.</p></div></section>`;
});
