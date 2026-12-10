// Results: our detector and the agent on data with known answers, scored against the labels after each run.
// Every number comes from /v1/platform/results (results/agent/ml_impact_agent.json).

import { get } from "./api.js";
import { esc, pct } from "./words.js";
import { marker } from "./goals.js";

const n = (x) => (x == null ? "not measured" : esc(x));
const share = (x) => (x == null ? "not measured" : pct(x));
const day = (s) => { const d = new Date(String(s || "").slice(0, 10)); return isNaN(d) ? esc(s || "") : d.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" }); };

// Our detector, measured by our scripts on the test blocks (results/detector/v4_test.json), beside the scores
// reported when it was trained (v4: on the validation blocks).
const num = (x, d = 2) => (x == null ? "not measured" : Number(x).toFixed(d));
function hardNegatives(h) {
  if (!h || !h.windows) return "";
  const kinds = Object.entries(h.per_kind || {}).sort((a, b) => b[1].windows - a[1].windows);
  return `<h2 style="margin-top:24px">Normal events made to look like faults</h2>
      <p>The test blocks also hold ${esc(h.windows)} normal events built to fool a detector: a cloud passing, a meter
        exchanged, a family away on holiday, a heavy load day. They are not faults. The detector raised an alarm on
        ${esc(h.alarmed)} of them (${pct(h.alarmed_share)}). Each one would reach the agent, which checks it against the
        physics before anything can happen.</p>
      <table class="compare"><thead><tr><th scope="col">Normal event</th><th scope="col">Windows</th>
        <th scope="col">Raised an alarm</th></tr></thead>
        <tbody>${kinds.map(([k, v]) => `<tr><th scope="row">${esc(k.replace(/^hn_/, "").replaceAll("_", " "))}</th>
          <td class="num">${esc(v.windows)}</td><td class="num">${esc(v.alarmed)}</td></tr>`).join("")}</tbody></table>`;
}
function detectorSection(d) {
  if (!d) return `<section class="sheet"><h2>The detector</h2><p class="note">Not measured yet: run
    services benchmark.detector_eval on the test blocks.</p></section>`;
  const t = d.training_report || {}, det = d.detect || {};
  const reportedOn = t.on ? "Measured on validation while tuning" : "Reported at training";
  const rows = [
    ["Macro F1, every type of the model (a disabled type counts 0)", d.macro_f1_all_types, t.macro_f1],
    ["Macro F1, over the types the model detects", d.macro_f1, null],
    ["Detection precision (an alarm is a real anomaly)", det.precision, t.detect_precision],
    ["Detection recall (an anomalous step raises an alarm)", det.recall, t.detect_recall],
    ["Events found, mean over types", d.event_recall_macro, t.event_recall_macro],
    ["False alarms per house and day", d.false_alarms_per_house_day, t.false_alarms_per_house_day],
  ];
  const types = Object.entries(d.per_type || {});
  return `<section class="sheet">
      <h2>The detector, on data it never trained on ${marker(1)}</h2>
      <p>Our detector, run by the platform's own streaming runtime, scored every 15-minute step of
        the test blocks (${esc((d.blocks || []).join(", "))}) on ${esc(d.houses)} houses. The labels were opened only
        afterwards. ${t.on ? "The scores measured on the validation blocks while the model was tuned"
          : "The scores reported when the model was trained"} sit beside the ones we measured.</p>
      <table class="compare"><thead><tr><th scope="col">Measure</th><th scope="col">Our measurement</th>
        <th scope="col">${esc(reportedOn)}</th></tr></thead>
        <tbody>${rows.map(([k, a, b]) => `<tr><th scope="row">${esc(k)}</th><td class="num">${num(a, 3)}</td>
          <td class="num">${num(b, 3)}</td></tr>`).join("")}</tbody></table>
      <h2 style="margin-top:24px">By anomaly type</h2>
      <table class="compare"><thead><tr><th scope="col">Anomaly</th><th scope="col">Events</th><th scope="col">Found</th>
        <th scope="col">Step precision</th><th scope="col">Step recall</th></tr></thead>
        <tbody>${types.map(([k, v]) => typeof v === "string"
          ? `<tr><th scope="row">${esc(k.replaceAll("_", " "))}</th><td class="num" colspan="4">${esc(v)}</td></tr>`
          : `<tr><th scope="row">${esc(k.replaceAll("_", " "))}</th><td class="num">${esc(v.events)}</td>
             <td class="num">${esc(v.events_found)}</td><td class="num">${num(v.precision)}</td>
             <td class="num">${num(v.recall)}</td></tr>`).join("")}</tbody></table>
      ${hardNegatives(d.hard_negatives)}
      <p class="note">${esc(d.note || "")} Events found counts each event once per house it touched; the training
        report counts events differently, and runs of alarm steps are split differently for false alarms.</p>
    </section>`;
}

// What the trust layer adds: the same verdicts acted on by the Phase 1 rule alone, and by our agent and policy.
function valueStrip(r) {
  const s = r.summary || {}, rule = s.phase1 || {}, ag = s.agent || {}, d = r.detector || {};
  if (!r.available && !r.detector) return "";
  const cell = (v, kind = "") => `<td class="num${kind}">${v == null ? "not measured" : esc(v)}</td>`;
  const rows = [
    ["Real events or false alarms 'repaired' automatically", rule.wrong_repairs, ag.wrong_repairs, true],
    ["The true cause wrongly ruled out", rule.true_cause_ruled_out, ag.true_cause_ruled_out, true],
    ["The true cause kept open", null, ag.true_family_kept != null ? pct(ag.true_family_kept) : null],
    ["The true cause backed by evidence", null, ag.true_cause_supported != null ? pct(ag.true_cause_supported) : null],
  ];
  return `<section class="sheet value">
      <h2>What the trust layer adds ${marker(3)}</h2>
      <p>Detection alone acts on a score. Our layer checks every alarm against the grid's physics and lets a versioned
        policy, not the model, decide what may happen. Measured on the same verdicts${ag.events ? ` (${esc(ag.events)} events)` : ""}:</p>
      <table class="compare"><thead><tr><th scope="col"></th><th scope="col">Detection + Phase 1 rule</th>
        <th scope="col">Detection + our agent and policy</th></tr></thead>
        <tbody>${rows.map(([k, a, b, lower]) => `<tr><th scope="row">${esc(k)}</th>${cell(a, lower && a > 0 ? " badn" : "")}
          ${cell(b, lower && b === 0 ? " good" : "")}</tr>`).join("")}</tbody></table>
      ${d.detect ? `<p class="note">Our detector on data it never trained on: an alarm is a real anomaly ${pct(d.detect.precision)}
        of the time, and it raises one on ${pct(d.detect.recall)} of anomalous steps.</p>` : ""}
    </section>`;
}

// Running it: the brief's business scope, from measured tokens per investigation and declared limits and prices.
function runningSection(c) {
  if (!c) return "";
  const k = (x) => (x == null ? "not measured" : `${Math.round(x / 1000)}k`);
  const months = c.per_month;
  return `<section class="sheet">
      <h2>Running it</h2>
      <div class="two">
        <div>
          <h3>What one investigation costs</h3>
          <dl class="kv">
            <dt>Model tokens, median</dt><dd>${esc(k(c.tokens_p50))} (slowest 5 %: ${esc(k(c.tokens_p95))})</dd>
            <dt>Model calls, median</dt><dd>${esc(c.calls_p50 ?? "not measured")}</dd>
            <dt>On the free tier</dt><dd>about ${esc(c.free_tier_investigations_per_day ?? "?")} investigations a day
              (${esc(k(c.limits?.tokens_per_day))} tokens a day on ${esc(c.model || "the model")})</dd>
            <dt>Measured on</dt><dd>${esc(c.investigations)} investigations of our live stack</dd>
          </dl>
          ${months ? `<table class="compare"><thead><tr><th scope="col">Investigations a day</th><th scope="col">Per month, USD</th></tr></thead>
            <tbody>${months.map((m) => `<tr><th scope="row">${esc(m.investigations_per_day)}</th>
              <td class="num">${esc(m.usd_low)} to ${esc(m.usd_high)}</td></tr>`).join("")}</tbody></table>`
            : `<p class="note">The paid tier's price is not set in configs/running_cost.yaml, so no monthly cost is shown.</p>`}
        </div>
        <div>
          <h3>Deploying and keeping it right</h3>
          <dl class="kv">
            <dt>Deployment</dt><dd>One Docker stack per feeder: the services, the graph (Neo4j), the case index (Qdrant), PostgreSQL and the agent.</dd>
            <dt>Continuous training</dt><dd>A new detector bundle passes the leakage audit, is measured on held-out blocks, and only then serves.</dd>
            <dt>Integration</dt><dd>Versioned contracts and ports: a utility's own meter feed, detector, approvals or model plug in without code changes.</dd>
            <dt>Calibration</dt><dd>Law tolerances and check thresholds are learned per site on its own clean history.</dd>
          </dl>
        </div>
      </div>
    </section>`;
}

// design 5.6: the scorecard of this platform, measured live (the model, the agent, the escalations, the inspections)
function scorecardSection(s) {
  if (!s) return "";
  const reasons = Object.entries(s.to_a_person?.by_reason || {}).map(([k, v]) => `${esc(k.replaceAll("_", " "))}: ${esc(v)}`).join(", ");
  const ev = s.evaluation;
  return `<section class="sheet"><h2>Live scorecard ${marker(3)}</h2>
    <p class="note">Measured on this platform's own cases since it started, from the audit trail.</p>
    <dl class="kv">
      <dt>Cases</dt><dd>${esc(s.cases)}</dd>
      <dt>Handled by the agent alone</dt><dd>${esc(s.closed_by_agent)}${s.closed_by_weighing ? ` (${esc(s.closed_by_weighing)} on the weighed evidence)` : ""}</dd>
      <dt>Not acted on</dt><dd>${esc(s.not_acted ?? 0)} <span class="note">(every action refused, e.g. evidence too old when a case resumed after a restart)</span></dd>
      <dt>Sent to a person</dt><dd>${esc(s.to_a_person?.total ?? 0)}${reasons ? ` (${reasons})` : ""}</dd>
      <dt>The model's suspect, tested</dt><dd>${esc(s.model?.confirmed ?? 0)} confirmed, ${esc(s.model?.contradicted ?? 0)} contradicted</dd>
      <dt>Inspections (simulated)</dt><dd>${esc(s.inspections?.confirmed ?? 0)} found a cause the agent kept, ${esc(s.inspections?.contradicted ?? 0)} did not, ${esc(s.inspections?.pending ?? 0)} on the way</dd>
      <dt>Median time to a decision</dt><dd>${s.seconds_to_decision?.median == null ? "none yet" : `${esc(Math.round(s.seconds_to_decision.median))} s`}</dd>
      <dt>The agent's own closures, checked after the fact</dt><dd>${ev ? `${esc(ev.correct)} right, ${esc(ev.wrong)} wrong, ${esc(ev.unknown)} unknown, of ${esc(ev.closed_by_agent)}`
        : esc(s.evaluation_why || "not available")}</dd>
    </dl></section>`;
}

// design 2026-11-28: the weighing threshold, measured on events the detector never trained on
function belief_calibrationSection(b) {
  if (!b) return "";
  const t = b.by_threshold?.[String(b.close_min)];
  return `<section class="sheet"><h2>When the agent may close a case alone</h2>
    <p>${b.close_min >= 1 ? `Not yet: ${esc(b.reason)}. Every case goes to a person, with its weighed evidence.`
      : `At ${Math.round(b.close_min * 100)} % for one meter or data fault: on ${esc(b.held_out_events)} held-out events,
         ${esc(t?.closed ?? 0)} would close alone and ${esc(t?.wrong ?? 0)} of them name the wrong cause (limit ${Math.round(b.limit * 100)} %).`}</p>
    <p class="note">Measured on the dataset's labelled events of blocks the detector never trained on; only the reversible flag
      ever runs on such a closure.</p></section>`;
}

export async function render(node) {
  let score = null;
  try { score = await get("/v1/platform/scorecard"); } catch { score = null; }
  const r = await get("/v1/platform/results");
  if (!r.available) {
    node.innerHTML = `<h1>Results</h1>${scorecardSection(score)}${valueStrip(r)}${detectorSection(r.detector)}<div class="sheet"><p>${esc(r.why)}</p></div>${runningSection(r.running)}`;
    return;
  }
  const s = r.summary || {}, rule = s.phase1 || {}, all = s.agent || {}, done = s.agent_concluded_only || all;
  const fellBack = all.agent_unavailable ?? 0;
  const rows = [
    ["Wrong data repairs: a real event or a false alarm “repaired”", rule.wrong_repairs, all.wrong_repairs, done.wrong_repairs, "lower"],
    ["Correct automatic repairs of a true meter fault", rule.correct_repairs, all.correct_repairs, done.correct_repairs, ""],
    ["The true cause stays open", null, share(all.true_family_kept), share(done.true_family_kept), "share"],
    ["The true cause is backed by evidence", null, share(all.true_cause_supported), share(done.true_cause_supported), "share"],
    ["The true cause is wrongly ruled out", rule.true_cause_ruled_out, all.true_cause_ruled_out, done.true_cause_ruled_out, "lower"],
    ["A person decides on a real anomaly", share(rule.human_load_real), share(all.human_load_real), share(done.human_load_real), ""],
  ];
  const cell = (v, kind) => `<td class="num${kind === "lower" && v === 0 ? " good" : kind === "lower" && v > 0 ? " badn" : ""}">${v == null ? "not measured" : esc(v)}</td>`;
  const byType = Object.entries(all.by_truth || {}).sort((a, b) => b[1].n - a[1].n);
  node.innerHTML = `
    <h1>Results, measured</h1>
    ${scorecardSection(score)}${belief_calibrationSection(r.belief_calibration)}
    <p class="standfirst">What the detector and the agent did on data with known answers. The answers were opened only
      after each run, to score it.</p>

    ${valueStrip(r)}

    ${detectorSection(r.detector)}

    <section class="sheet">
      <h2>What the agent did on the detector's own data</h2>
      <p>Our detector scored ${day(r.from)} to ${day(r.to)} of ${esc(r.dataset || "the dataset")}.
        Each event went to the agent, and the same verdicts were also given to the Phase 1 rule.</p>
      <h2>The same events, two ways of acting</h2>
      <p>The agent concluded ${n(all.agent_concluded)} of ${n(all.events)} events by itself.
        ${fellBack ? `The other ${esc(fellBack)} fell back to flagging the readings and requesting an inspection,
        because the free model tier ran out of budget: they count in the middle column, never as the agent's conclusions.` : ""}
        The Phase 1 rule acted on every house verdict (${n(rule.events)}).</p>
      <table class="compare">
        <thead><tr><th scope="col">On real anomalies and false alarms</th><th scope="col">Phase 1 rule</th>
          <th scope="col">Agent, every event</th><th scope="col">Agent, where it concluded</th></tr></thead>
        <tbody>${rows.map(([label, a, b, c, kind]) => `<tr><th scope="row">${esc(label)}</th>
          ${cell(a, kind)}${cell(b, kind)}${cell(c, kind)}</tr>`).join("")}</tbody>
      </table>
    </section>

    <div class="two">
      <section class="sheet">
        <h2>By kind of anomaly</h2>
        <table class="compare"><thead><tr><th scope="col">Anomaly</th><th scope="col">Events</th>
          <th scope="col">Cause kept open</th><th scope="col">Backed by evidence</th></tr></thead>
          <tbody>${byType.map(([t, v]) => `<tr><th scope="row">${esc(t.replaceAll("_", " "))}</th><td class="num">${esc(v.n)}</td>
            <td class="num">${share(v.family_kept)}</td><td class="num">${share(v.cause_supported)}</td></tr>`).join("")}</tbody></table>
      </section>
      <section class="sheet">
        <h2>Time and cost</h2>
        <dl class="kv">
          <dt>Time to a proposal, median</dt><dd>${done.latency_p50_s != null ? `${esc(Math.round(done.latency_p50_s))} s` : "not measured"}</dd>
          <dt>Slowest 5%</dt><dd>${done.latency_p95_s != null ? `${esc(Math.round(done.latency_p95_s))} s` : "not measured"}</dd>
          <dt>Model calls per investigation</dt><dd>${n(all.llm_calls_p50)}</dd>
        </dl>
        <p class="note">On the free model tier, 8,000 tokens a minute pace the agent to about two turns a minute;
          a paid tier brings an investigation under the three minutes of the Phase 1 report.</p>
        <h2 style="margin-top:24px">What these numbers are not</h2>
        <p class="note">Faults injected into one simulated feeder, scored on a small sample. They show how the layer
          behaves on that data, not field performance.</p>
      </section>
    </div>

    ${runningSection(r.running)}`;
}
