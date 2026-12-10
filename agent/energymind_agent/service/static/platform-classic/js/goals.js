// The four goals of the TSYP14 brief, named where the platform answers them: a small numbered marker opens a card
// (what the brief asks, what we built), and a first-visit guide walks through the real page in five steps.

import { esc } from "./words.js";

export const GOALS = {
  1: { title: "Anomaly and bias detection",
    asks: "Detect equipment faults, degraded sensors, biased, corrupted or falsified readings, and tell a genuine grid event from a data-quality problem.",
    built: "Our detector scores every 15-minute step of each house from its raw readings (14 anomaly types); the agent then separates a real grid event from a measurement problem with the feeder's own physics." },
  2: { title: "Confidence and explainability",
    asks: "Every flagged event needs a confidence, a plain-language explanation and an auditable log of what was detected, concluded and why.",
    built: "Each verdict carries the model's probability and its SHAP reasons; the agent's explanation is checked claim by claim against the evidence; every step is written to a hash-chained audit trail." },
  3: { title: "Human-AI escalation and governance",
    asks: "Define what the AI may do alone and when a person decides, with an interface to review, override or approve.",
    built: "A versioned policy, never the model, decides: reversible flags run alone, inspections and repairs wait for an operator, who approves, rejects or questions the agent." },
  4: { title: "Shared learning across the noosphere",
    asks: "Share anomaly patterns, calibration insights and knowledge between sites, saying what is shared, what stays local and why.",
    built: "A reviewed case becomes a card other sites can retrieve as a hint, never as proof; raw readings never leave the house." },
};

export const marker = (n) => `<button type="button" class="goal-mark" data-goal="${n}"
  aria-label="Challenge goal ${n}: ${esc(GOALS[n].title)}" title="Challenge goal ${n}: ${esc(GOALS[n].title)}">${n}</button>`;

// ---------------------------------------------------------------- the card a marker opens
let card = null;

function closeCard() { card?.remove(); card = null; }

function openCard(btn) {
  closeCard();
  const g = GOALS[btn.dataset.goal];
  card = document.createElement("div");
  card.className = "goal-card";
  card.setAttribute("role", "dialog");
  card.innerHTML = `<p class="goal-n">Challenge goal ${esc(btn.dataset.goal)}</p><h3>${esc(g.title)}</h3>
    <p><b>The brief asks:</b> ${esc(g.asks)}</p><p><b>We built:</b> ${esc(g.built)}</p>
    <button type="button" class="goal-close">Close</button>`;
  document.body.appendChild(card);
  const r = btn.getBoundingClientRect();
  const left = Math.min(window.innerWidth - card.offsetWidth - 12, Math.max(12, r.left + window.scrollX - 12));
  card.style.left = `${left}px`;
  card.style.top = `${r.bottom + window.scrollY + 8}px`;
  card.querySelector(".goal-close").onclick = closeCard;
  card.querySelector(".goal-close").focus();
}

export function installGoalCards() {
  document.addEventListener("click", (ev) => {
    const b = ev.target.closest(".goal-mark");
    if (b) { ev.preventDefault(); ev.stopPropagation(); openCard(b); return; }
    if (card && !ev.target.closest(".goal-card")) closeCard();
  });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") { closeCard(); endGuide(); } });
}

// ---------------------------------------------------------------- the first-visit guide
const STEPS = [
  { sel: "#feeder", goal: 1, text: "The feeder, drawn from our grid graph. Houses our detector has just flagged turn red; the one the agent is investigating turns amber." },
  { sel: ".subject", goal: 1, text: "A verdict from our detector: what it flagged, how sure the model is, and why, by its SHAP attribution." },
  { sel: "#turns", goal: 2, text: "The agent investigating: each step is a tool it chose (the grid graph, the readings, the physical laws), shown as it lands." },
  { sel: ".gate", goal: 3, text: "The policy decides what may happen, never the model: reversible flags run alone, anything else waits for you." },
  { sel: "#tryit", goal: 1, text: "Try it yourself: break a meter, and watch our detector and the agent handle it. The answer is revealed after the agent's proposal." },
];
const SEEN = "em.guide.seen";
let step = -1, box = null;

function endGuide() {
  if (step < 0) return;
  step = -1;
  box?.remove(); box = null;
  document.querySelectorAll(".guide-target").forEach((n) => n.classList.remove("guide-target"));
  try { localStorage.setItem(SEEN, "1"); } catch { /* a private window: the guide may show again */ }
}

function show(k) {
  const shown = STEPS.map((s, i) => [s, i]).filter(([s]) => document.querySelector(s.sel));
  if (!shown.length) return endGuide();
  step = Math.max(0, Math.min(k, shown.length - 1));
  const [s] = shown[step];
  document.querySelectorAll(".guide-target").forEach((n) => n.classList.remove("guide-target"));
  const target = document.querySelector(s.sel);
  target.classList.add("guide-target");
  target.scrollIntoView({ block: "center", behavior: "smooth" });
  box ||= document.body.appendChild(Object.assign(document.createElement("div"), { className: "guide" }));
  box.setAttribute("role", "dialog");
  box.innerHTML = `<p class="goal-n">${step + 1} of ${shown.length} · challenge goal ${s.goal}: ${esc(GOALS[s.goal].title)}</p>
    <p>${esc(s.text)}</p>
    <div class="guide-buttons"><button type="button" data-g="end">Close</button>
      ${step > 0 ? `<button type="button" data-g="back">Back</button>` : ""}
      <button type="button" class="primary" data-g="next">${step === shown.length - 1 ? "Done" : "Next"}</button></div>`;
  box.querySelector('[data-g="end"]').onclick = endGuide;
  box.querySelector('[data-g="back"]')?.addEventListener("click", () => show(step - 1));
  box.querySelector('[data-g="next"]').onclick = () => (step === shown.length - 1 ? endGuide() : show(step + 1));
  box.querySelector('[data-g="next"]').focus();
}

export function startGuide({ force = false } = {}) {
  if (!force) {
    try { if (localStorage.getItem(SEEN)) return; } catch { /* no storage: show it */ }
  }
  show(0);
}
