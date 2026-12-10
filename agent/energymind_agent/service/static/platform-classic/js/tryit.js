// Try it: break one meter yourself. The stream service writes one of the dataset's measurement faults into that
// house's readings; our detector scores them like any data and the agent investigates what it finds, next in line.
// What was injected stays hidden until the agent has proposed (the platform never shows the answer first).

import { get, post, ApiError } from "./api.js";
import { esc } from "./words.js";

const STATUS = {
  queued: "Queued: it goes in after the case under investigation.",
  injecting: "Writing the fault into the readings and scoring them.",
  "waiting for the clock": "Written into the readings just ahead of the clock: the detector scores it when the clock gets there.",
  investigating: "Detected. It is the agent's next case, or its case now.",
  "waiting for the agent's proposal": "Detected. The agent is investigating it.",
  "not flagged by the detector": "Our detector did not flag it: no case was opened.",
  done: "Done.",
  failed: "It could not be injected.",
};

export function createTryIt(root, { houses, onChange }) {
  let faults = [], rows = [], timer = null;

  const describe = (r) => r.fault ? `${esc(r.fault.replaceAll("_", " "))} on ${esc(r.house)}` : `a fault on ${esc(r.house)}`;

  // the list of the visitor's injections: redrawn on every refresh (the form is drawn once, so a choice in progress
  // is never wiped)
  const renderList = () => {
    const mine = rows.slice(-3).reverse();
    const box = root.querySelector("#tryList");
    if (!box) return;
    box.innerHTML = mine.length ? `<ol class="tryit-list">${mine.map((r) => `<li data-status="${esc(r.status)}">
        <b>${describe(r)}</b>, readings of ${esc(String(r.data_start).slice(5, 16).replace("T", " "))}
        <span class="note">${esc(STATUS[r.status] || (r.status.startsWith("stopped") ? "Stopped: the stream stopped before its case was investigated." : r.status))}${r.error ? ` ${esc(r.error)}` : ""}</span></li>`).join("")}</ol>` : "";
  };

  const render = () => {
    root.innerHTML = `
      <h2>Try it</h2>
      <p class="note">Break one meter yourself. The fault is written into that house's readings; our detector and the
        agent then handle it like any data.</p>
      <form class="tryit-form" id="tryForm">
        <label>House <select id="tryHouse">${houses().map((h) => `<option>${esc(h)}</option>`).join("")}</select></label>
        <label>Fault <select id="tryFault">${faults.map((f) => `<option value="${esc(f.fault)}">${esc(f.fault.replaceAll("_", " "))}</option>`).join("")}</select></label>
        <p class="note" id="tryWhat"></p>
        <button class="primary" ${faults.length ? "" : "disabled"}>Inject the fault</button>
        <p class="note" id="tryOut" role="status"></p>
      </form>
      <div id="tryList"></div>`;
    const what = () => {
      const f = faults.find((x) => x.fault === root.querySelector("#tryFault").value);
      root.querySelector("#tryWhat").textContent = f ? f.description : "";
    };
    root.querySelector("#tryFault")?.addEventListener("change", what);
    if (faults.length) what();
    root.querySelector("#tryForm").onsubmit = async (ev) => {
      ev.preventDefault();
      const out = root.querySelector("#tryOut");
      out.textContent = "Sending.";
      try {
        const r = await post("/v1/platform/try", { house: root.querySelector("#tryHouse").value,
          fault: root.querySelector("#tryFault").value });
        out.textContent = `Injected into ${r.house}, readings of ${String(r.data_start).slice(5, 16).replace("T", " ")} onward.`;
        await refresh();
      } catch (e) {
        out.textContent = e instanceof ApiError ? e.message : `Not sent: ${e.message}`;
      }
    };
  };

  const refresh = async () => {
    try { rows = await get("/v1/platform/try"); } catch { rows = []; }
    renderList();
    onChange && onChange(rows);
    clearTimeout(timer);
    const active = rows.some((r) => ["queued", "injecting", "investigating", "waiting for the agent's proposal"].includes(r.status));
    timer = setTimeout(refresh, active ? 4000 : 15000);
  };

  return {
    async start() {
      try {
        faults = await get("/v1/platform/try/faults");
        render();
      } catch (e) {
        root.innerHTML = `<h2>Try it</h2><p class="note">${esc(e instanceof ApiError && e.status === 503
          ? "The stream service is unreachable, so no fault can be injected now. Everything else works."
          : `Not available: ${e.message}`)}</p>`;
        return;
      }
      await refresh();
    },
    rows: () => rows,
    refresh,
  };
}
