// The Noosphere: challenge goal 4. What this site shares with others, what never leaves it, and why; the case library
// working live on this site; peer sites drawn as the documented design (dashed, never animated as if live).

import { get, post, ApiError } from "./api.js";
import { esc, causeName } from "./words.js";
import { marker } from "./goals.js";

// design 5.7: where a card's verified cause came from, shown wherever the card is
const ORIGIN = { simulated_inspection: "from a simulated inspection", check_confirmed: "confirmed by a check, closed by the agent" };
const originTag = (o) => (ORIGIN[o] ? ` <span class="tag-origin" data-origin="${esc(o)}">${esc(ORIGIN[o])}</span>` : "");

const KIND_TITLE = { case_card: "Case cards", calibration: "Calibration insights", detector_bundle: "Detector updates" };

function drawing(d) {
  const peers = d.peers || [];
  const W = 760, H = 300, me = { x: 150, y: H / 2 };
  const at = peers.map((p, i) => ({ ...p, x: 600, y: 60 + i * ((H - 120) / Math.max(1, peers.length - 1)) }));
  const label = ["case cards", "calibration", "detector updates"];
  return `<svg class="noo" viewBox="0 0 ${W} ${H}" role="img" aria-label="This site and its peer sites, and what travels between them">
    ${at.map((p, i) => `<path class="link" d="M${me.x + 90} ${me.y} C ${me.x + 230} ${me.y}, ${p.x - 240} ${p.y}, ${p.x - 100} ${p.y}"/>
      <text class="link-label" x="${(me.x + p.x) / 2 + 10}" y="${(me.y + p.y) / 2 - 8 + (i - 1) * 6}" text-anchor="middle">${esc(label[i % 3])}</text>`).join("")}
    <g class="site live"><rect x="${me.x - 90}" y="${me.y - 44}" width="180" height="88" rx="2"/>
      <text x="${me.x}" y="${me.y - 14}" text-anchor="middle" class="name">This site</text>
      <text x="${me.x}" y="${me.y + 6}" text-anchor="middle">Feeder ${esc(d.site?.feeder || "")}, ${esc(d.site?.houses || "")} houses</text>
      <text x="${me.x}" y="${me.y + 26}" text-anchor="middle" class="state">live</text></g>
    ${at.map((p) => `<g class="site design"><rect x="${p.x - 100}" y="${p.y - 30}" width="200" height="60" rx="2"/>
      <text x="${p.x}" y="${p.y - 6}" text-anchor="middle" class="name">${esc(p.name)}</text>
      <text x="${p.x}" y="${p.y + 12}" text-anchor="middle">${esc(p.kind)}</text>
      <text x="${p.x + 96}" y="${p.y - 36}" text-anchor="end" class="state">design</text></g>`).join("")}
  </svg>`;
}

const day = (s) => { const d = new Date(s); return isNaN(d) ? esc(s || "") : d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }); };
const lawWords = (k) => k.replace(/^L\d+_/, "").replaceAll("_", " ");

function packageHtml(p) {
  if (!p) return "";
  const det = p.detector;
  return `<section class="sheet">
      <h2>This site's shareable package</h2>
      <p class="note">Stored here and ready to share: learned on this feeder's own clean history, feeder-wide values with no
        house in them. Exchanging them with peer sites is the design.</p>
      <div class="two">
        <div><h3>Law tolerances (snapshot ${esc(p.snapshot || "")})</h3>
          <table class="compare"><thead><tr><th scope="col">Law</th><th scope="col">Centre</th><th scope="col">Half-width</th>
            <th scope="col">Windows</th></tr></thead>
            <tbody>${(p.laws || []).map((l) => `<tr><th scope="row">${esc(lawWords(l.law))}</th><td class="num">${esc(Number(l.center).toFixed(3))}</td>
              <td class="num">${esc(Number(l.half_width).toFixed(3))}</td><td class="num">${esc(l.n)}</td></tr>`).join("")
              || `<tr><td colspan="4">No calibration found on this site.</td></tr>`}</tbody></table></div>
        <div><h3>Check thresholds</h3>
          <dl class="kv">${Object.entries(p.checks || {}).map(([k, v]) => `<dt>${esc(k.replaceAll("_", " "))}</dt>
            <dd>${esc(v == null ? "not learned" : Number(v).toPrecision(3))}</dd>`).join("")}</dl>
          <h3 style="margin-top:16px">Detector bundle</h3>
          ${det ? `<dl class="kv"><dt>Model</dt><dd>${esc(det.model || "")}</dd><dt>Features</dt><dd>${esc(det.features ?? "")}</dd>
            <dt>Leakage audit</dt><dd>${esc(det.suspect)} suspect, ${esc(det.expected)} expected by definition${det.stale ? " (stale)" : ""}</dd></dl>`
            : `<p class="note">No detector audit configured.</p>`}</div>
      </div>
    </section>`;
}

function reviewHtml(cands, why) {
  return `<section class="sheet">
      <h2>Waiting for review</h2>
      <p class="note">A cause recorded by an operator becomes a candidate card. A reviewer publishes it to the library, or
        declines it. Only published cards can be retrieved.</p>
      ${why ? `<p class="note">${esc(why)}</p>` : ""}
      <ul class="list review-list">${cands.map((c) => `<li data-id="${esc(c.candidate_id)}">
        <b>${esc(causeName(c.verified_cause))}</b>${originTag(c.origin)} on ${esc(c.equipment_class)}, separated by
        ${esc((c.supported_checks || []).map((x) => x.replaceAll("_", " ")).join(", ") || "no named check")}; expires ${day(c.expires_at)}
        <div class="form-row"><label>Scope <input class="scope" value="${esc(c.proposed_scope || `equipment:${c.equipment_class}`)}"></label>
          <button class="primary" data-d="approve">Publish</button><button data-d="decline">Decline</button></div>
        <p class="note out"></p></li>`).join("") || "<li>Nothing waits for review.</li>"}</ul>
    </section>`;
}

export async function render(node) {
  let d;
  try {
    d = await get("/v1/platform/noosphere");
  } catch (e) {
    node.innerHTML = `<h1>The Noosphere</h1><div class="sheet"><p>${esc(e.message)}</p></div>`;
    return;
  }
  const cards = d.cards || [], tries = (d.retrievals || []).slice().reverse();
  let cands = [], candWhy = "";
  try { cands = await get("/v1/platform/noosphere/candidates"); } catch (e) { candWhy = e.message; }
  node.innerHTML = `
    <h1>The Noosphere ${marker(4)}</h1>
    <p class="standfirst">Sites learn from each other without sharing anyone's readings. This site runs live; the peer
      sites show how the same layer would connect a factory line, a microgrid and another neighbourhood.</p>

    <section class="sheet">${drawing(d)}</section>

    <div class="two">
      <section class="sheet">
        <h2>What travels between sites</h2>
        <dl class="kv noo-kv">${(d.shared || []).map((s) => `<dt>${esc(KIND_TITLE[s.kind] || s.kind)}</dt>
          <dd>${esc(s.what)}<span class="note">For example: ${esc(s.example)}.</span></dd>`).join("")}</dl>
      </section>
      <section class="sheet">
        <h2>What never leaves a site, and why</h2>
        <dl class="kv noo-kv">${(d.local || []).map((x) => `<dt>${esc(x.what)}</dt><dd>${esc(x.why)}</dd>`).join("")}</dl>
      </section>
    </div>

    <section class="sheet">
      <h2>How a lesson travels</h2>
      <ol class="protocol">${(d.protocol || []).map((p) => `<li><span class="proto-state" data-s="${esc(p.status)}">${esc(p.status)}</span>
        ${esc(p.text)}</li>`).join("")}</ol>
    </section>

    ${reviewHtml(cands, candWhy)}

    <div class="two">
      <section class="sheet">
        <h2>This site's case library, live</h2>
        ${d.library?.available === false ? `<p class="note">${esc(d.library.why || "")}</p>` : ""}
        <ul class="list card-list">${cards.map((c) => `<li data-case="${esc(c.case_id)}"><b>${esc(causeName(c.verified_cause))}</b>${originTag(c.origin)} on ${esc(c.equipment_class || "")},
          ${esc(c.status)}, scope ${esc(c.scope)}, valid until ${day(c.valid_until)}
          <span class="note">${esc(c.case_id)}${c.status === "revoked" && c.reason ? `: ${esc(c.reason)}` : ""}</span>
          ${c.status === "approved" ? `<div class="form-row"><label>Why withdraw it <input class="why" placeholder="wrong, outdated, a duplicate"></label>
            <button data-revoke>Revoke</button></div><p class="note out"></p>` : ""}</li>`).join("")
          || "<li>No reviewed case yet. A case an operator reviews becomes a card here.</li>"}</ul>
      </section>
      <section class="sheet">
        <h2>The agent's recent searches of the library</h2>
        <ul class="list">${tries.map((x) => `<li>${esc(x.incident_id)}: ${esc(x.status)}</li>`).join("") || "<li>None yet.</li>"}</ul>
      </section>
    </div>

    ${packageHtml(d.package)}`;
  node.querySelectorAll(".card-list li[data-case] button[data-revoke]").forEach((b) => {
    b.onclick = async () => {
      const li = b.closest("li"), out = li.querySelector(".out"), why = li.querySelector(".why").value.trim();
      if (!why) { out.innerHTML = `<span class="state-bad">Say why the card is withdrawn.</span>`; return; }
      b.disabled = true;
      try {
        await post(`/v1/platform/noosphere/cards/${encodeURIComponent(li.dataset.case)}/revoke`, { reason: why });
        out.innerHTML = `<span class="state-ok">Revoked: the agent no longer retrieves it.</span>`;
        setTimeout(() => render(node), 700);
      } catch (e) {
        b.disabled = false;
        out.innerHTML = `<span class="state-bad">${e instanceof ApiError && e.status === 403 ? "Revoking needs the operator key." : esc(e.message)}</span>`;
      }
    };
  });
  node.querySelectorAll(".review-list li[data-id]").forEach((li) => li.querySelectorAll("button[data-d]").forEach((b) => {
    b.onclick = async () => {
      const out = li.querySelector(".out");
      const buttons = li.querySelectorAll("button[data-d]");
      buttons.forEach((x) => { x.disabled = true; });      // one review per card, whatever the clicking
      try {
        await post(`/v1/platform/noosphere/candidates/${encodeURIComponent(li.dataset.id)}`,
          { decision: b.dataset.d, scope: li.querySelector(".scope").value });
        out.innerHTML = `<span class="state-ok">${b.dataset.d === "approve" ? "Published to the library." : "Declined."}</span>`;
        setTimeout(() => render(node), 700);
      } catch (e) {
        buttons.forEach((x) => { x.disabled = false; });
        out.innerHTML = `<span class="state-bad">${e instanceof ApiError && e.status === 403 ? "Reviewing needs the operator key." : esc(e.message)}</span>`;
      }
    };
  }));
}
