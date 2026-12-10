// The feeder as a one-line diagram, drawn from the grid graph the agent uses (Neo4j through the node context).
// A tree from the supply point: depth along x, houses on their own bus; cable stubs that feed no house are pruned.

import { esc } from "./words.js";

const NS = "http://www.w3.org/2000/svg";
const el = (name, attrs = {}, parent) => {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
};

// "house_09" -> "H09" on the drawing; the full name is in the tooltip and everywhere else
export const shortName = (id) => { const m = /(\d+)$/.exec(id); return m ? `H${m[1]}` : id; };

export function drawFeeder(svg, feeder, { onPick } = {}) {
  svg.replaceChildren();
  const houses = (feeder.houses || []).filter((h) => h.bus);
  const branches = feeder.branches || [];
  if (!houses.length || !branches.length) return null;

  const adj = new Map();
  const link = (a, b, br) => { if (!adj.has(a)) adj.set(a, []); adj.get(a).push([b, br]); };
  for (const br of branches) { link(br.from, br.to, br); link(br.to, br.from, br); }
  const root = (feeder.ext_grids || [])[0] || feeder.trafo_bus || branches[0].from;

  // breadth-first tree from the supply point
  const parent = new Map([[root, null]]), via = new Map(), depth = new Map([[root, 0]]), order = [root];
  for (let i = 0; i < order.length; i++) {
    for (const [nxt, br] of adj.get(order[i]) || []) {
      if (parent.has(nxt)) continue;
      parent.set(nxt, order[i]); via.set(nxt, br); depth.set(nxt, depth.get(order[i]) + 1); order.push(nxt);
    }
  }
  const atBus = new Map();
  for (const h of houses) { if (!atBus.has(h.bus)) atBus.set(h.bus, []); atBus.get(h.bus).push(h); }

  // keep only the buses on a path to a house
  const keep = new Set();
  for (const bus of atBus.keys()) for (let b = bus; b != null && !keep.has(b); b = parent.get(b)) keep.add(b);
  const kids = new Map();
  for (const b of order) {
    const p = parent.get(b);
    if (p != null && keep.has(b)) { if (!kids.has(p)) kids.set(p, []); kids.get(p).push(b); }
  }

  // y: leaves in depth-first order, inner buses centred on their children; x: depth
  const rowH = 46, y = new Map();
  let row = 0;
  const place = (b) => {
    const ch = (kids.get(b) || []).sort((a, c) => (atBus.has(a) ? 0 : 1) - (atBus.has(c) ? 0 : 1));
    const slots = Math.max(1, (atBus.get(b) || []).length);
    if (!ch.length) { y.set(b, (row + (slots - 1) / 2) * rowH); row += slots; return; }
    ch.forEach(place);
    y.set(b, ch.reduce((s, c) => s + y.get(c), 0) / ch.length);
  };
  place(root);
  // a bus that only passes a cable on (no house, one branch onward) takes no column of its own
  const col = new Map([[root, 0]]);
  const walk = (b) => {
    for (const k of kids.get(b) || []) {
      const pass = b !== root && (kids.get(b) || []).length === 1 && !atBus.has(b);
      col.set(k, col.get(b) + (pass ? 0 : 1));
      walk(k);
    }
  };
  walk(root);
  const maxDepth = Math.max(...[...keep].map((b) => col.get(b)));
  const colW = 92, padL = 84, padR = 110, top = 30;      // the drawing is sized to the feeder, then scaled to fit
  const W = padL + maxDepth * colW + padR;
  const H = row * rowH + top + 20;
  const x = (b) => padL + col.get(b) * colW;
  const Y = (b) => top + y.get(b);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  const gCables = el("g", {}, svg), gMarks = el("g", {}, svg), gHouses = el("g", {}, svg);
  const cableEls = new Map();
  for (const b of keep) {
    const p = parent.get(b);
    if (p == null) continue;
    const d = `M${x(p)} ${Y(p)} V${Y(b)} H${x(b)}`;
    const path = el("path", { d, class: "cable" }, gCables);
    const br = via.get(b);
    cableEls.set(br.id, path);
    if (br.type === "trafo") {
      const mx = (x(p) + x(b)) / 2;
      const t = el("g", { class: "trafo" }, gMarks);
      el("circle", { cx: mx - 6, cy: Y(b), r: 10 }, t);
      el("circle", { cx: mx + 6, cy: Y(b), r: 10 }, t);
      el("title", {}, t).textContent = "Transformer";
    }
  }
  el("line", { x1: 12, y1: Y(root), x2: padL, y2: Y(root), class: "grid-in" }, gMarks);
  const lab = el("text", { x: 12, y: Y(root) - 12, class: "supply" }, gMarks);
  lab.textContent = "MV supply";
  for (const b of keep) if ((kids.get(b) || []).length > 1 || atBus.has(b)) el("circle", { cx: x(b), cy: Y(b), r: 2.6, class: "bus" }, gMarks);

  const nodes = new Map(), powers = new Map(), verdicts = new Map();
  for (const [bus, hs] of atBus) {
    if (!keep.has(bus)) continue;
    hs.forEach((h, i) => {
      const cy = Y(bus) + (i - (hs.length - 1) / 2) * rowH;
      const g = el("g", { class: "house", tabindex: "0", role: "button", "data-house": h.house,
        "aria-label": `${h.house}${h.has_pv ? ", solar" : ""}${h.has_battery ? ", battery" : ""}` }, gHouses);
      if (hs.length > 1) el("path", { d: `M${x(bus)} ${Y(bus)} V${cy} H${x(bus) + 14}`, class: "cable" }, gCables);
      el("rect", { x: x(bus) + 14, y: cy - 13, width: 56, height: 26, rx: 2 }, g);
      el("rect", { x: x(bus) + 9, y: cy - 18, width: 66, height: 36, rx: 4, class: "ring" }, g);
      const t = el("text", { x: x(bus) + 42, y: cy + 1, "text-anchor": "middle" }, g);
      t.textContent = shortName(h.house);
      const marks = [h.has_pv ? "PV" : "", h.has_battery ? "Batt." : ""].filter(Boolean).join(" ");
      if (marks) {                         // under the box, clear of the cable to the next house
        const s = el("text", { x: x(bus) + 42, y: cy + 21, class: "sym", "text-anchor": "middle" }, g);
        s.textContent = marks;
      }
      el("title", {}, g).textContent = `${h.house}${h.meter_id ? `, meter ${h.meter_id}` : ""}${h.pv_kwp ? `, ${h.pv_kwp} kWp solar` : ""}`;
      // the house's active power at the step the feeder clock just scored (filled by setPower)
      const pw = el("text", { x: x(bus) + 73, y: cy - 4, class: "power", "text-anchor": "start" }, g);   // right of the box, above the cable
      powers.set(h.house, pw);
      // the model's verdict on this house at the step just scored (filled by setVerdict, design 5.8)
      const vd = el("text", { x: x(bus) + 73, y: cy + 9, class: "verdict", "text-anchor": "start" }, g);
      verdicts.set(h.house, vd);
      g.addEventListener("click", () => onPick && onPick(h.house));
      g.addEventListener("keydown", (ev) => { if (ev.key === "Enter") onPick && onPick(h.house); });
      nodes.set(h.house, g);
    });
  }

  return {
    houses: [...nodes.keys()],
    shown: { buses: keep.size, cables: cableEls.size },
    setState(house, state) { const g = nodes.get(house); if (g) g.dataset.state = state || "quiet"; },
    setPower(house, kw) {
      const t = powers.get(house);
      if (t) t.textContent = kw == null ? "" : `${Number(kw).toFixed(1)} kW`;
    },
    setVerdict(house, v) {
      const t = verdicts.get(house);
      if (!t) return;
      if (!v) { t.textContent = ""; return; }
      const word = v.label === "normal" ? "normal" : v.fault ? v.fault.split(":")[0].replaceAll("_", " ")
        : { measurement_problem: "meter fault", physical_event: "grid event", unresolved: "unsure" }[v.label] || v.label;
      t.textContent = `${word} ${Math.round((v.p || 0) * 100)} %`;
      if (t.dataset.label && t.dataset.label !== v.label) { t.classList.remove("changed"); void t.getBBox(); t.classList.add("changed"); }
      t.dataset.label = v.label;
    },
    setSubject(house) { for (const [h, g] of nodes) g.classList.toggle("subject", h === house); },
    look(list, { pulse = true } = {}) {
      for (const h of list) {
        const g = nodes.get(h);
        if (!g) continue;
        g.classList.add("looked");
        if (pulse) { g.classList.remove("pulse"); void g.getBBox(); g.classList.add("pulse"); }
      }
    },
    clearLooks() { for (const g of nodes.values()) g.classList.remove("looked", "pulse"); },
    path(branchIds) {
      for (const p of cableEls.values()) p.classList.remove("path");
      for (const id of branchIds || []) cableEls.get(id)?.classList.add("path");
    },
  };
}

export function titleBlock(node, feeder, drawn) {
  const rows = [
    ["Feeder", feeder.feeder || "FDR-1"],
    ["Drawn from", feeder.source === "node_context" ? "the grid graph" : "not available"],
    ["Snapshot", feeder.snapshot || "unknown"],
    ["Houses", String(drawn ? drawn.houses.length : 0)],
  ];
  node.innerHTML = rows.map(([k, v]) => `<span>${esc(k)}</span><span>${esc(v)}</span>`).join("");
}
