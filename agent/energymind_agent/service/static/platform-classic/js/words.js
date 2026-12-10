// How the interface names things: plain words for the system's identifiers. Display copy only.

export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

export const FAMILIES = [
  ["grid", "The grid"],
  ["measurement", "The meter"],
  ["asset", "The customer's equipment"],
  ["benign", "Normal life"],
];

const CHANNEL = { v: "voltage", p: "active power", q: "reactive power", i: "current", s: "apparent power",
  pv: "solar output", soc: "battery charge", meter2: "second meter", irradiance: "roof irradiance sensor" };

export function causeName(name) {
  const [kind, channel] = String(name).split(":");
  const base = kind.replaceAll("_", " ");
  if (!channel) return base;
  const ch = CHANNEL[channel.split("_")[0]] || channel;
  return `${base} (${ch})`;
}

const LAWS = {
  L1: "Ohm's law at the meter", L2: "Power triangle", L3: "Frequency agreement", L4: "Kirchhoff, active power",
  L5: "Kirchhoff, reactive power", L6: "Cable voltage drop", L7: "Voltage sensitivity", L8: "Energy register",
  L10: "Solar output bounds", L12: "Transformer loading", L13: "Device limits", L14: "Battery energy balance",
  L15: "Battery charging", L16: "Backup supply", L17: "Solar against neighbours", L18: "Data completeness",
};
export function lawName(id) {
  const short = String(id).split("_")[0];
  return LAWS[short] ? `${LAWS[short]} (${short})` : String(id).replaceAll("_", " ");
}

const CHECKS = {
  neighbour_voltage_consistency: "neighbours' voltage", upstream_voltage_consistency: "transformer voltage",
  feeder_power_balance: "feeder power balance", neighbour_pv_consistency: "neighbours' solar",
  load_context: "load pattern", phase_balance: "phase balance", frozen_run: "frozen register",
  replay_match: "replayed values", noise_level: "noise level", check_meter_agreement: "second meter",
};
export const checkName = (id) => CHECKS[id] || String(id).replaceAll("_", " ");

const RELATIONS = { supply_path: "its supply path", zone: "the houses around it", same_bus: "its bus",
  meters: "its meters", equipment: "its equipment" };
const WINDOWS = { incident: "during the incident", hour_before: "in the hour before", day_before: "a day earlier" };

// one line per agent turn: what it chose to do, in its own terms
export function toolSentence(tool, args = {}) {
  const node = args.node_id ? esc(args.node_id) : "";
  switch (tool) {
    case "get_node_context": return `Read the grid around ${node}`;
    case "explore_grid": return `Walked the graph: ${esc(RELATIONS[args.relation] || args.relation)} of ${node}`;
    case "get_measurements": return `Pulled ${esc([...new Set((args.channels || []).map((c) => CHANNEL[c.split("/")[0]] || c))].join(", "))} for ${esc((args.node_ids || []).length)} house${(args.node_ids || []).length === 1 ? "" : "s"} ${esc(WINDOWS[args.window] || "")}`;
    case "evaluate_laws": return (args.laws || []).length
      ? `Checked ${esc(args.laws.map(lawName).join(", "))}`
      : `Checked every physical law the grid around ${node} allows`;
    case "run_check": return `Ran the ${esc(checkName(args.check_id))} check`;
    case "simulate_hypothesis": return `Simulated ${esc(causeName(args.hypothesis))} on the grid model`;
    case "search_cases": return `Searched reviewed cases for “${esc(args.query)}”`;
    case "get_explanation": return "Read what drove the detector's score";
    case "note": return "Wrote down its reasoning";
    case "submit_proposal": return "Concluded";
    default: return esc(tool || "Thought it over");
  }
}

export const ACTIONS = {
  flag_sample: "Flag the readings", advisory_estimate: "Publish an estimate", quarantine_channel: "Quarantine the channel",
  request_inspection: "Send an inspector", recalibrate_meter: "Recalibrate the meter", isolate_load: "Isolate the load",
};
export const actionName = (a) => ACTIONS[a] || String(a).replaceAll("_", " ");

export const LABELS = { measurement_problem: "a measurement problem", physical_event: "a real grid event",
  unresolved: "unsure", normal: "normal" };

export function pct(x) { return x == null ? "" : `${Math.round(x * 100)}%`; }

export function ago(iso) {
  if (!iso) return "";
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  return `${Math.round(s / 3600)} h ago`;
}
