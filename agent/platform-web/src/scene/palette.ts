export const C = {
  land: "#e6d5b3", landSide: "#c4ab80", sea: "#cfe0ee", outline: "#9c8259", road: "#d6c7a8", ground: "#f1e8d6",
  wall: "#ffffff", roof: "#e8a98c", roofDark: "#c98363", panel: "#1f4fa8", panelFrame: "#aebbd0", door: "#1d5fd1", glass: "#9ec1f2",
  line: "#1d5fd1", pole: "#59677c", ok: "#2f9e6b", warn: "#f79009", danger: "#d92d20", flowIn: "#f5a524", flowOut: "#16a34a", trafo: "#123560",
};
export type Status = "ok" | "amber" | "red" | "off";       // off: a region with no live data
export const STATUS_COLOR: Record<Status, string> = { ok: "#e8dcc3", amber: "#fbd08a", red: "#f6a39b", off: "#dde2ea" };
