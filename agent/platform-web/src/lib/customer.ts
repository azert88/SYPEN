// Shapes of the customer API (agent/energymind_agent/service/customer.py). Every field is optional on the wire: a missing
// one stays null and the screens show "n/a", never a made-up value.

export type Home = {
  house: string;
  now: { kw: number; at: string } | null;
  kwh_24h: number | null;
  export_kwh_24h: number | null;
  highest_draw: { kw: number; at: string } | null;
  evening_peak: { share: number | null; from_h: number; to_h: number } | null;
  supply_voltage: { now_v: number; min_v: number; max_v: number; band: [number, number]; within_band: boolean; outside_share: number } | null;
  equipment: { has_pv: boolean; has_battery: boolean };
  advice: { kind: string; text: string }[];
  missing: Record<string, string>;
  solar?: Solar | null;
};
export type Solar = {
  pv_kwh: number; export_kwh: number; self_used_kwh: number; grid_kwh: number; home_use_kwh: number; self_sufficiency: number | null;
  saved_tnd: number; tariff_tnd_per_kwh: number; battery: { soc_now: number; soc_min: number; soc_max: number } | null;
};

export type Series = { t: string[]; main_kw: (number | null)[] | null; voltage_v: (number | null)[] | null; pv_kw: (number | null)[] | null; missing: Record<string, string> };

export type Reply = { house: string; agree: boolean; comment: string; at: string };
export type Msg = {
  id: string; incident_id: string; at: string | null; audience: string; status: "open" | "closed"; title: string; what_happened: string;
  kind: "real" | "data" | "normal" | "check" | "pending" | null; reply: Reply | null;
};
export type MsgDetail = Msg & {
  what_to_do: string; confidence: number | null; who_decides: string; decided_by: "person" | "ai" | "none"; ai_did: string[]; person_did: string[];
  state: string; diagnosis: { supported: string[]; open: string[]; ruled_out: string[] }; explanation: string | null;
  detected: { label: string | null; suspect: string | null }; checks_used: number | null; with_neighbours: number;
};

export type Device = { item_id: string; house: string; kind: string; name: string; power_w: number; hours_per_day: number; created_at: string };
export type Equipment = { house: string; items: Device[]; kinds: string[] };

export type Report = {
  house: string; days: { date: string; kwh: number | null }[]; this_week_kwh: number | null; last_week_kwh: number | null;
  by_hour_kw: (number | null)[]; devices: { item_id: string; name: string; kind: string; kwh: number; share: number | null; estimated: boolean }[];
  other_kwh: number | null; declared_exceeds_measured?: boolean; missing: string | null;
  cases: { id: string; title: string; at: string | null }[]; window: { start: string; end: string };
};

export type Messages = { house: string; messages: Msg[] };
