// Shapes of the responses the platform reads (agent/energymind_agent/service/*.py and the design doc).

export type Audience = "steg" | "customer" | "both";

export type Incident = {
  investigation_id: string; incident_id: string; version: number; state: string; step?: string | null;
  node: string | null; nodes: string[]; origin: string; label: string | null; confidence: number | null; start: string | null;
  proposal_status: string | null; escalation: string | null; actions: string[]; generator: string | null; pending: number;
  checks_used: number; llm_calls: number; updated_at: string;
  causes: { supported?: string[]; open?: string[]; eliminated?: string[] };
  /** what the investigation concluded (service/cases.py result_of) */
  result?: "real" | "data" | "normal" | "check" | "pending" | null;
  /** a person recorded its true cause: it is a Noosphere candidate already */
  cause_recorded?: boolean;
  audience?: Audience;
  model_check?: ModelCheck | null;
};

// what the investigation found about the detector's own suspect (service/cases.py model_check)
export type ModelCheck = { suspect: string; check: string | null; result: "confirmed" | "contradicted" | "not_tested" | "no_check" };

export type Feeder = {
  source: string; snapshot?: string; trafo_bus?: string | null;
  houses: { house: string; bus: string | null; meter_id?: string | null; pv_kwp?: number | null; has_pv?: boolean;
    battery_kwh?: number | null; has_battery?: boolean }[];
  buses: string[]; branches: { id: string; from: string; to: string; type?: string }[];
};

/** One scored 15-minute step of the stream (the replay service's own record: meter power, the detector's answer per house). */
export type Step = {
  time: string; power_kw: Record<string, number>; flagged: string[]; injected?: string[]; scored_at?: string;
  scores: Record<string, { label: string; p: number | null; fault: string | null; top?: unknown[] }>;
};
export type Replay = {
  state: string; position?: string; pace?: string; step_s?: number;
  run?: string;   // token of the current stream run; its incident ids read "...run-<token>-..."
  summary?: Step;
  queue?: { nodes?: string[]; labels?: string[]; types?: string[] }[];
  current?: { nodes?: string[]; labels?: string[]; types?: string[] } | null;
  strip?: Step[];
};

export type ActionValue = {
  computable: boolean; unit: string | null; amount: number | null; tnd_equivalent: number | null; label: string | null;
  figures: Record<string, number>; assumptions: string[]; notes: string[]; reason: string | null; text: string;
};
export type RankedAction = {
  rank: number; action: string; action_hash: string; authority: "auto" | "human"; title: string; why: string;
  confidence: number | null; value: ActionValue; state: string; policy_outcome?: string | null;
  work_order_id: string | null; work_order_status: string | null;
  work_order?: { who: string; what: string; where: string; due: string; checklist: string[] } | null;
  evidence: { evidence_id: string; kind?: string }[];
};
export type Actions = {
  ranked: RankedAction[]; case_value: (ActionValue & { evidence?: unknown[] }) | null;
  assumptions: { key: string; value: number | string; unit?: string; assumption: string; source?: string }[];
  not_claimed: string[]; not_computable: string[]; policy_version: string;
};

export type Hypothesis = { kind: string; channel?: string | null; status: "supported" | "open" | "eliminated";
  supporting_evidence_ids?: string[]; contradicting_evidence_ids?: string[] };
export type ProposedAction = { action: string; action_hash: string; scope?: { node_id?: string } };
export type Proposal = {
  status: string; confidence: number | null; escalation_reason: string; hypotheses: Hypothesis[];
  proposed_actions: ProposedAction[]; checks_run?: { check_id: string; outcome?: string; note?: string }[];
  explanation: { text: string; generator: string; language?: string };
  weighed?: { cause: string; p: number; close_min: number } | null;
};
export type Detail = {
  resource: { state: string; incident_id: string; proposal: Proposal | null; pending_approval_action_hashes: string[] };
  origin: string;
  verdict: { node_id?: string; label?: string; confidence?: number; explanation?: string;
    window?: { detector?: { types?: string[]; suggests?: string } } };
  verdicts: { node_id: string }[];
  model_check?: ModelCheck | null;
  law_screen?: Record<string, string> | null; law_report?: { results?: { law_id: string; status: string; check?: { observed?: number | null } | null }[] } | null;
  checks_run?: { check_id: string; outcome?: string; note?: string }[]; decisions: Record<string, { outcome?: string; reason?: string }>; executed: string[]; approved?: string[];
  attribution?: { method: string | null; items: ([string, number] | { feature: string; contribution: number })[]; limits?: string[] } | null;
  trace: (Record<string, unknown> & { type: string; ts?: string })[];
};
export type Trace = {
  turns: { n: number; tool?: string; args?: Record<string, unknown>; ok?: boolean; error?: string; reasoning?: string; content?: string; evidence_id?: string }[];
  draft?: { summary?: string } | null; claim_checks?: { passed: boolean; failures?: string[] }[]; agent_unavailable?: string | null;
};

export type Series = { t: (number | string)[]; main_kw: (number | null)[]; check_kw: (number | null)[] | null; voltage_v: (number | null)[];
  phases: { L1: (number | null)[]; L2: (number | null)[]; L3: (number | null)[] } | null; band: [number, number] };
export type TrafoSeries = { t: (number | string)[]; loading_pct: (number | null)[] | null; voltage_v: (number | null)[] | null; rating_kva: number | null;
  band: [number, number]; missing?: Record<string, string>; window?: { end?: string; end_source?: string } };

export type WorkOrder = {
  work_order_id: string; investigation_id: string | null; incident_id: string; incident_version: number; action: string;
  node_id: string; who: string; what: string; where: string; due: string; checklist: string[]; status: string;
  outcome_note: string; approver_id: string; approval_id?: string | null; created_at: string; updated_at: string;
};
export type WorkOrders = { work_orders: WorkOrder[]; counts: Record<string, number> };

/** GET /v1/platform/pipeline: a count the services cannot give is null, with the reason beside it. */
export type Pipeline = {
  stream: { scored_steps: number | null; houses: number | null; reason: string | null };
  detect: { alarms: number };
  investigate: { open: number; done: number };
  decide: { awaiting: number; approved: number; rejected: number; overridden: number };
  share: { candidates: number | null; sealed: number | null; retrieved: number | null; reason: string | null };
};

export type HouseTier = { house_id: string; tier: string; type: string };
export type Fault = { fault: string; description: string };
export type Injection = {
  injection_id: string; house: string; fault: string | null; description: string | null; data_start: string; status: string;
  flagged: boolean | null; investigation_ids: string[]; error: string | null;
};
