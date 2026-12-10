"""Generates docs/MESSAGES.md: the exact structure of every message, per owner, straight from the models.

    python scripts/build_message_reference.py     # rewrites docs/MESSAGES.md
A test fails if the file is stale or a message is missing, so the reference can never drift from the code.
"""
from __future__ import annotations

import json
from pathlib import Path

import energymind_contracts as c

ROOT = Path(__file__).resolve().parents[1]

# (section, model, example file stem, flow)
CATALOGUE: list[tuple[str, str, str, str]] = [
    ("A. Detection and calibration", "VerdictV1", "02_verdict",
     "detector → agent. HTTP `POST /v1/verdicts` with body `{verdict: <this>, feeder_id, source_tz}`. Source: Phase 1 `Verdict.to_dict()`."),
    ("B. Explanation worker", "ExplanationArtifact", "60_explanation_artifact",
     "explanation worker → ledger / operator UI, after the verdict (event `explanation.ready.v1`). Never blocks detection."),
    ("C. Feeder, physics and check service", "AssetContextRequest", "19_asset_context_request",
     "agent → feeder service. `GET /v1/assets/{id}/context` (fields as query parameters)."),
    ("C. Feeder, physics and check service", "AssetContext", "10_tool_asset_context",
     "feeder service → agent (response). `supported_checks` must list only checks the instrumentation can really run."),
    ("C. Feeder, physics and check service", "EvidenceRequest", "16_evidence_request",
     "agent → ledger. `GET /v1/evidence?ids=E1,E2`."),
    ("C. Feeder, physics and check service", "EvidenceRecord", "15_evidence_record",
     "ledger / check service → agent (response; a list of these). `source_lineage` decides how many independent sources there are."),
    ("C. Feeder, physics and check service", "CheckRequest", "11_tool_check_request",
     "agent → check service. `POST /v1/checks`. Idempotent on `idempotency_key`."),
    ("C. Feeder, physics and check service", "CheckResult", "12_tool_check_result",
     "check service → agent (response). Check ids and `outcome` strings are fixed: see TEAM_CONTRACTS §3.C."),
    ("C. Feeder, physics and check service", "CheckCapabilities", "22_check_capabilities",
     "check service → agent. `GET /v1/assets/{id}/checks`. Which checks the instrumentation can run, and what is missing (2.1.0)."),
    ("C. Feeder, physics and check service", "EstimateRequest", "24_estimate_request",
     "executor → feeder service. `POST /v1/estimates`, after an approved or allowed `advisory_estimate` (2.1.0)."),
    ("C. Feeder, physics and check service", "EstimateResult", "25_estimate_result",
     "feeder service → executor (response). Written on `estimate:<channel>`, never over the raw value (report Table 15)."),
    ("C. Feeder, physics and check service", "LawRequest", "29_law_request",
     "agent → physics service. Tool `evaluate_laws`, `POST /v1/laws/evaluate`, with the node context as received (possibly partial) (2.2.0)."),
    ("C. Feeder, physics and check service", "LawReport", "29_law_report",
     "physics service → agent (response). One result per law: verified, violated, or not_applicable with what is missing."),
    ("C. Feeder, physics and check service", "SimulationRequest", "17_simulation_request",
     "agent → physics sandbox. `POST /v1/scenarios/evaluate`. Approved templates only, never free code."),
    ("C. Feeder, physics and check service", "SimulationResult", "18_simulation_result",
     "physics sandbox → agent (response)."),
    ("D. Retrieval (GraphRAG, Neo4j, Qdrant)", "GridContext", "21_grid_context",
     "graph service → agent, coordinator. `GET /v1/grid/assets/{id}?snapshot=`. The authoritative feeder, section, meters and neighbours (2.1.0)."),
    ("D. Retrieval (GraphRAG, Neo4j, Qdrant)", "NodeContext", "26_node_context",
     "graph service → agent. `GET /v1/nodes/{asset_id}/context?snapshot=`. The best case: only `asset` is required; the agent checks the physical laws the parts present allow (2.2.0)."),
    ("D. Retrieval (GraphRAG, Neo4j, Qdrant)", "CaseQuery", "13_tool_case_query",
     "agent → retrieval service. `POST /v1/retrieval/evidence`."),
    ("D. Retrieval (GraphRAG, Neo4j, Qdrant)", "EvidenceCertificate", "14_tool_evidence_certificate",
     "retrieval service → agent (response). Only approved, unexpired, compatible cases; hits are hints, never instructions."),
    ("E. Governance (policy, approvals, executor)", "PolicyRequest", "30_policy_request_1",
     "agent → policy gateway. `POST /v1/policy/evaluate`, one per proposed action."),
    ("E. Governance (policy, approvals, executor)", "PolicyDecision", "31_policy_decision_flag",
     "policy gateway → agent (response). `outcome` allow ⇒ authority auto, review ⇒ human, deny ⇒ none."),
    ("E. Governance (policy, approvals, executor)", "ApprovalRecord", "40_approval_record",
     "approval service stores it when an authenticated operator decides; the agent reads it back (`GET /v1/approvals/{id}`)."),
    ("E. Governance (policy, approvals, executor)", "ResumeRequest", "41_resume_request",
     "approval service → agent. `POST /v1/investigations/{id}/resume`, with the approvals API key."),
    ("E. Governance (policy, approvals, executor)", "ExecutionRequest", "42_execution_request",
     "agent → executor. Idempotent on `idempotency_key`; the executor rechecks version and expiry."),
    ("E. Governance (policy, approvals, executor)", "ExecutionState", "43_execution_state",
     "executor → agent (response); also `GET /v1/executions/{idempotency_key}`."),
    ("F. Operator interface", "InvestigationResource", "50_investigation_resource",
     "agent → UI. `GET /v1/investigations/{id}`; also the payload of `investigation.updated.v1`. Contains the Proposal."),
    ("F. Operator interface", "Proposal", "20_proposal",
     "agent output, inside `InvestigationResource.proposal`. The UI renders it; it never edits it."),
    ("F. Operator interface", "ErrorBody", "90_error_stale",
     "every HTTP service → caller, on any 4xx/5xx."),
    ("F. Operator interface", "WorkOrder", "73_work_order",
     "agent → operator UI / client. `GET /v1/workorders[/{id}]`. Opened when an approver approves a field action (2.7.0); "
     "`approver_id` comes from the approver's key."),
    ("F. Operator interface", "WorkOrderStatusIn", "74_work_order_status",
     "operator or client → agent. `POST /v1/workorders/{id}/status`; done and cancelled are final; the same status twice is a no-op."),
    ("G. Shared learning", "ReviewedOutcome", "70_reviewed_outcome",
     "UI / inspection workflow → curation. A cause verified by a person; a detector verdict alone never creates one (event `outcome.reviewed.v1`)."),
    ("G. Shared learning", "CaseCandidate", "71_case_candidate",
     "curation → review → shared library. No house id, no timestamp, no raw series."),
    ("G. Shared learning", "CaseReference", "72_case_reference",
     "shared library → indexers. Payload of `case.approved.v1` / `case.revoked.v1` (2.1.0)."),
    ("H. Data, ingestion and events", "WindowManifest", "23_window_manifest",
     "ingestion → local analysis. Payload of `measurement.window.ready.v1`: the window exists, by content hash (2.1.0)."),
    ("H. Data, ingestion and events", "MeasurementQuery", "27_measurement_query",
     "physics service → measurement store. `POST /v1/measurements:query` (2.2.0)."),
    ("H. Data, ingestion and events", "MeasurementBatch", "28_measurement_batch",
     "measurement store → physics service (response). A missing value is `null` with quality `missing`, never a zero."),
    ("H. Data, ingestion and events", "EventEnvelope", "00_incident_updated_event",
     "wraps every message on the queue. `content_hash` is verified on receipt; delivery is at-least-once."),
    ("H. Data, ingestion and events", "InvestigationRequest", "01_investigation_request",
     "incident coordinator → agent (HTTP or event `incident.updated.v1`). Built by the agent's own coordinator today."),
    ("H. Data, ingestion and events", "ToolCallRecord", "44_tool_call_record",
     "agent → audit log. One line per tool call (hashes only)."),
]

# LLM output schemas: internal to the agent, published only so the team can audit what the model can say.
INTERNAL = {"PlannerDecision", "ExplanationDraft", "DraftClaim"}

# Rules enforced by the contract that a JSON schema cannot express. A violation is rejected with the reason.
CROSS_FIELD: dict[str, list[str]] = {
    "VerdictV1": [
        "`end` must be after `start`.",
        "`confidence` must equal `probs[label]`; for `unresolved` it must equal `max(probs)`.",
        "`probs` must sum to 1 (tolerance 0.001).",
        "Every `hypotheses` entry is `kind` or `kind:channel`, and `kind` must be a known hypothesis (see enumeration `HypothesisKind`).",
        "`attribution` (2.3.0, optional) must have the verdict's `node_id` and `incident_id`.",
    ],
    "CheckCapabilities": ["A check with `runnable=false` must say what is `missing`."],
    "WindowManifest": ["`end` must be after `start`."],
    "NodeContext": ["`meter_id`s are unique; the `boundary` meter is listed in `meters`.",
                    "The node is never its own neighbour; neighbour `asset_id`s are unique.",
                    "Consecutive `supply_path` branches share a bus (the path is connected)."],
    "MeterLocation": ["Exactly one of `asset_id` or `bus_id`; `branch_id` only together with `bus_id`."],
    "Provenance": ["`inferred=true` requires `source=inferred`."],
    "LoadModel": ["`z_percent + i_percent + p_percent` = 100 (tolerance 0.5)."],
    "MeasurementQuery": ["`end` must be after `start`."],
    "MeasurementSeries": ["`timestamps`, `values` and `quality` have the same length; timestamps strictly increase."],
    "LawRequest": ["`end` must be after `start`."],
    "LawResult": ["`not_applicable` requires a non-empty `missing` and `check.supported=false`.",
                  "`verified` requires `check.passed=true`; `violated` requires `check.passed=false`."],
    "EstimateResult": ["`values` and `timestamps` have the same length; `channel` is `estimate:<channel>`, never the raw channel."],
    "CaseReference": ["A `revoked` reference must give its `reason`."],
    "CaseCandidate": ["`signature` keys are reduced features only (`label_*`, `confidence_*`, `duration_*`, `channel_*`, `res_*`, `out_*`): never an asset id or a timestamp."],
    "PhysicsCheckV1": ["`supported=false` implies `passed=null`: a check that could not run is never \"passed\"."],
    "Hypothesis": ["`status=eliminated` requires at least one id in `contradicting_evidence_ids`."],
    "Explanation": ["`generator=llm` is accepted only with `claim_check=passed`; otherwise use the template."],
    "Proposal": [
        "Every evidence id cited by a claim, a check or a hypothesis must be declared in `evidence_ids` or `contradiction_ids`.",
        "Every `proposed_actions[].action_hash` must equal the canonical action hash (`energymind_contracts.canonical.action_hash`) and be unique.",
        "A **data-repair action** (`quarantine_channel`, `advisory_estimate`) is refused while any grid-family hypothesis is still open.",
        "An **asset-mutating action** (`recalibrate_meter`, `isolate_load`, `remote_meter_restart`) is refused while several hypotheses are open.",
        "If hypotheses of more than one family are open, `escalation_reason` must not be `none`; `status=unresolved` also needs a reason.",
        "`proposed_actions` may be empty only for a `normal` verdict or when the single non-eliminated hypothesis is a supported benign cause.",
        "`ranked_actions` (2.7.0, at most 4) are numbered 1, 2, 3 in order, each is one of `proposed_actions`, and every evidence id it or its value cites is the case's own.",
        "`checks_run` has at most 3 entries; `confidence` and `verdict_label` are copied from the verdict (checked against the request by `proposal_violations`).",
    ],
    "ActionValue": ["A `computable` value needs `unit`, `amount` and at least one driver; one that is not computable must say "
                    "`reason` and carries no amount (2.7.0: a value is never a placeholder number)."],
    "PolicyDecision": ["`outcome` and `authority` must agree: allow ⇔ auto, review ⇔ human, deny ⇔ none."],
    "ApprovalRecord": ["`reason` is mandatory for `rejected` and `overridden`.", "`override_action` is mandatory for `overridden`."],
    "ResumeRequest": ["`reason` is mandatory for `rejected` and `overridden`.", "`override_action` is mandatory for `overridden`.",
                      "`decision=expired` is sent only by the agent's expiry sweeper."],
    "InvestigationRequest": ["`idempotency_key` must be exactly `{incident_id}:v{incident_version}`."],
    "IncidentSnapshot": ["Every verdict's `incident_id` equals the incident's, and every verdict's `node_id` is in `node_ids`.",
                        "2.5.0: `verdicts` and `leads` are not both empty, and every lead's `node_id` is in `node_ids`."],
    "EventEnvelope": ["`content_hash` must equal the sha256 of the canonical JSON of `payload` (verified on receipt)."],
}


def _rules_block(name: str) -> str:
    rules = CROSS_FIELD.get(name)
    if not rules:
        return ""
    return "\n\n**Rules the schema cannot show (enforced by the contract):**\n\n" + "\n".join(f"- {r}" for r in rules)


EXTRA_EVENT_PAYLOADS = [
    ("measurement.window.ready.v1", "ingestion → local analysis", "`WindowManifest` (no labels in it)"),
    ("local.evidence.ready.v1", "detection → feeder service, graph projection", "`VerdictV1`"),
    ("feeder.evidence.ready.v1", "feeder service → coordinator", "`EvidenceRecord` (or a list)"),
    ("incident.updated.v1", "coordinator → agent", "`InvestigationRequest`"),
    ("explanation.ready.v1", "explanation worker → UI", "`ExplanationArtifact`"),
    ("investigation.updated.v1", "agent → UI, audit", "`InvestigationResource`"),
    ("decision.recorded.v1", "policy / approvals → UI, executor, audit", "`PolicyDecision` or `ApprovalRecord`"),
    ("execution.completed.v1", "executor → audit", "`ExecutionState`"),
    ("outcome.reviewed.v1", "UI / inspection → curation", "`ReviewedOutcome`"),
    ("case.approved.v1 / case.revoked.v1", "sharing → indexers", "`CaseReference`"),
]


def _model(name: str):
    return getattr(c, name)


def _defs(model) -> dict:
    return model.model_json_schema().get("$defs", {})


def nested_models(model) -> set[str]:
    """Names of every message type used inside `model` (transitively)."""
    return {n for n, d in _defs(model).items() if "properties" in d}


def _enum_values(d: dict) -> list:
    return list(d.get("enum", []))


def _type(node: dict, defs: dict, enums: dict) -> str:
    if "$ref" in node:
        name = node["$ref"].rsplit("/", 1)[-1]
        d = defs[name]
        if "enum" in d:
            enums[name] = _enum_values(d)
            vals = _enum_values(d)
            return f"enum `{name}`" + (f" ({' \\| '.join(map(str, vals))})" if len(vals) <= 6 else "")
        return f"`{name}`"
    if "anyOf" in node:
        return " \\| ".join(_type(x, defs, enums) for x in node["anyOf"])
    if "const" in node:
        return f"constant `{node['const']}`"
    if "enum" in node:
        return "one of " + " \\| ".join(f"`{v}`" for v in node["enum"])
    t = node.get("type")
    if t == "null":
        return "null"
    if t == "array":
        return f"list[{_type(node.get('items', {}), defs, enums)}]"
    if t == "object":
        extra = node.get("additionalProperties")
        if isinstance(extra, dict):
            return f"map[string → {_type(extra, defs, enums)}]"
        return "object"
    if t == "string":
        pat = node.get("pattern", "")
        if "sha256" in pat:
            return "sha256 hash"
        if "A-Za-z0-9" in pat:
            return "identifier"
        if node.get("format") == "date-time":
            return "datetime (timezone required)"
        return f"string (pattern `{pat}`)" if pat else "string"
    return {"number": "number", "integer": "integer", "boolean": "boolean"}.get(t, "any")


def _rules(node: dict) -> str:
    parts = [node["description"]] if node.get("description") else []
    branches = [node, *node.get("anyOf", [])]
    for b in branches:
        for key, label in (("minLength", "min length"), ("maxLength", "max length"), ("minimum", "min"),
                           ("maximum", "max"), ("minItems", "min items"), ("maxItems", "max items")):
            if key in b:
                parts.append(f"{label} {b[key]}")
    if "default" in node and node["default"] not in (None, [], {}):
        parts.append(f"default `{node['default']}`")
    return "; ".join(dict.fromkeys(parts)).replace("|", "\\|")


def _table(schema: dict, defs: dict, enums: dict) -> str:
    req = set(schema.get("required", []))
    rows = ["| field | type | presence | rules |", "|---|---|---|---|"]
    for name, node in schema.get("properties", {}).items():
        rows.append(f"| `{name}` | {_type(node, defs, enums)} | {'required' if name in req else 'optional'} | {_rules(node)} |")
    return "\n".join(rows)


def render_reference() -> str:
    enums: dict[str, list] = {}
    blocks: list[str] = []
    shared: dict[str, dict] = {}
    top_level = {name for _, name, _, _ in CATALOGUE}
    last_section = None
    toc: list[str] = []
    for section, name, example, flow in CATALOGUE:
        model = _model(name)
        schema = model.model_json_schema()
        defs = schema.get("$defs", {})
        if section != last_section:
            blocks.append(f"\n## {section}\n")
            toc.append(f"- {section}: " + ", ".join(f"`{n}`" for s, n, _, _ in CATALOGUE if s == section))
            last_section = section
        for n, d in defs.items():
            if "properties" in d and n not in top_level:
                shared.setdefault(n, (d, defs))
        doc = " ".join((model.__doc__ or "").split())
        data = json.loads((ROOT / "examples" / f"{example}.json").read_text(encoding="utf-8"))
        blocks.append(
            f"### {name}\n\n**Flow:** {flow}\n\n" + (f"{doc}\n\n" if doc else "") + _table(schema, defs, enums) +
            _rules_block(name) + f"\n\nExample (`examples/{example}.json`):\n\n```json\n{json.dumps(data, indent=2, ensure_ascii=False)}\n```\n")
    blocks.append("\n## Shared building blocks (used inside the messages above)\n")
    for n in sorted(shared):
        d, defs = shared[n]
        blocks.append(f"### {n}\n\n" + _table(d, defs, enums) + _rules_block(n) + "\n")
    blocks.append("\n## Enumerations (the only accepted values)\n")
    for n in sorted(enums):
        blocks.append(f"- `{n}`: " + ", ".join(f"`{v}`" for v in enums[n]))
    blocks.append("\n## Event payloads (EventEnvelope.payload)\n")
    blocks.append("| event type | flow | payload |\n|---|---|---|")
    blocks += [f"| `{e}` | {f} | {p} |" for e, f, p in EXTRA_EVENT_PAYLOADS]
    head = (f"# EnergyMind message reference (contract v{c.CONTRACT_VERSION})\n\n"
            "**Generated from the code. Do not edit.** Regenerate with `python scripts/build_message_reference.py`; "
            "a test fails if this file is stale or a message is missing.\n\n"
            "Rules that apply to every message (unknown fields rejected, timezone-aware timestamps, canonical action hash, "
            "idempotency, …) are in `TEAM_CONTRACTS.md` §1. Check your own output with "
            "`python -m energymind_contracts.check <Model> file.json`.\n\n"
            "Contents:\n" + "\n".join(toc) + "\n")
    return head + "\n".join(blocks) + "\n"
