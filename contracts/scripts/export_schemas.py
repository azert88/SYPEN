"""Export JSON Schemas so non-Python services can validate messages.
Run: python scripts/export_schemas.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import energymind_contracts as c  # noqa: E402

MODELS = {
    "investigation_request": c.InvestigationRequest,
    "investigation_resource": c.InvestigationResource,
    "resume_request": c.ResumeRequest,
    "proposal": c.Proposal,
    "verdict": c.VerdictV1,
    "asset_context_request": c.AssetContextRequest,
    "asset_context": c.AssetContext,
    "evidence_request": c.EvidenceRequest,
    "evidence_record": c.EvidenceRecord,
    "check_request": c.CheckRequest,
    "check_result": c.CheckResult,
    "simulation_request": c.SimulationRequest,
    "simulation_result": c.SimulationResult,
    "case_query": c.CaseQuery,
    "evidence_certificate": c.EvidenceCertificate,
    "policy_request": c.PolicyRequest,
    "policy_decision": c.PolicyDecision,
    "approval_record": c.ApprovalRecord,
    "execution_request": c.ExecutionRequest,
    "execution_state": c.ExecutionState,
    "error_body": c.ErrorBody,
    "tool_call_record": c.ToolCallRecord,
    "reviewed_outcome": c.ReviewedOutcome,
    "case_candidate": c.CaseCandidate,
    "explanation_artifact": c.ExplanationArtifact,
    "grid_context": c.GridContext,
    "check_capabilities": c.CheckCapabilities,
    "window_manifest": c.WindowManifest,
    "estimate_request": c.EstimateRequest,
    "estimate_result": c.EstimateResult,
    "case_reference": c.CaseReference,
    "node_context": c.NodeContext,
    "measurement_query": c.MeasurementQuery,
    "measurement_batch": c.MeasurementBatch,
    "law_request": c.LawRequest,
    "law_report": c.LawReport,
    "work_order": c.WorkOrder,
    "work_order_status": c.WorkOrderStatusIn,
}

out = ROOT / "schemas"
out.mkdir(exist_ok=True)
for name, model in MODELS.items():
    schema = model.model_json_schema()
    schema["$id"] = f"https://energymind.tn/schemas/v1/{name}.json"
    schema["x-contract-version"] = c.CONTRACT_VERSION
    (out / f"{name}.v1.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
for name, model in {"llm_planner_decision": c.PlannerDecision, "llm_explanation_draft": c.ExplanationDraft}.items():
    (out / f"{name}.groq-strict.json").write_text(
        json.dumps(c.groq_strict_schema(model), indent=2) + "\n", encoding="utf-8")
print(f"{len(MODELS) + 2} schemas written to {out}")
