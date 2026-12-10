"""Build the golden examples (incident I17 on house H12) from the contracts themselves,
so every hash is correct. Run: python scripts/build_examples.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from energymind_contracts import (  # noqa: E402
    ActionScope, ApprovalRecord, AssetContext, CaseHit, CaseQuery, CheckRequest, CheckResult,
    CheckSummary, Claim, CitedValue, ErrorBody, EventEnvelope, EvidenceCertificate, Explanation,
    Hypothesis, IncidentSnapshot, InvestigationConstraints, InvestigationRequest,
    InvestigationResource, LeadRef, PolicyDecision, PolicyRequest, Proposal, ResumeRequest, VerdictV1,
    build_action, proposal_violations, sha256_of)

UTC = timezone.utc
T0 = datetime(2026, 7, 14, 17, 0, tzinfo=UTC)          # 18:00 Tunis time
NOW = datetime(2026, 7, 14, 17, 15, 30, tzinfo=UTC)
OUT = ROOT / "examples"


def dump(name: str, model) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(
        json.dumps(model.model_dump(mode="json", exclude_none=False), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")


EVIDENCE_VERSION = sha256_of({"incident": "I17", "evidence": ["E92", "E93"]})

verdict = VerdictV1(
    incident_id="I17", node_id="H12", start=T0, end=T0 + timedelta(minutes=15),
    probs=[0.10, 0.45, 0.45], label="unresolved", confidence=0.45, channels=["v"],
    top_features=[{"feature": "v_mean_dev_7d", "contribution": 0.31}],
    physics_checks=[
        {"check_id": "apparent_power", "supported": True, "passed": True, "normalized_residual": 0.02},
        {"check_id": "energy_counter", "supported": False, "passed": None, "note": "derived channel"},
    ],
    explanation="Tension basse, demande normale ; biais capteur et défaut de branchement possibles.",
    model_version="detector-v1", policy_version="policy-1.0", window_id="W44",
    content_hash=sha256_of({"window": "W44"}), model_run_id="M3", topology_snapshot_id="G44",
    evidence_ids=["E92"], missing=["neighbour_voltage", "upstream_voltage"],
    hypotheses=["sensor_bias:v", "service_connection_fault", "grid_voltage_event"],
)

request = InvestigationRequest(
    idempotency_key="I17:v3", scope_token="scope.H12.feeder-F1.demo",
    incident=IncidentSnapshot(
        incident_id="I17", incident_version=3, evidence_version=EVIDENCE_VERSION, node_ids=["H12"],
        feeder_id="F1", opened_at=T0 + timedelta(minutes=15), verdicts=[verdict],
        feeder_evidence_ids=["E93"], topology_snapshot_id="G44"),
    constraints=InvestigationConstraints(
        deadline=NOW + timedelta(minutes=3), policy_version="policy-1.0",
        allowed_actions=["flag_sample", "advisory_estimate", "quarantine_channel",
                         "request_inspection", "recalibrate_meter", "isolate_load"]),
)
dump("01_investigation_request", request)

envelope = EventEnvelope.wrap(
    request.model_dump(mode="json"), event_id="evt-I17-3", event_type="incident.updated.v1",
    producer="incident-coordinator", asset_id="H12", correlation_id="I17", event_time=T0,
    produced_at=NOW, entity_id="I17", entity_version=3)
dump("00_incident_updated_event", envelope)

# 2.5.0: an incident opened by a physics lead (a violated law found by the physics watch): no verdict, no confidence
PHYSICS_EVIDENCE_VERSION = sha256_of({"incident": "INC-F1-0001", "evidence": ["EV-L-1"]})
dump("02b_incident_physics_lead", InvestigationRequest(
    idempotency_key="INC-F1-0001:v1", scope_token="scope.H07.feeder-F1.demo",
    incident=IncidentSnapshot(
        incident_id="INC-F1-0001", incident_version=1, evidence_version=PHYSICS_EVIDENCE_VERSION,
        node_ids=["H07"], feeder_id="F1", opened_at=T0 + timedelta(minutes=15), verdicts=[],
        leads=[LeadRef(node_id="H07", start=T0, end=T0 + timedelta(minutes=15), origin="physics",
                       law_evidence_id="EV-L-1", violated_laws=["L1_meter_consistency"], channels=["s"])]),
    constraints=InvestigationConstraints(
        deadline=NOW + timedelta(minutes=3), policy_version="policy-1.0",
        allowed_actions=["flag_sample", "advisory_estimate", "quarantine_channel",
                         "request_inspection", "recalibrate_meter", "isolate_load"])))

dump("10_tool_asset_context", AssetContext(
    asset_id="H12", asset_type="house", feeder_id="F1", phase="L1", meter_class="smart-1ph",
    upstream_meter_id="TR1-M", topology_snapshot_id="G44",
    neighbours=[{"asset_id": "H11", "relation": "SAME_FEEDER", "phase": "L1", "has_independent_meter": True},
                {"asset_id": "H13", "relation": "SAME_FEEDER", "phase": "L1", "has_independent_meter": True}],
    supported_checks=["neighbour_voltage_consistency", "upstream_voltage_consistency", "apparent_power"]))

dump("11_tool_check_request", CheckRequest(
    check_id="neighbour_voltage_consistency", window_id="W44", target_asset_id="H12",
    scope_token="scope.H12.feeder-F1.demo", idempotency_key="I17:v3:check:1"))
dump("12_tool_check_result", CheckResult(
    request_check_id="neighbour_voltage_consistency", evidence_id="E94",
    check={"check_id": "neighbour_voltage_consistency", "supported": True, "passed": True,
           "observed": 229.4, "expected_lo": 220.0, "expected_hi": 240.0, "normalized_residual": 0.1},
    discriminates=["grid_voltage_event"], outcome="neighbours_normal",
    source_lineage=["meter:H11", "meter:H13"], duration_ms=412))

dump("13_tool_case_query", CaseQuery(
    incident_id="I17", incident_version=3, signature={"v_dev": -0.08, "p_dev": 0.01, "duration_min": 15},
    equipment_class="smart-1ph", scope_token="scope.H12.feeder-F1.demo"))
dump("14_tool_evidence_certificate", EvidenceCertificate(
    certificate_id="P17", incident_id="I17", incident_version=3,
    hits=[CaseHit(case_id="C09", case_version=1, similarity=0.71, verified_cause="sensor_bias",
                  equipment_class="smart-1ph", supported_checks=["upstream_voltage_consistency"],
                  review_status="approved", valid_until=NOW + timedelta(days=30),
                  source_hash=sha256_of({"case": "C09"}), staged_gate_passed=False,
                  summary="Biais négatif de tension sur compteur monophasé, résolu par inspection.")],
    missing_facts=["terminal_voltage"], expires_at=NOW + timedelta(hours=1)))

common = dict(incident_id="I17", incident_version=3, evidence_version=EVIDENCE_VERSION)
flag = build_action(action="flag_sample", scope=ActionScope(node_id="H12", channels=["v"]), params={"window_start": verdict.start.isoformat(), "window_end": verdict.end.isoformat()},
                    rationale="Lectures de tension suspectes ; marquage réversible.",
                    expires_at=NOW + timedelta(minutes=60), **common)
inspect = build_action(action="request_inspection", scope=ActionScope(node_id="H12"),
                       params={"reason_code": "bias_vs_service_fault"},
                       rationale="Seule une mesure aux bornes sépare biais capteur et défaut de branchement.",
                       expires_at=NOW + timedelta(hours=24), **common)

proposal = Proposal(
    proposal_id="P17-3-a", **common, verdict_label="unresolved", confidence=0.45,
    calibration_id="cal-1",
    hypotheses=[
        Hypothesis(kind="grid_voltage_event", status="eliminated", contradicting_evidence_ids=["E94", "E93"],
                   note="voisins et compteur amont normaux"),
        Hypothesis(kind="sensor_bias", channel="v", status="open", supporting_evidence_ids=["E92"]),
        Hypothesis(kind="service_connection_fault", status="open", supporting_evidence_ids=["E92"]),
    ],
    checks_run=[CheckSummary(check_id="neighbour_voltage_consistency", evidence_id="E94",
                             outcome="neighbours_normal")],
    retrieved_case_ids=["C09"], affected_assets=["H12/meter/v"],
    evidence_ids=["E92", "E93", "E94"], missing=["terminal_voltage"],
    proposed_actions=[flag, inspect], recommended_check="on_site_terminal_voltage",
    escalation_reason="ambiguous_hypotheses",
    explanation=Explanation(
        text=("La tension de H12 est basse alors que les voisins (229,4 V) et le compteur amont sont "
              "normaux : un creux réseau est exclu. Un biais du capteur et un défaut de branchement "
              "restent possibles ; une mesure aux bornes est nécessaire. Recalibrage non proposé."),
        claims=[Claim(claim="tension des voisins normale", evidence_id="E94",
                      values=[CitedValue(name="neighbour_voltage", value=229.4, unit="V")]),
                Claim(claim="compteur amont normal", evidence_id="E93")],
        generator="llm", claim_check="passed", llm_model="openai/gpt-oss-120b",
        prompt_version="explain-v1"),
    status="unresolved", agent_version="investigator-0.1.0", workflow_version="wf-1",
    trace_id="T-I17-3", created_at=NOW,
)
assert proposal_violations(proposal, request) == [], proposal_violations(proposal, request)
dump("20_proposal", proposal)

for i, a in enumerate(proposal.proposed_actions, 1):
    dump(f"30_policy_request_{i}", PolicyRequest(
        request_id=f"PR-I17-3-{i}", **common, proposal_id=proposal.proposal_id, action=a.action,
        action_hash=a.action_hash, node_id="H12", channels=a.scope.channels, verdict_label="unresolved",
        confidence=0.45, independent_evidence_sources=2, evidence_age_s=30,
        expires_at=a.expires_at))
dump("31_policy_decision_flag", PolicyDecision(
    request_id="PR-I17-3-1", action_hash=flag.action_hash, outcome="allow", authority="auto",
    reason="flag_sample: authority auto, min_conf 0.0", policy_version="policy-1.0",
    expires_at=NOW + timedelta(minutes=60)))
dump("32_policy_decision_inspection", PolicyDecision(
    request_id="PR-I17-3-2", action_hash=inspect.action_hash, outcome="review", authority="human",
    reason="request_inspection: authority human", policy_version="policy-1.0",
    expires_at=NOW + timedelta(hours=24)))
dump("40_approval_record", ApprovalRecord(
    approval_id="A17", incident_id="I17", incident_version=3, action_hash=inspect.action_hash,
    decision="approved", operator_id="op-01", decided_at=NOW + timedelta(minutes=4),
    expires_at=NOW + timedelta(hours=24)))
dump("41_resume_request", ResumeRequest(
    approval_id="A17", action_hash=inspect.action_hash, expected_incident_version=3, decision="approved"))
dump("50_investigation_resource", InvestigationResource(
    investigation_id="INV-I17-3", incident_id="I17", incident_version=3, state="awaiting_approval",
    checks_used=1, llm_calls_used=3, proposal=proposal,
    pending_approval_action_hashes=[inspect.action_hash], trace_id="T-I17-3", updated_at=NOW))
dump("90_error_stale", ErrorBody(request_id="req-17", error={
    "code": "STALE_INCIDENT", "message": "Incident version changed", "retryable": False,
    "expected_version": 3, "current_version": 4}))
from energymind_contracts import ExplanationArtifact  # noqa: E402
dump("60_explanation_artifact", ExplanationArtifact(
    artifact_id="X17", incident_id="I17", node_id="H12", model_run_id="M3", method="shap", method_version="shap-0.46",
    target="measurement_problem", attributions=[{"feature": "v_mean_dev_7d", "contribution": 0.31}],
    background="train_median", fidelity=0.97, stability=0.88,
    limits=["relative to the stated background", "not proof of a physical cause"],
    input_hash=sha256_of({"features": "W44"}), created_at=NOW))
import energymind_contracts as cc  # noqa: E402

SCOPE = "scope.H12.feeder-F1.demo"
dump("02_verdict", verdict)
dump("03_verdict_with_attribution", cc.VerdictV1.model_validate({**verdict.model_dump(mode="json"), "attribution": ExplanationArtifact(
    artifact_id="X17", incident_id=verdict.incident_id, node_id=verdict.node_id, model_run_id="M3", method="shap",
    method_version="shap-0.46", target=verdict.label,
    attributions=[{"feature": "v_mean_dev_7d", "contribution": 0.31}, {"feature": "v_neighbour_gap", "contribution": 0.22},
                  {"feature": "p_mean_dev_7d", "contribution": -0.04}],
    background="train_median", fidelity=0.97, stability=0.88,
    limits=["relative to the stated background", "not proof of a physical cause"],
    input_hash=sha256_of({"features": "W44"}), created_at=NOW).model_dump(mode="json")}))
dump("15_evidence_record", cc.EvidenceRecord(
    evidence_id="E94", kind="feeder_check", produced_by="neighbour_voltage_consistency",
    source_lineage=["meter:H11", "meter:H13"], window_id="W44", content_hash=sha256_of({"evidence": "E94"}),
    created_at=NOW, summary={"observed": 229.4, "unit": "V"}))
dump("16_evidence_request", cc.EvidenceRequest(evidence_ids=["E92", "E93"], scope_token=SCOPE))
dump("17_simulation_request", cc.SimulationRequest(
    template_id="voltage_drop_fit", hypothesis="grid_voltage_event", target_asset_id="H12",
    bounded_parameters={"sag_pct": 5.0}, topology_snapshot_id="G44", scope_token=SCOPE))
dump("18_simulation_result", cc.SimulationResult(
    evidence_id="E95", hypothesis="grid_voltage_event", fit_residual=0.12, explained_observations=["neighbour_voltage"],
    unexplained_observations=[], solver_status="ok"))
dump("19_asset_context_request", cc.AssetContextRequest(asset_id="H12", topology_snapshot_id="G44", scope_token=SCOPE))
dump("42_execution_request", cc.ExecutionRequest(
    execution_id="X-17-1", proposal_id="P17-3-a", action_hash=flag.action_hash, policy_request_id="PR-I17-3-1",
    expected_incident_version=3, idempotency_key=f"{flag.action_hash}:v3"))
dump("43_execution_state", cc.ExecutionState(
    execution_id="X-17-1", action_hash=flag.action_hash, state="succeeded",
    detail="flag_sample: reversible, raw value kept", finished_at=NOW + timedelta(seconds=1)))
dump("44_tool_call_record", cc.ToolCallRecord(
    tool="run_supported_check", request_hash=sha256_of("request"), response_hash=sha256_of("response"),
    evidence_id="E94", status="ok", started_at=NOW, duration_ms=412))
dump("70_reviewed_outcome", cc.ReviewedOutcome(
    outcome_id="O17", incident_id="I17", incident_version=3, verified_cause="sensor_bias",
    evidence_ids=["E92", "E94"], reviewer_id="op-01", source="inspection", decided_at=NOW + timedelta(days=1)))
dump("71_case_candidate", cc.CaseCandidate(
    candidate_id="K17", outcome_id="O17", equipment_class="smart-1ph", verified_cause="sensor_bias",
    supported_checks=["upstream_voltage_consistency"], proposed_scope="epoch:2026-Q4/equipment:smart-1ph",
    expires_at=NOW + timedelta(days=30)))

# ---- contract 2.1.0 (additive) ----
dump("21_grid_context", cc.GridContext(
    asset_id="H12", asset_type="house", feeder_id="F1", section_id="F1-S3", transformer_id="TR1", bus_id="bus-9",
    phases=["L1", "L2", "L3"], meter_ids=["meter:H12"], pv_kwp=0.0, equipment_class="smart-3ph",
    upstream=cc.UpstreamRef(meter_id="meter:TR1-M", transformer_id="TR1"),
    neighbours=[cc.GridNeighbour(asset_id="H11", meter_id="meter:H11", relation="SAME_SECTION",
                                 electrical_distance_ohm=0.021, has_independent_meter=True),
                cc.GridNeighbour(asset_id="H13", meter_id="meter:H13", relation="SAME_FEEDER",
                                 electrical_distance_ohm=0.064, has_independent_meter=True, has_pv=True)],
    topology_snapshot_id="G44", snapshot_hash=sha256_of({"snapshot": "G44"}), valid_from=T0 - timedelta(days=30)))
dump("22_check_capabilities", cc.CheckCapabilities(
    asset_id="H12", topology_snapshot_id="G44", calibration_version=sha256_of({"calibration": 1}),
    checks=[cc.CheckCapability(check_id="neighbour_voltage_consistency", runnable=True,
                               needs=["2 reporting neighbour meters"]),
            cc.CheckCapability(check_id="neighbour_pv_consistency", runnable=False,
                               needs=["2 PV neighbours", "daylight"], missing=["2 PV neighbours"])]))
dump("23_window_manifest", cc.WindowManifest(
    window_id="W44", node_id="H12", start=T0, end=T0 + timedelta(minutes=15), rows=1,
    channels=["v", "i", "p", "q", "s", "pf"], content_hash=sha256_of({"window": "W44"}), dataset="dataset-1:d45e1efa0d98"))
dump("24_estimate_request", cc.EstimateRequest(
    asset_id="H12", channel="v", start=T0, end=T0 + timedelta(minutes=15), scope_token=SCOPE,
    idempotency_key="X-17-2:v3"))
dump("25_estimate_result", cc.EstimateResult(
    evidence_id="E96", asset_id="H12", channel="estimate:v", method="neighbour_median", values=[229.1],
    timestamps=[T0], uncertainty=0.8, source_lineage=["meter:H11", "meter:H13"], expires_at=NOW + timedelta(hours=1)))
dump("72_case_reference", cc.CaseReference(
    case_id="C17", case_version=1, status="approved", verified_cause="sensor_bias", equipment_class="smart-1ph",
    scope="epoch:2026-Q4/equipment:smart-1ph", reviewer_id="rev-02", source_hash=sha256_of({"card": "K17"}),
    valid_until=NOW + timedelta(days=30)))
# ---- contract 2.2.0 (additive): node context, measurements, physical laws ----
# A house behind a junction meter, on transformer TR1 of a grid with two transformers; a PV neighbour; an inferred edge.
_P = cc.Provenance
_line = lambda bid, a, b, r, x, amps: cc.Branch(branch_id=bid, type="line", from_bus=a, to_bus=b, r_ohm=r, x_ohm=x,  # noqa: E731
                                                 max_i_a=amps, length_km=round(r / 0.207, 3))
_ch = lambda ch, ph, unit, kind="mean": cc.MeasuredChannel(channel=ch, phase=ph, unit=unit, kind=kind)  # noqa: E731
_3ph = [_ch(q, ph, u) for q, u in (("v", "V"), ("i", "A"), ("p", "W"), ("q", "var"), ("s", "VA"))
        for ph in ("L1", "L2", "L3")]
_tr1 = cc.Branch(branch_id="TR1", type="trafo", from_bus="b1", to_bus="b0", r_ohm=0.0048, x_ohm=0.0235, sn_kva=160)
_path = [_line("L9-6", "b9", "b6", 0.0207, 0.0080, 270), _line("L6-4", "b6", "b4", 0.0311, 0.0120, 270),
         _line("L4-1", "b4", "b1", 0.0414, 0.0160, 270), _tr1]
_zone = cc.ZoneSubgraph(
    buses=[cc.BusRef(bus_id=b, vn_kv=0.4) for b in ("b1", "b4", "b6", "b9")] + [cc.BusRef(bus_id="b0", vn_kv=20.0)],
    branches=_path, ext_grids=[cc.ExternalGrid(bus_id="b0", vm_pu=1.0)],
    asset_buses={"H11": "b6", "H12": "b9", "H13": "b4"})
_probe = cc.NodeContext(asset=cc.NodeAsset(asset_id="H12", asset_type="house", bus_id="b9"), zone=_zone)
_rx = {h: cc.shared_path_impedance(_probe, h) for h in ("H11", "H13")}   # computed, never typed by hand
node_context = cc.NodeContext(
    asset=cc.NodeAsset(asset_id="H12", asset_type="house", bus_id="b9", phase_connection="3PH", feeder_id="F1",
                       zone_id="Z-J1", equipment_class="smart-3ph", contracted_kw=12.0, breaker_a=40.0,
                       load_model=cc.LoadModel(z_percent=40, i_percent=20, p_percent=40), latitude=36.81, longitude=10.18),
    meters=[
        cc.NodeMeter(meter_id="meter:H12", location=cc.MeterLocation(asset_id="H12"), channels=[
            *_3ph, _ch("e_import", "total", "Wh", "register")], cadence_s=60,
            meter_class=cc.MeterClass(accuracy_percent=1.0, q_pf_usable=True), gateway_id="gw-7"),
        cc.NodeMeter(meter_id="meter:J1", location=cc.MeterLocation(bus_id="b4", branch_id="L4-1"), role="junction",
                     channels=[_ch("v", "L1", "V"), _ch("p", "total", "W"), _ch("q", "total", "var")], cadence_s=60,
                     gateway_id="gw-2"),
        cc.NodeMeter(meter_id="meter:H11", location=cc.MeterLocation(asset_id="H11"), channels=_3ph, cadence_s=60,
                     gateway_id="gw-7"),
        cc.NodeMeter(meter_id="meter:H13", location=cc.MeterLocation(asset_id="H13"),
                     channels=[*_3ph, _ch("pv", "total", "W")], cadence_s=60, gateway_id="gw-8")],
    boundary=cc.Boundary(meter_id="meter:J1", zone_members=["H11", "H12", "H13"], fully_metered=True),
    supply_path=_path,
    neighbours=[
        cc.NodeNeighbour(asset_id="H11", meter_id="meter:H11", relation="SAME_SECTION", phase="3PH", same_zone=True,
                         r_common_ohm=_rx["H11"][0], x_common_ohm=_rx["H11"][1], electrical_distance_ohm=0.022,
                         has_independent_meter=True, gateway_id="gw-7"),
        cc.NodeNeighbour(asset_id="H13", meter_id="meter:H13", relation="SAME_SECTION", phase="3PH", same_zone=True,
                         r_common_ohm=_rx["H13"][0], x_common_ohm=_rx["H13"][1], electrical_distance_ohm=0.056,
                         has_independent_meter=True, has_pv=True, gateway_id="gw-8"),
        cc.NodeNeighbour(asset_id="P7", relation="SAME_FEEDER", same_zone=False, has_independent_meter=False,
                         has_pv=True, inferred=True)],
    zone=_zone,
    topology_snapshot_id="G44", snapshot_hash=sha256_of({"snapshot": "G44"}), valid_from=T0 - timedelta(days=30))
dump("26_node_context", node_context)
dump("27_measurement_query", cc.MeasurementQuery(
    meter_ids=["meter:H12", "meter:J1", "meter:H11"], channels=["v", "p", "q"], start=T0 - timedelta(hours=2),
    end=T0 + timedelta(minutes=15), scope_token=SCOPE))
dump("28_measurement_batch", cc.MeasurementBatch(series=[
    cc.MeasurementSeries(meter_id="meter:H12", channel="v", phase="L1", unit="V", kind="mean", cadence_s=60,
                         timestamps=[T0 + timedelta(minutes=k) for k in range(3)], values=[221.9, None, 222.3],
                         quality=["measured", "missing", "interpolated"]),
    cc.MeasurementSeries(meter_id="meter:J1", channel="v", phase="L1", unit="V", kind="mean", cadence_s=60,
                         timestamps=[T0 + timedelta(minutes=k) for k in range(3)], values=[229.0, 229.1, 228.9],
                         quality=["measured", "measured", "measured"])],
    unavailable=["meter:H11/q"]))
# the deliberately PARTIAL context a graph service may send: identity and the node's own meter only
dump("29_law_request", cc.LawRequest(
    asset_id="H12", window_id="W44", start=T0, end=T0 + timedelta(minutes=15),
    context=cc.NodeContext(asset=cc.NodeAsset(asset_id="H12", asset_type="house"),
                           meters=[cc.NodeMeter(meter_id="meter:H12", location=cc.MeterLocation(asset_id="H12"),
                                                channels=_3ph)]),
    scope_token=SCOPE, idempotency_key="I17:v3:laws"))
dump("29_law_report", cc.LawReport(
    evidence_id="E97", asset_id="H12", topology_snapshot_id="G44", duration_ms=184,
    source_lineage=["meter:H12", "meter:J1", "window:W44", "snapshot:G44"],
    measurement_gaps=["meter:H12/v: 1 missing, 1 interpolated sample (not counted)"],
    results=[
        cc.LawResult(law_id="L1_meter_consistency", status="verified", meters=["meter:H12"], check=cc.PhysicsCheckV1(
            check_id="L1_meter_consistency", supported=True, passed=True, observed=0.004, expected_lo=0.0,
            expected_hi=0.0198, normalized_residual=0.2, unit="1")),
        cc.LawResult(law_id="L6_branch_kvl", status="violated", meters=["meter:H12", "meter:J1"], check=cc.PhysicsCheckV1(
            check_id="L6_branch_kvl", supported=True, passed=False, observed=6.8, expected_lo=0.30, expected_hi=0.54,
            normalized_residual=26.1, unit="V", note="drop from J1 to H12: expected 0.42 V, measured 6.8 V")),
        cc.LawResult(law_id="L10_pv_bounds", status="not_applicable", missing=["asset.pv_kwp", "meter channel pv"],
                     check=cc.PhysicsCheckV1(check_id="L10_pv_bounds", supported=False, note="house without PV"))]))
# ---- contract 2.7.0 (additive): the work order an approved field action opens ----
dump("73_work_order", cc.WorkOrder(
    work_order_id="WO-3f9a1c2b7d10", investigation_id="INV-I17-3", incident_id="I17", incident_version=3,
    action="dispatch_crew", action_hash=sha256_of({"action": "dispatch_crew", "incident": "I17"}),
    approval_id="A-9c1e5d2f40aa", approver_id="op-1", node_id="H12", who="Field crew",
    what="Go to H12, find and repair the fault that the evidence points to, and restore supply.", where="H12",
    due=NOW + timedelta(hours=4), checklist=["Confirm the situation on site", "Locate the fault", "Restore supply"],
    status="open", created_at=NOW, updated_at=NOW))
dump("74_work_order_status", cc.WorkOrderStatusIn(status="done", note="cable joint replaced, supply restored"))
print("examples written to", OUT)
