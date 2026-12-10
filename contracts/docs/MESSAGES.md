# EnergyMind message reference (contract v2.7.0)

**Generated from the code. Do not edit.** Regenerate with `python scripts/build_message_reference.py`; a test fails if this file is stale or a message is missing.

Rules that apply to every message (unknown fields rejected, timezone-aware timestamps, canonical action hash, idempotency, …) are in `TEAM_CONTRACTS.md` §1. Check your own output with `python -m energymind_contracts.check <Model> file.json`.

Contents:
- A. Detection and calibration: `VerdictV1`
- B. Explanation worker: `ExplanationArtifact`
- C. Feeder, physics and check service: `AssetContextRequest`, `AssetContext`, `EvidenceRequest`, `EvidenceRecord`, `CheckRequest`, `CheckResult`, `CheckCapabilities`, `EstimateRequest`, `EstimateResult`, `LawRequest`, `LawReport`, `SimulationRequest`, `SimulationResult`
- D. Retrieval (GraphRAG, Neo4j, Qdrant): `GridContext`, `NodeContext`, `CaseQuery`, `EvidenceCertificate`
- E. Governance (policy, approvals, executor): `PolicyRequest`, `PolicyDecision`, `ApprovalRecord`, `ResumeRequest`, `ExecutionRequest`, `ExecutionState`
- F. Operator interface: `InvestigationResource`, `Proposal`, `ErrorBody`, `WorkOrder`, `WorkOrderStatusIn`
- G. Shared learning: `ReviewedOutcome`, `CaseCandidate`, `CaseReference`
- H. Data, ingestion and events: `WindowManifest`, `MeasurementQuery`, `MeasurementBatch`, `EventEnvelope`, `InvestigationRequest`, `ToolCallRecord`

## A. Detection and calibration

### VerdictV1

**Flow:** detector → agent. HTTP `POST /v1/verdicts` with body `{verdict: <this>, feeder_id, source_tz}`. Source: Phase 1 `Verdict.to_dict()`.

| field | type | presence | rules |
|---|---|---|---|
| `incident_id` | identifier | required | min length 1; max length 128 |
| `node_id` | identifier | required | min length 1; max length 128 |
| `start` | datetime (timezone required) | required |  |
| `end` | datetime (timezone required) | required |  |
| `probs` | list[number] | required | [p_normal, p_measurement, p_physical], calibrated; min items 3; max items 3 |
| `label` | enum `VerdictLabel` (normal \| measurement_problem \| physical_event \| unresolved) | required |  |
| `confidence` | number | required | min 0.0; max 1.0 |
| `channels` | list[string] | optional |  |
| `top_features` | list[`TopFeature`] | optional |  |
| `physics_checks` | list[`PhysicsCheckV1`] | optional |  |
| `explanation` | string | optional | default `` |
| `model_version` | string | optional | default `` |
| `policy_version` | string | optional | default `` |
| `proposed_action` | string | optional | default `` |
| `window` | object | optional |  |
| `window_id` | string | optional | default `` |
| `content_hash` | string | optional | default `` |
| `model_run_id` | string | optional | default `` |
| `topology_snapshot_id` | string | optional | default `` |
| `evidence_ids` | list[string] | optional |  |
| `contradiction_ids` | list[string] | optional |  |
| `missing` | list[string] | optional |  |
| `hypotheses` | list[string] | optional | 'kind' or 'kind:channel' |
| `confidence_components` | `ConfidenceComponents` \| null | optional |  |
| `novel_regime` | boolean \| null | optional | None = unknown, treated as True by the policy |
| `attribution` | `ExplanationArtifact` \| null | optional | 2.3.0, optional: the ML owner's SHAP/LIME attribution of THIS verdict (model behaviour, never a physical cause); same node and incident |

**Rules the schema cannot show (enforced by the contract):**

- `end` must be after `start`.
- `confidence` must equal `probs[label]`; for `unresolved` it must equal `max(probs)`.
- `probs` must sum to 1 (tolerance 0.001).
- Every `hypotheses` entry is `kind` or `kind:channel`, and `kind` must be a known hypothesis (see enumeration `HypothesisKind`).
- `attribution` (2.3.0, optional) must have the verdict's `node_id` and `incident_id`.

Example (`examples/02_verdict.json`):

```json
{
  "incident_id": "I17",
  "node_id": "H12",
  "start": "2026-07-14T17:00:00Z",
  "end": "2026-07-14T17:15:00Z",
  "probs": [
    0.1,
    0.45,
    0.45
  ],
  "label": "unresolved",
  "confidence": 0.45,
  "channels": [
    "v"
  ],
  "top_features": [
    {
      "feature": "v_mean_dev_7d",
      "contribution": 0.31
    }
  ],
  "physics_checks": [
    {
      "check_id": "apparent_power",
      "supported": true,
      "passed": true,
      "observed": null,
      "expected_lo": null,
      "expected_hi": null,
      "normalized_residual": 0.02,
      "unit": null,
      "note": ""
    },
    {
      "check_id": "energy_counter",
      "supported": false,
      "passed": null,
      "observed": null,
      "expected_lo": null,
      "expected_hi": null,
      "normalized_residual": null,
      "unit": null,
      "note": "derived channel"
    }
  ],
  "explanation": "Tension basse, demande normale ; biais capteur et défaut de branchement possibles.",
  "model_version": "detector-v1",
  "policy_version": "policy-1.0",
  "proposed_action": "",
  "window": {},
  "window_id": "W44",
  "content_hash": "sha256:2361ecde57ebc43f5434de3083662868b2402e0fb97e4ca94226f18e34bb6c3a",
  "model_run_id": "M3",
  "topology_snapshot_id": "G44",
  "evidence_ids": [
    "E92"
  ],
  "contradiction_ids": [],
  "missing": [
    "neighbour_voltage",
    "upstream_voltage"
  ],
  "hypotheses": [
    "sensor_bias:v",
    "service_connection_fault",
    "grid_voltage_event"
  ],
  "confidence_components": null,
  "novel_regime": null,
  "attribution": null
}
```


## B. Explanation worker

### ExplanationArtifact

**Flow:** explanation worker → ledger / operator UI, after the verdict (event `explanation.ready.v1`). Never blocks detection.

| field | type | presence | rules |
|---|---|---|---|
| `artifact_id` | identifier | required | min length 1; max length 128 |
| `incident_id` | identifier | required | min length 1; max length 128 |
| `node_id` | identifier | required | min length 1; max length 128 |
| `model_run_id` | identifier | required | the frozen model run that produced the verdict being explained; min length 1; max length 128 |
| `method` | one of `shap` \| `lime` \| `physics_rules` \| `integrated_gradients` \| `graph_explainer` | required |  |
| `method_version` | string | required |  |
| `target` | string | required | the output explained, e.g. 'measurement_problem' |
| `attributions` | list[`FeatureAttribution`] | optional |  |
| `background` | string | required | reference the attribution is relative to (SHAP background, LIME neighbourhood) |
| `fidelity` | number \| null | optional | min 0.0; max 1.0 |
| `stability` | number \| null | optional | min 0.0; max 1.0 |
| `limits` | list[string] | required | what this explanation does NOT show (mandatory); min items 1 |
| `input_hash` | sha256 hash | required | hash of the features the explanation was computed from |
| `created_at` | datetime (timezone required) | required |  |

Example (`examples/60_explanation_artifact.json`):

```json
{
  "artifact_id": "X17",
  "incident_id": "I17",
  "node_id": "H12",
  "model_run_id": "M3",
  "method": "shap",
  "method_version": "shap-0.46",
  "target": "measurement_problem",
  "attributions": [
    {
      "feature": "v_mean_dev_7d",
      "contribution": 0.31
    }
  ],
  "background": "train_median",
  "fidelity": 0.97,
  "stability": 0.88,
  "limits": [
    "relative to the stated background",
    "not proof of a physical cause"
  ],
  "input_hash": "sha256:f6a5e7fb4b1593661e628988ef227f2c517ba6f9f2b6285a5f1dbe516b56438a",
  "created_at": "2026-07-14T17:15:30Z"
}
```


## C. Feeder, physics and check service

### AssetContextRequest

**Flow:** agent → feeder service. `GET /v1/assets/{id}/context` (fields as query parameters).

| field | type | presence | rules |
|---|---|---|---|
| `asset_id` | identifier | required | min length 1; max length 128 |
| `topology_snapshot_id` | identifier \| null | optional | min length 1; max length 128 |
| `scope_token` | string | required |  |

Example (`examples/19_asset_context_request.json`):

```json
{
  "asset_id": "H12",
  "topology_snapshot_id": "G44",
  "scope_token": "scope.H12.feeder-F1.demo"
}
```

### AssetContext

**Flow:** feeder service → agent (response). `supported_checks` must list only checks the instrumentation can really run.

| field | type | presence | rules |
|---|---|---|---|
| `asset_id` | identifier | required | min length 1; max length 128 |
| `asset_type` | string | required | house \| meter \| transformer \| feeder \| pv \| load |
| `feeder_id` | identifier \| null | optional | min length 1; max length 128 |
| `phase` | string \| null | optional |  |
| `meter_class` | string \| null | optional |  |
| `upstream_meter_id` | identifier \| null | optional | min length 1; max length 128 |
| `neighbours` | list[`Neighbour`] | optional |  |
| `topology_snapshot_id` | identifier | required | min length 1; max length 128 |
| `supported_checks` | list[identifier] | required | checks this instrumentation can actually run |

Example (`examples/10_tool_asset_context.json`):

```json
{
  "asset_id": "H12",
  "asset_type": "house",
  "feeder_id": "F1",
  "phase": "L1",
  "meter_class": "smart-1ph",
  "upstream_meter_id": "TR1-M",
  "neighbours": [
    {
      "asset_id": "H11",
      "relation": "SAME_FEEDER",
      "phase": "L1",
      "has_independent_meter": true,
      "inferred": false
    },
    {
      "asset_id": "H13",
      "relation": "SAME_FEEDER",
      "phase": "L1",
      "has_independent_meter": true,
      "inferred": false
    }
  ],
  "topology_snapshot_id": "G44",
  "supported_checks": [
    "neighbour_voltage_consistency",
    "upstream_voltage_consistency",
    "apparent_power"
  ]
}
```

### EvidenceRequest

**Flow:** agent → ledger. `GET /v1/evidence?ids=E1,E2`.

| field | type | presence | rules |
|---|---|---|---|
| `evidence_ids` | list[identifier] | required | min items 1; max items 20 |
| `scope_token` | string | required |  |

Example (`examples/16_evidence_request.json`):

```json
{
  "evidence_ids": [
    "E92",
    "E93"
  ],
  "scope_token": "scope.H12.feeder-F1.demo"
}
```

### EvidenceRecord

**Flow:** ledger / check service → agent (response; a list of these). `source_lineage` decides how many independent sources there are.

| field | type | presence | rules |
|---|---|---|---|
| `evidence_id` | identifier | required | min length 1; max length 128 |
| `kind` | string | required | model_run \| physics_check \| feeder_check \| simulation \| case |
| `produced_by` | identifier | required | model_run_id / check version / service; min length 1; max length 128 |
| `source_lineage` | list[identifier] | required | meters/windows it derives from; two records sharing lineage are NOT independent |
| `window_id` | identifier \| null | optional | min length 1; max length 128 |
| `content_hash` | sha256 hash | required |  |
| `created_at` | datetime (timezone required) | required |  |
| `summary` | object | optional | small numeric facts, no raw series |

Example (`examples/15_evidence_record.json`):

```json
{
  "evidence_id": "E94",
  "kind": "feeder_check",
  "produced_by": "neighbour_voltage_consistency",
  "source_lineage": [
    "meter:H11",
    "meter:H13"
  ],
  "window_id": "W44",
  "content_hash": "sha256:3d97550a3fc4e1029db1aca797f3e0f904f45ff0bb0ab8791c1cfc58deaf34e3",
  "created_at": "2026-07-14T17:15:30Z",
  "summary": {
    "observed": 229.4,
    "unit": "V"
  }
}
```

### CheckRequest

**Flow:** agent → check service. `POST /v1/checks`. Idempotent on `idempotency_key`.

| field | type | presence | rules |
|---|---|---|---|
| `check_id` | identifier | required | min length 1; max length 128 |
| `window_id` | identifier | required | min length 1; max length 128 |
| `target_asset_id` | identifier | required | min length 1; max length 128 |
| `parameters` | map[string → number \| integer \| string] | optional |  |
| `scope_token` | string | required |  |
| `idempotency_key` | string | required |  |

Example (`examples/11_tool_check_request.json`):

```json
{
  "check_id": "neighbour_voltage_consistency",
  "window_id": "W44",
  "target_asset_id": "H12",
  "parameters": {},
  "scope_token": "scope.H12.feeder-F1.demo",
  "idempotency_key": "I17:v3:check:1"
}
```

### CheckResult

**Flow:** check service → agent (response). Check ids and `outcome` strings are fixed: see TEAM_CONTRACTS §3.C.

| field | type | presence | rules |
|---|---|---|---|
| `request_check_id` | identifier | required | min length 1; max length 128 |
| `evidence_id` | identifier | required | new evidence written to the ledger; min length 1; max length 128 |
| `check` | `PhysicsCheckV1` | required |  |
| `discriminates` | list[enum `HypothesisKind`] | optional | hypotheses this outcome speaks against or for |
| `outcome` | string | required | short machine code, e.g. 'neighbours_normal' |
| `source_lineage` | list[identifier] | required |  |
| `solver_status` | string | optional | default `ok` |
| `duration_ms` | integer | required | min 0 |

Example (`examples/12_tool_check_result.json`):

```json
{
  "request_check_id": "neighbour_voltage_consistency",
  "evidence_id": "E94",
  "check": {
    "check_id": "neighbour_voltage_consistency",
    "supported": true,
    "passed": true,
    "observed": 229.4,
    "expected_lo": 220.0,
    "expected_hi": 240.0,
    "normalized_residual": 0.1,
    "unit": null,
    "note": ""
  },
  "discriminates": [
    "grid_voltage_event"
  ],
  "outcome": "neighbours_normal",
  "source_lineage": [
    "meter:H11",
    "meter:H13"
  ],
  "solver_status": "ok",
  "duration_ms": 412
}
```

### CheckCapabilities

**Flow:** check service → agent. `GET /v1/assets/{id}/checks`. Which checks the instrumentation can run, and what is missing (2.1.0).

| field | type | presence | rules |
|---|---|---|---|
| `asset_id` | identifier | required | min length 1; max length 128 |
| `topology_snapshot_id` | identifier | required | min length 1; max length 128 |
| `calibration_version` | sha256 hash | required | the thresholds the checks will use (learned on clean data) |
| `checks` | list[`CheckCapability`] | required |  |

**Rules the schema cannot show (enforced by the contract):**

- A check with `runnable=false` must say what is `missing`.

Example (`examples/22_check_capabilities.json`):

```json
{
  "asset_id": "H12",
  "topology_snapshot_id": "G44",
  "calibration_version": "sha256:de45f649c57355330a9fcddb53f541480fe77ff9ac31517b4b06179d3e51deac",
  "checks": [
    {
      "check_id": "neighbour_voltage_consistency",
      "runnable": true,
      "needs": [
        "2 reporting neighbour meters"
      ],
      "missing": []
    },
    {
      "check_id": "neighbour_pv_consistency",
      "runnable": false,
      "needs": [
        "2 PV neighbours",
        "daylight"
      ],
      "missing": [
        "2 PV neighbours"
      ]
    }
  ]
}
```

### EstimateRequest

**Flow:** executor → feeder service. `POST /v1/estimates`, after an approved or allowed `advisory_estimate` (2.1.0).

| field | type | presence | rules |
|---|---|---|---|
| `asset_id` | identifier | required | min length 1; max length 128 |
| `channel` | string | required |  |
| `start` | datetime (timezone required) | required |  |
| `end` | datetime (timezone required) | required |  |
| `scope_token` | string | required |  |
| `idempotency_key` | string | required |  |

Example (`examples/24_estimate_request.json`):

```json
{
  "asset_id": "H12",
  "channel": "v",
  "start": "2026-07-14T17:00:00Z",
  "end": "2026-07-14T17:15:00Z",
  "scope_token": "scope.H12.feeder-F1.demo",
  "idempotency_key": "X-17-2:v3"
}
```

### EstimateResult

**Flow:** feeder service → executor (response). Written on `estimate:<channel>`, never over the raw value (report Table 15).

A replacement value, written on `estimate:<channel>`, never over the raw value (report Table 15).

| field | type | presence | rules |
|---|---|---|---|
| `evidence_id` | identifier | required | min length 1; max length 128 |
| `asset_id` | identifier | required | min length 1; max length 128 |
| `channel` | string (pattern `^estimate:[a-z0-9_]+$`) | required |  |
| `method` | string | required | e.g. neighbour_median, own_profile |
| `values` | list[number \| null] | required |  |
| `timestamps` | list[datetime (timezone required)] | required |  |
| `uncertainty` | number \| null | optional | same unit as the values; None = unknown; min 0 |
| `source_lineage` | list[identifier] | required |  |
| `expires_at` | datetime (timezone required) | required |  |

**Rules the schema cannot show (enforced by the contract):**

- `values` and `timestamps` have the same length; `channel` is `estimate:<channel>`, never the raw channel.

Example (`examples/25_estimate_result.json`):

```json
{
  "evidence_id": "E96",
  "asset_id": "H12",
  "channel": "estimate:v",
  "method": "neighbour_median",
  "values": [
    229.1
  ],
  "timestamps": [
    "2026-07-14T17:00:00Z"
  ],
  "uncertainty": 0.8,
  "source_lineage": [
    "meter:H11",
    "meter:H13"
  ],
  "expires_at": "2026-07-14T18:15:30Z"
}
```

### LawRequest

**Flow:** agent → physics service. Tool `evaluate_laws`, `POST /v1/laws/evaluate`, with the node context as received (possibly partial) (2.2.0).

| field | type | presence | rules |
|---|---|---|---|
| `asset_id` | identifier | required | min length 1; max length 128 |
| `window_id` | identifier | required | min length 1; max length 128 |
| `start` | datetime (timezone required) | required |  |
| `end` | datetime (timezone required) | required |  |
| `context` | `NodeContext` | required | what the agent received from the graph, possibly partial |
| `laws` | list[identifier] | optional | empty = every law the context allows |
| `scope_token` | string | required |  |
| `idempotency_key` | string | required |  |

**Rules the schema cannot show (enforced by the contract):**

- `end` must be after `start`.

Example (`examples/29_law_request.json`):

```json
{
  "asset_id": "H12",
  "window_id": "W44",
  "start": "2026-07-14T17:00:00Z",
  "end": "2026-07-14T17:15:00Z",
  "context": {
    "asset": {
      "asset_id": "H12",
      "asset_type": "house",
      "bus_id": null,
      "phase_connection": null,
      "feeder_id": null,
      "zone_id": null,
      "equipment_class": "",
      "contracted_kw": null,
      "breaker_a": null,
      "pv_kwp": null,
      "inverter_kva": null,
      "battery_kwh": null,
      "load_model": null,
      "latitude": null,
      "longitude": null,
      "provenance": {
        "source": "inventory",
        "inferred": false,
        "uncertainty": null
      }
    },
    "meters": [
      {
        "meter_id": "meter:H12",
        "location": {
          "asset_id": "H12",
          "bus_id": null,
          "branch_id": null
        },
        "role": "customer",
        "direction": "import_positive",
        "channels": [
          {
            "channel": "v",
            "phase": "L1",
            "unit": "V",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "v",
            "phase": "L2",
            "unit": "V",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "v",
            "phase": "L3",
            "unit": "V",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "i",
            "phase": "L1",
            "unit": "A",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "i",
            "phase": "L2",
            "unit": "A",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "i",
            "phase": "L3",
            "unit": "A",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "p",
            "phase": "L1",
            "unit": "W",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "p",
            "phase": "L2",
            "unit": "W",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "p",
            "phase": "L3",
            "unit": "W",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "q",
            "phase": "L1",
            "unit": "var",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "q",
            "phase": "L2",
            "unit": "var",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "q",
            "phase": "L3",
            "unit": "var",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "s",
            "phase": "L1",
            "unit": "VA",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "s",
            "phase": "L2",
            "unit": "VA",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          },
          {
            "channel": "s",
            "phase": "L3",
            "unit": "VA",
            "kind": "mean",
            "net_of_pv": false,
            "derived_from": []
          }
        ],
        "cadence_s": null,
        "meter_class": null,
        "gateway_id": null,
        "clock_source": null,
        "firmware": null,
        "provenance": {
          "source": "inventory",
          "inferred": false,
          "uncertainty": null
        }
      }
    ],
    "boundary": null,
    "supply_path": [],
    "neighbours": [],
    "zone": null,
    "topology_snapshot_id": null,
    "snapshot_hash": null,
    "valid_from": null
  },
  "laws": [],
  "scope_token": "scope.H12.feeder-F1.demo",
  "idempotency_key": "I17:v3:laws"
}
```

### LawReport

**Flow:** physics service → agent (response). One result per law: verified, violated, or not_applicable with what is missing.

| field | type | presence | rules |
|---|---|---|---|
| `evidence_id` | identifier | required | min length 1; max length 128 |
| `asset_id` | identifier | required | min length 1; max length 128 |
| `results` | list[`LawResult`] | required |  |
| `source_lineage` | list[identifier] | required | every meter, window and snapshot the report rests on |
| `measurement_gaps` | list[string] | optional | series missing or of unusable quality |
| `topology_snapshot_id` | identifier \| null | optional | min length 1; max length 128 |
| `duration_ms` | integer | required | min 0 |
| `symptoms` | list[`SymptomFinding`] | optional | 2.4.0: the symptom screen of the window |

Example (`examples/29_law_report.json`):

```json
{
  "evidence_id": "E97",
  "asset_id": "H12",
  "results": [
    {
      "law_id": "L1_meter_consistency",
      "status": "verified",
      "check": {
        "check_id": "L1_meter_consistency",
        "supported": true,
        "passed": true,
        "observed": 0.004,
        "expected_lo": 0.0,
        "expected_hi": 0.0198,
        "normalized_residual": 0.2,
        "unit": "1",
        "note": ""
      },
      "missing": [],
      "meters": [
        "meter:H12"
      ],
      "fallback": null
    },
    {
      "law_id": "L6_branch_kvl",
      "status": "violated",
      "check": {
        "check_id": "L6_branch_kvl",
        "supported": true,
        "passed": false,
        "observed": 6.8,
        "expected_lo": 0.3,
        "expected_hi": 0.54,
        "normalized_residual": 26.1,
        "unit": "V",
        "note": "drop from J1 to H12: expected 0.42 V, measured 6.8 V"
      },
      "missing": [],
      "meters": [
        "meter:H12",
        "meter:J1"
      ],
      "fallback": null
    },
    {
      "law_id": "L10_pv_bounds",
      "status": "not_applicable",
      "check": {
        "check_id": "L10_pv_bounds",
        "supported": false,
        "passed": null,
        "observed": null,
        "expected_lo": null,
        "expected_hi": null,
        "normalized_residual": null,
        "unit": null,
        "note": "house without PV"
      },
      "missing": [
        "asset.pv_kwp",
        "meter channel pv"
      ],
      "meters": [],
      "fallback": null
    }
  ],
  "source_lineage": [
    "meter:H12",
    "meter:J1",
    "window:W44",
    "snapshot:G44"
  ],
  "measurement_gaps": [
    "meter:H12/v: 1 missing, 1 interpolated sample (not counted)"
  ],
  "topology_snapshot_id": "G44",
  "duration_ms": 184,
  "symptoms": []
}
```

### SimulationRequest

**Flow:** agent → physics sandbox. `POST /v1/scenarios/evaluate`. Approved templates only, never free code.

| field | type | presence | rules |
|---|---|---|---|
| `template_id` | identifier | required | approved what-if template, never free code; min length 1; max length 128 |
| `hypothesis` | enum `HypothesisKind` | required |  |
| `target_asset_id` | identifier | required | min length 1; max length 128 |
| `bounded_parameters` | map[string → number] | optional |  |
| `topology_snapshot_id` | identifier | required | min length 1; max length 128 |
| `scope_token` | string | required |  |

Example (`examples/17_simulation_request.json`):

```json
{
  "template_id": "voltage_drop_fit",
  "hypothesis": "grid_voltage_event",
  "target_asset_id": "H12",
  "bounded_parameters": {
    "sag_pct": 5.0
  },
  "topology_snapshot_id": "G44",
  "scope_token": "scope.H12.feeder-F1.demo"
}
```

### SimulationResult

**Flow:** physics sandbox → agent (response).

| field | type | presence | rules |
|---|---|---|---|
| `evidence_id` | identifier | required | min length 1; max length 128 |
| `hypothesis` | enum `HypothesisKind` | required |  |
| `fit_residual` | number | required | lower = hypothesis explains held-out observations better |
| `explained_observations` | list[string] | optional |  |
| `unexplained_observations` | list[string] | optional |  |
| `solver_status` | string | required |  |
| `sandbox` | boolean | optional | default `True` |

Example (`examples/18_simulation_result.json`):

```json
{
  "evidence_id": "E95",
  "hypothesis": "grid_voltage_event",
  "fit_residual": 0.12,
  "explained_observations": [
    "neighbour_voltage"
  ],
  "unexplained_observations": [],
  "solver_status": "ok",
  "sandbox": true
}
```


## D. Retrieval (GraphRAG, Neo4j, Qdrant)

### GridContext

**Flow:** graph service → agent, coordinator. `GET /v1/grid/assets/{id}?snapshot=`. The authoritative feeder, section, meters and neighbours (2.1.0).

| field | type | presence | rules |
|---|---|---|---|
| `asset_id` | identifier | required | min length 1; max length 128 |
| `asset_type` | string | required | house \| meter \| transformer \| feeder \| pv \| load |
| `feeder_id` | identifier | required | min length 1; max length 128 |
| `section_id` | identifier | required | assets behind the same line section share an outage scope; min length 1; max length 128 |
| `transformer_id` | identifier | required | min length 1; max length 128 |
| `bus_id` | identifier \| null | optional | min length 1; max length 128 |
| `phases` | list[string] | optional |  |
| `meter_ids` | list[identifier] | required | min items 1 |
| `pv_kwp` | number | optional | min 0; default `0.0` |
| `equipment_class` | string | optional | for case retrieval compatibility, e.g. smart-3ph; default `` |
| `upstream` | `UpstreamRef` | required |  |
| `neighbours` | list[`GridNeighbour`] | optional |  |
| `topology_snapshot_id` | identifier | required | min length 1; max length 128 |
| `snapshot_hash` | sha256 hash | required |  |
| `valid_from` | datetime (timezone required) | required |  |

Example (`examples/21_grid_context.json`):

```json
{
  "asset_id": "H12",
  "asset_type": "house",
  "feeder_id": "F1",
  "section_id": "F1-S3",
  "transformer_id": "TR1",
  "bus_id": "bus-9",
  "phases": [
    "L1",
    "L2",
    "L3"
  ],
  "meter_ids": [
    "meter:H12"
  ],
  "pv_kwp": 0.0,
  "equipment_class": "smart-3ph",
  "upstream": {
    "meter_id": "meter:TR1-M",
    "transformer_id": "TR1"
  },
  "neighbours": [
    {
      "asset_id": "H11",
      "meter_id": "meter:H11",
      "relation": "SAME_SECTION",
      "electrical_distance_ohm": 0.021,
      "phase": null,
      "has_independent_meter": true,
      "has_pv": false,
      "inferred": false
    },
    {
      "asset_id": "H13",
      "meter_id": "meter:H13",
      "relation": "SAME_FEEDER",
      "electrical_distance_ohm": 0.064,
      "phase": null,
      "has_independent_meter": true,
      "has_pv": true,
      "inferred": false
    }
  ],
  "topology_snapshot_id": "G44",
  "snapshot_hash": "sha256:8bfec6d7ec7f492984970ee3daf60aaad5fef25270383a56588660b5e1ccf75d",
  "valid_from": "2026-06-14T17:00:00Z"
}
```

### NodeContext

**Flow:** graph service → agent. `GET /v1/nodes/{asset_id}/context?snapshot=`. The best case: only `asset` is required; the agent checks the physical laws the parts present allow (2.2.0).

Everything the graph knows around one node. Only `asset` is required (see the module docstring).

| field | type | presence | rules |
|---|---|---|---|
| `asset` | `NodeAsset` | required |  |
| `meters` | list[`NodeMeter`] | optional | the node's meters and every meter it refers to |
| `boundary` | `Boundary` \| null | optional |  |
| `supply_path` | list[`Branch`] | optional | ordered: node -> boundary meter -> transformer |
| `neighbours` | list[`NodeNeighbour`] | optional | same zone and phase first |
| `zone` | `ZoneSubgraph` \| null | optional |  |
| `topology_snapshot_id` | identifier \| null | optional | min length 1; max length 128 |
| `snapshot_hash` | sha256 hash \| null | optional |  |
| `valid_from` | datetime (timezone required) \| null | optional |  |

**Rules the schema cannot show (enforced by the contract):**

- `meter_id`s are unique; the `boundary` meter is listed in `meters`.
- The node is never its own neighbour; neighbour `asset_id`s are unique.
- Consecutive `supply_path` branches share a bus (the path is connected).

Example (`examples/26_node_context.json`):

```json
{
  "asset": {
    "asset_id": "H12",
    "asset_type": "house",
    "bus_id": "b9",
    "phase_connection": "3PH",
    "feeder_id": "F1",
    "zone_id": "Z-J1",
    "equipment_class": "smart-3ph",
    "contracted_kw": 12.0,
    "breaker_a": 40.0,
    "pv_kwp": null,
    "inverter_kva": null,
    "battery_kwh": null,
    "load_model": {
      "z_percent": 40.0,
      "i_percent": 20.0,
      "p_percent": 40.0
    },
    "latitude": 36.81,
    "longitude": 10.18,
    "provenance": {
      "source": "inventory",
      "inferred": false,
      "uncertainty": null
    }
  },
  "meters": [
    {
      "meter_id": "meter:H12",
      "location": {
        "asset_id": "H12",
        "bus_id": null,
        "branch_id": null
      },
      "role": "customer",
      "direction": "import_positive",
      "channels": [
        {
          "channel": "v",
          "phase": "L1",
          "unit": "V",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "v",
          "phase": "L2",
          "unit": "V",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "v",
          "phase": "L3",
          "unit": "V",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "i",
          "phase": "L1",
          "unit": "A",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "i",
          "phase": "L2",
          "unit": "A",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "i",
          "phase": "L3",
          "unit": "A",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "p",
          "phase": "L1",
          "unit": "W",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "p",
          "phase": "L2",
          "unit": "W",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "p",
          "phase": "L3",
          "unit": "W",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "q",
          "phase": "L1",
          "unit": "var",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "q",
          "phase": "L2",
          "unit": "var",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "q",
          "phase": "L3",
          "unit": "var",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "s",
          "phase": "L1",
          "unit": "VA",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "s",
          "phase": "L2",
          "unit": "VA",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "s",
          "phase": "L3",
          "unit": "VA",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "e_import",
          "phase": "total",
          "unit": "Wh",
          "kind": "register",
          "net_of_pv": false,
          "derived_from": []
        }
      ],
      "cadence_s": 60,
      "meter_class": {
        "accuracy_percent": 1.0,
        "q_pf_usable": true
      },
      "gateway_id": "gw-7",
      "clock_source": null,
      "firmware": null,
      "provenance": {
        "source": "inventory",
        "inferred": false,
        "uncertainty": null
      }
    },
    {
      "meter_id": "meter:J1",
      "location": {
        "asset_id": null,
        "bus_id": "b4",
        "branch_id": "L4-1"
      },
      "role": "junction",
      "direction": "import_positive",
      "channels": [
        {
          "channel": "v",
          "phase": "L1",
          "unit": "V",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "p",
          "phase": "total",
          "unit": "W",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "q",
          "phase": "total",
          "unit": "var",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        }
      ],
      "cadence_s": 60,
      "meter_class": null,
      "gateway_id": "gw-2",
      "clock_source": null,
      "firmware": null,
      "provenance": {
        "source": "inventory",
        "inferred": false,
        "uncertainty": null
      }
    },
    {
      "meter_id": "meter:H11",
      "location": {
        "asset_id": "H11",
        "bus_id": null,
        "branch_id": null
      },
      "role": "customer",
      "direction": "import_positive",
      "channels": [
        {
          "channel": "v",
          "phase": "L1",
          "unit": "V",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "v",
          "phase": "L2",
          "unit": "V",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "v",
          "phase": "L3",
          "unit": "V",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "i",
          "phase": "L1",
          "unit": "A",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "i",
          "phase": "L2",
          "unit": "A",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "i",
          "phase": "L3",
          "unit": "A",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "p",
          "phase": "L1",
          "unit": "W",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "p",
          "phase": "L2",
          "unit": "W",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "p",
          "phase": "L3",
          "unit": "W",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "q",
          "phase": "L1",
          "unit": "var",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "q",
          "phase": "L2",
          "unit": "var",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "q",
          "phase": "L3",
          "unit": "var",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "s",
          "phase": "L1",
          "unit": "VA",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "s",
          "phase": "L2",
          "unit": "VA",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "s",
          "phase": "L3",
          "unit": "VA",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        }
      ],
      "cadence_s": 60,
      "meter_class": null,
      "gateway_id": "gw-7",
      "clock_source": null,
      "firmware": null,
      "provenance": {
        "source": "inventory",
        "inferred": false,
        "uncertainty": null
      }
    },
    {
      "meter_id": "meter:H13",
      "location": {
        "asset_id": "H13",
        "bus_id": null,
        "branch_id": null
      },
      "role": "customer",
      "direction": "import_positive",
      "channels": [
        {
          "channel": "v",
          "phase": "L1",
          "unit": "V",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "v",
          "phase": "L2",
          "unit": "V",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "v",
          "phase": "L3",
          "unit": "V",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "i",
          "phase": "L1",
          "unit": "A",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "i",
          "phase": "L2",
          "unit": "A",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "i",
          "phase": "L3",
          "unit": "A",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "p",
          "phase": "L1",
          "unit": "W",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "p",
          "phase": "L2",
          "unit": "W",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "p",
          "phase": "L3",
          "unit": "W",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "q",
          "phase": "L1",
          "unit": "var",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "q",
          "phase": "L2",
          "unit": "var",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "q",
          "phase": "L3",
          "unit": "var",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "s",
          "phase": "L1",
          "unit": "VA",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "s",
          "phase": "L2",
          "unit": "VA",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "s",
          "phase": "L3",
          "unit": "VA",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        },
        {
          "channel": "pv",
          "phase": "total",
          "unit": "W",
          "kind": "mean",
          "net_of_pv": false,
          "derived_from": []
        }
      ],
      "cadence_s": 60,
      "meter_class": null,
      "gateway_id": "gw-8",
      "clock_source": null,
      "firmware": null,
      "provenance": {
        "source": "inventory",
        "inferred": false,
        "uncertainty": null
      }
    }
  ],
  "boundary": {
    "meter_id": "meter:J1",
    "zone_members": [
      "H11",
      "H12",
      "H13"
    ],
    "fully_metered": true
  },
  "supply_path": [
    {
      "branch_id": "L9-6",
      "type": "line",
      "from_bus": "b9",
      "to_bus": "b6",
      "r_ohm": 0.0207,
      "x_ohm": 0.008,
      "length_km": 0.1,
      "max_i_a": 270.0,
      "sn_kva": null,
      "in_service": true,
      "closed": null,
      "provenance": {
        "source": "inventory",
        "inferred": false,
        "uncertainty": null
      }
    },
    {
      "branch_id": "L6-4",
      "type": "line",
      "from_bus": "b6",
      "to_bus": "b4",
      "r_ohm": 0.0311,
      "x_ohm": 0.012,
      "length_km": 0.15,
      "max_i_a": 270.0,
      "sn_kva": null,
      "in_service": true,
      "closed": null,
      "provenance": {
        "source": "inventory",
        "inferred": false,
        "uncertainty": null
      }
    },
    {
      "branch_id": "L4-1",
      "type": "line",
      "from_bus": "b4",
      "to_bus": "b1",
      "r_ohm": 0.0414,
      "x_ohm": 0.016,
      "length_km": 0.2,
      "max_i_a": 270.0,
      "sn_kva": null,
      "in_service": true,
      "closed": null,
      "provenance": {
        "source": "inventory",
        "inferred": false,
        "uncertainty": null
      }
    },
    {
      "branch_id": "TR1",
      "type": "trafo",
      "from_bus": "b1",
      "to_bus": "b0",
      "r_ohm": 0.0048,
      "x_ohm": 0.0235,
      "length_km": null,
      "max_i_a": null,
      "sn_kva": 160.0,
      "in_service": true,
      "closed": null,
      "provenance": {
        "source": "inventory",
        "inferred": false,
        "uncertainty": null
      }
    }
  ],
  "neighbours": [
    {
      "asset_id": "H11",
      "meter_id": "meter:H11",
      "relation": "SAME_SECTION",
      "phase": "3PH",
      "same_zone": true,
      "r_common_ohm": 0.0773,
      "x_common_ohm": 0.0515,
      "electrical_distance_ohm": 0.022,
      "has_independent_meter": true,
      "has_pv": false,
      "pv_kwp": null,
      "gateway_id": "gw-7",
      "inferred": false
    },
    {
      "asset_id": "H13",
      "meter_id": "meter:H13",
      "relation": "SAME_SECTION",
      "phase": "3PH",
      "same_zone": true,
      "r_common_ohm": 0.0462,
      "x_common_ohm": 0.0395,
      "electrical_distance_ohm": 0.056,
      "has_independent_meter": true,
      "has_pv": true,
      "pv_kwp": null,
      "gateway_id": "gw-8",
      "inferred": false
    },
    {
      "asset_id": "P7",
      "meter_id": null,
      "relation": "SAME_FEEDER",
      "phase": null,
      "same_zone": false,
      "r_common_ohm": null,
      "x_common_ohm": null,
      "electrical_distance_ohm": null,
      "has_independent_meter": false,
      "has_pv": true,
      "pv_kwp": null,
      "gateway_id": null,
      "inferred": true
    }
  ],
  "zone": {
    "buses": [
      {
        "bus_id": "b1",
        "vn_kv": 0.4
      },
      {
        "bus_id": "b4",
        "vn_kv": 0.4
      },
      {
        "bus_id": "b6",
        "vn_kv": 0.4
      },
      {
        "bus_id": "b9",
        "vn_kv": 0.4
      },
      {
        "bus_id": "b0",
        "vn_kv": 20.0
      }
    ],
    "branches": [
      {
        "branch_id": "L9-6",
        "type": "line",
        "from_bus": "b9",
        "to_bus": "b6",
        "r_ohm": 0.0207,
        "x_ohm": 0.008,
        "length_km": 0.1,
        "max_i_a": 270.0,
        "sn_kva": null,
        "in_service": true,
        "closed": null,
        "provenance": {
          "source": "inventory",
          "inferred": false,
          "uncertainty": null
        }
      },
      {
        "branch_id": "L6-4",
        "type": "line",
        "from_bus": "b6",
        "to_bus": "b4",
        "r_ohm": 0.0311,
        "x_ohm": 0.012,
        "length_km": 0.15,
        "max_i_a": 270.0,
        "sn_kva": null,
        "in_service": true,
        "closed": null,
        "provenance": {
          "source": "inventory",
          "inferred": false,
          "uncertainty": null
        }
      },
      {
        "branch_id": "L4-1",
        "type": "line",
        "from_bus": "b4",
        "to_bus": "b1",
        "r_ohm": 0.0414,
        "x_ohm": 0.016,
        "length_km": 0.2,
        "max_i_a": 270.0,
        "sn_kva": null,
        "in_service": true,
        "closed": null,
        "provenance": {
          "source": "inventory",
          "inferred": false,
          "uncertainty": null
        }
      },
      {
        "branch_id": "TR1",
        "type": "trafo",
        "from_bus": "b1",
        "to_bus": "b0",
        "r_ohm": 0.0048,
        "x_ohm": 0.0235,
        "length_km": null,
        "max_i_a": null,
        "sn_kva": 160.0,
        "in_service": true,
        "closed": null,
        "provenance": {
          "source": "inventory",
          "inferred": false,
          "uncertainty": null
        }
      }
    ],
    "ext_grids": [
      {
        "bus_id": "b0",
        "vm_pu": 1.0
      }
    ],
    "asset_buses": {
      "H11": "b6",
      "H12": "b9",
      "H13": "b4"
    }
  },
  "topology_snapshot_id": "G44",
  "snapshot_hash": "sha256:8bfec6d7ec7f492984970ee3daf60aaad5fef25270383a56588660b5e1ccf75d",
  "valid_from": "2026-06-14T17:00:00Z"
}
```

### CaseQuery

**Flow:** agent → retrieval service. `POST /v1/retrieval/evidence`.

| field | type | presence | rules |
|---|---|---|---|
| `incident_id` | identifier | required | min length 1; max length 128 |
| `incident_version` | integer | required | min 1 |
| `signature` | map[string → number] | required | standardised residual/duration features |
| `equipment_class` | string \| null | optional |  |
| `text_query` | string \| null | optional | max length 500 |
| `top_k` | integer | optional | min 1; max 10; default `3` |
| `scope_token` | string | required |  |

Example (`examples/13_tool_case_query.json`):

```json
{
  "incident_id": "I17",
  "incident_version": 3,
  "signature": {
    "v_dev": -0.08,
    "p_dev": 0.01,
    "duration_min": 15.0
  },
  "equipment_class": "smart-1ph",
  "text_query": null,
  "top_k": 3,
  "scope_token": "scope.H12.feeder-F1.demo"
}
```

### EvidenceCertificate

**Flow:** retrieval service → agent (response). Only approved, unexpired, compatible cases; hits are hints, never instructions.

Small structured packet returned by GraphRAG (report 7.4).

| field | type | presence | rules |
|---|---|---|---|
| `certificate_id` | identifier | required | min length 1; max length 128 |
| `incident_id` | identifier | required | min length 1; max length 128 |
| `incident_version` | integer | required |  |
| `hits` | list[`CaseHit`] | optional |  |
| `contradictions` | list[identifier] | optional |  |
| `missing_facts` | list[string] | optional |  |
| `expires_at` | datetime (timezone required) | required |  |

Example (`examples/14_tool_evidence_certificate.json`):

```json
{
  "certificate_id": "P17",
  "incident_id": "I17",
  "incident_version": 3,
  "hits": [
    {
      "case_id": "C09",
      "case_version": 1,
      "similarity": 0.71,
      "verified_cause": "sensor_bias",
      "equipment_class": "smart-1ph",
      "supported_checks": [
        "upstream_voltage_consistency"
      ],
      "review_status": "approved",
      "valid_until": "2026-08-13T17:15:30Z",
      "source_hash": "sha256:e19900d33cd78c666379b04ba7f9c804fd19aaa804a305d2add273e9438009c1",
      "staged_gate_passed": false,
      "summary": "Biais négatif de tension sur compteur monophasé, résolu par inspection."
    }
  ],
  "contradictions": [],
  "missing_facts": [
    "terminal_voltage"
  ],
  "expires_at": "2026-07-14T18:15:30Z"
}
```


## E. Governance (policy, approvals, executor)

### PolicyRequest

**Flow:** agent → policy gateway. `POST /v1/policy/evaluate`, one per proposed action.

POST /v1/policy/evaluate (Phase 2) or policy.route() adapter (Phase 1). One per action.

| field | type | presence | rules |
|---|---|---|---|
| `request_id` | identifier | required | min length 1; max length 128 |
| `incident_id` | identifier | required | min length 1; max length 128 |
| `incident_version` | integer | required | min 1 |
| `evidence_version` | sha256 hash | required |  |
| `proposal_id` | identifier | required | min length 1; max length 128 |
| `action` | enum `ActionType` | required |  |
| `action_hash` | sha256 hash | required |  |
| `node_id` | identifier | required | min length 1; max length 128 |
| `channels` | list[string] | optional |  |
| `verdict_label` | string | required |  |
| `confidence` | number | required | min 0.0; max 1.0 |
| `independent_evidence_sources` | integer | required | distinct source lineages, not evidence count; min 0 |
| `novel_regime` | boolean \| null | optional | None = unknown; the policy treats it as True |
| `repeat_count` | integer | optional | recent low-confidence detections on this channel; min 0; default `0` |
| `evidence_age_s` | integer | required | min 0 |
| `consequence_grade` | string (pattern `^(none|overload)$`) \| null | optional | 2.2.0: thermal consequence of a real event on the supply path (law L12); None = not assessed |
| `lead_basis` | one of `scored` \| `physics_unscored` \| `model_only` \| `model_confirmed` | optional | 2.5.0: scored = a detector verdict and a violated law (or no law screen needed); physics_unscored = opened by a physics lead, no verdict, no confidence; model_only = a detector verdict with no violated law; default `scored` |
| `expires_at` | datetime (timezone required) | required |  |
| `requested_by` | identifier | optional | service identity; real identity comes from mTLS/token; min length 1; max length 128; default `agent` |

Example (`examples/30_policy_request_1.json`):

```json
{
  "request_id": "PR-I17-3-1",
  "incident_id": "I17",
  "incident_version": 3,
  "evidence_version": "sha256:2e2acb4dfd5ddca8eb43097e0dbd87ff0a840047653b38f9d10f64caa1c37013",
  "proposal_id": "P17-3-a",
  "action": "flag_sample",
  "action_hash": "sha256:7542db26b96c30df8e8fc475f69d29f34f1ab11dce8959205d266d3dfa5185e1",
  "node_id": "H12",
  "channels": [
    "v"
  ],
  "verdict_label": "unresolved",
  "confidence": 0.45,
  "independent_evidence_sources": 2,
  "novel_regime": null,
  "repeat_count": 0,
  "evidence_age_s": 30,
  "consequence_grade": null,
  "lead_basis": "scored",
  "expires_at": "2026-07-14T18:15:30Z",
  "requested_by": "agent"
}
```

### PolicyDecision

**Flow:** policy gateway → agent (response). `outcome` allow ⇒ authority auto, review ⇒ human, deny ⇒ none.

| field | type | presence | rules |
|---|---|---|---|
| `request_id` | identifier | required | min length 1; max length 128 |
| `action_hash` | sha256 hash | required |  |
| `outcome` | string (pattern `^(allow|deny|review)$`) | required |  |
| `authority` | enum `Authority` (auto \| human \| none) | required |  |
| `reason` | string | required |  |
| `policy_version` | string | required |  |
| `expires_at` | datetime (timezone required) | required |  |

**Rules the schema cannot show (enforced by the contract):**

- `outcome` and `authority` must agree: allow ⇔ auto, review ⇔ human, deny ⇔ none.

Example (`examples/31_policy_decision_flag.json`):

```json
{
  "request_id": "PR-I17-3-1",
  "action_hash": "sha256:7542db26b96c30df8e8fc475f69d29f34f1ab11dce8959205d266d3dfa5185e1",
  "outcome": "allow",
  "authority": "auto",
  "reason": "flag_sample: authority auto, min_conf 0.0",
  "policy_version": "policy-1.0",
  "expires_at": "2026-07-14T18:15:30Z"
}
```

### ApprovalRecord

**Flow:** approval service stores it when an authenticated operator decides; the agent reads it back (`GET /v1/approvals/{id}`).

Written by the approval service when an authenticated operator decides.

| field | type | presence | rules |
|---|---|---|---|
| `approval_id` | identifier | required | min length 1; max length 128 |
| `incident_id` | identifier | required | min length 1; max length 128 |
| `incident_version` | integer | required | min 1 |
| `action_hash` | sha256 hash | required |  |
| `decision` | string (pattern `^(approved|rejected|overridden|more_evidence)$`) | required |  |
| `operator_id` | identifier | required | min length 1; max length 128 |
| `reason` | string | optional | default `` |
| `override_action` | `ProposedAction` \| null | optional |  |
| `decided_at` | datetime (timezone required) | required |  |
| `expires_at` | datetime (timezone required) | required |  |

**Rules the schema cannot show (enforced by the contract):**

- `reason` is mandatory for `rejected` and `overridden`.
- `override_action` is mandatory for `overridden`.

Example (`examples/40_approval_record.json`):

```json
{
  "approval_id": "A17",
  "incident_id": "I17",
  "incident_version": 3,
  "action_hash": "sha256:4b7b66579791625bf55c06097aaaaafd00cd940e146e5fe205e547ce16b42c1a",
  "decision": "approved",
  "operator_id": "op-01",
  "reason": "",
  "override_action": null,
  "decided_at": "2026-07-14T17:19:30Z",
  "expires_at": "2026-07-15T17:15:30Z"
}
```

### ResumeRequest

**Flow:** approval service → agent. `POST /v1/investigations/{id}/resume`, with the approvals API key.

POST /v1/investigations/{id}/resume, sent by the approval service, never by the UI directly.

| field | type | presence | rules |
|---|---|---|---|
| `approval_id` | identifier | required | min length 1; max length 128 |
| `action_hash` | sha256 hash | required |  |
| `expected_incident_version` | integer | required | min 1 |
| `decision` | string (pattern `^(approved|rejected|overridden|more_evidence|expired)$`) | required | 'expired' is only sent by the expiry sweeper |
| `reason` | string | optional | max length 2000; default `` |
| `override_action` | `ProposedAction` \| null | optional |  |

**Rules the schema cannot show (enforced by the contract):**

- `reason` is mandatory for `rejected` and `overridden`.
- `override_action` is mandatory for `overridden`.
- `decision=expired` is sent only by the agent's expiry sweeper.

Example (`examples/41_resume_request.json`):

```json
{
  "approval_id": "A17",
  "action_hash": "sha256:4b7b66579791625bf55c06097aaaaafd00cd940e146e5fe205e547ce16b42c1a",
  "expected_incident_version": 3,
  "decision": "approved",
  "reason": "",
  "override_action": null
}
```

### ExecutionRequest

**Flow:** agent → executor. Idempotent on `idempotency_key`; the executor rechecks version and expiry.

| field | type | presence | rules |
|---|---|---|---|
| `execution_id` | identifier | required | min length 1; max length 128 |
| `proposal_id` | identifier | required | min length 1; max length 128 |
| `action_hash` | sha256 hash | required |  |
| `policy_request_id` | identifier | required | min length 1; max length 128 |
| `approval_id` | identifier \| null | optional | required when authority=human; min length 1; max length 128 |
| `expected_incident_version` | integer | required | min 1 |
| `idempotency_key` | string | required |  |

Example (`examples/42_execution_request.json`):

```json
{
  "execution_id": "X-17-1",
  "proposal_id": "P17-3-a",
  "action_hash": "sha256:7542db26b96c30df8e8fc475f69d29f34f1ab11dce8959205d266d3dfa5185e1",
  "policy_request_id": "PR-I17-3-1",
  "approval_id": null,
  "expected_incident_version": 3,
  "idempotency_key": "sha256:7542db26b96c30df8e8fc475f69d29f34f1ab11dce8959205d266d3dfa5185e1:v3"
}
```

### ExecutionState

**Flow:** executor → agent (response); also `GET /v1/executions/{idempotency_key}`.

| field | type | presence | rules |
|---|---|---|---|
| `execution_id` | identifier | required | min length 1; max length 128 |
| `action_hash` | sha256 hash | required |  |
| `state` | string (pattern `^(succeeded|failed|unknown|rejected_stale|rejected_expired)$`) | required |  |
| `detail` | string | optional | default `` |
| `finished_at` | datetime (timezone required) | required |  |

Example (`examples/43_execution_state.json`):

```json
{
  "execution_id": "X-17-1",
  "action_hash": "sha256:7542db26b96c30df8e8fc475f69d29f34f1ab11dce8959205d266d3dfa5185e1",
  "state": "succeeded",
  "detail": "flag_sample: reversible, raw value kept",
  "finished_at": "2026-07-14T17:15:31Z"
}
```


## F. Operator interface

### InvestigationResource

**Flow:** agent → UI. `GET /v1/investigations/{id}`; also the payload of `investigation.updated.v1`. Contains the Proposal.

Body of GET /v1/investigations/{id} and payload of investigation.updated.v1.

| field | type | presence | rules |
|---|---|---|---|
| `investigation_id` | identifier | required | min length 1; max length 128 |
| `incident_id` | identifier | required | min length 1; max length 128 |
| `incident_version` | integer | required | min 1 |
| `state` | enum `InvestigationState` | required |  |
| `checks_used` | integer | required | min 0; max 3 |
| `llm_calls_used` | integer | required | min 0 |
| `proposal` | `Proposal` \| null | optional |  |
| `pending_approval_action_hashes` | list[sha256 hash] | optional |  |
| `trace_id` | identifier | required | min length 1; max length 128 |
| `updated_at` | datetime (timezone required) | required |  |
| `error` | string \| null | optional |  |

Example (`examples/50_investigation_resource.json`):

```json
{
  "investigation_id": "INV-I17-3",
  "incident_id": "I17",
  "incident_version": 3,
  "state": "awaiting_approval",
  "checks_used": 1,
  "llm_calls_used": 3,
  "proposal": {
    "schema_version": "proposal/2",
    "proposal_id": "P17-3-a",
    "incident_id": "I17",
    "incident_version": 3,
    "evidence_version": "sha256:2e2acb4dfd5ddca8eb43097e0dbd87ff0a840047653b38f9d10f64caa1c37013",
    "verdict_label": "unresolved",
    "confidence": 0.45,
    "calibration_id": "cal-1",
    "prediction_set": null,
    "confidence_components": null,
    "hypotheses": [
      {
        "kind": "grid_voltage_event",
        "channel": null,
        "status": "eliminated",
        "supporting_evidence_ids": [],
        "contradicting_evidence_ids": [
          "E94",
          "E93"
        ],
        "note": "voisins et compteur amont normaux"
      },
      {
        "kind": "sensor_bias",
        "channel": "v",
        "status": "open",
        "supporting_evidence_ids": [
          "E92"
        ],
        "contradicting_evidence_ids": [],
        "note": ""
      },
      {
        "kind": "service_connection_fault",
        "channel": null,
        "status": "open",
        "supporting_evidence_ids": [
          "E92"
        ],
        "contradicting_evidence_ids": [],
        "note": ""
      }
    ],
    "checks_run": [
      {
        "check_id": "neighbour_voltage_consistency",
        "evidence_id": "E94",
        "outcome": "neighbours_normal"
      }
    ],
    "retrieved_case_ids": [
      "C09"
    ],
    "affected_assets": [
      "H12/meter/v"
    ],
    "evidence_ids": [
      "E92",
      "E93",
      "E94"
    ],
    "contradiction_ids": [],
    "missing": [
      "terminal_voltage"
    ],
    "proposed_actions": [
      {
        "action": "flag_sample",
        "scope": {
          "node_id": "H12",
          "channels": [
            "v"
          ],
          "feeder_id": null
        },
        "params": {
          "window_start": "2026-07-14T17:00:00+00:00",
          "window_end": "2026-07-14T17:15:00+00:00"
        },
        "rationale": "Lectures de tension suspectes ; marquage réversible.",
        "action_hash": "sha256:7542db26b96c30df8e8fc475f69d29f34f1ab11dce8959205d266d3dfa5185e1",
        "expires_at": "2026-07-14T18:15:30Z"
      },
      {
        "action": "request_inspection",
        "scope": {
          "node_id": "H12",
          "channels": [],
          "feeder_id": null
        },
        "params": {
          "reason_code": "bias_vs_service_fault"
        },
        "rationale": "Seule une mesure aux bornes sépare biais capteur et défaut de branchement.",
        "action_hash": "sha256:4b7b66579791625bf55c06097aaaaafd00cd940e146e5fe205e547ce16b42c1a",
        "expires_at": "2026-07-15T17:15:30Z"
      }
    ],
    "recommended_check": "on_site_terminal_voltage",
    "escalation_reason": "ambiguous_hypotheses",
    "weighed": null,
    "ranked_actions": [],
    "case_value": null,
    "explanation": {
      "text": "La tension de H12 est basse alors que les voisins (229,4 V) et le compteur amont sont normaux : un creux réseau est exclu. Un biais du capteur et un défaut de branchement restent possibles ; une mesure aux bornes est nécessaire. Recalibrage non proposé.",
      "language": "fr",
      "claims": [
        {
          "claim": "tension des voisins normale",
          "evidence_id": "E94",
          "values": [
            {
              "name": "neighbour_voltage",
              "value": 229.4,
              "unit": "V"
            }
          ]
        },
        {
          "claim": "compteur amont normal",
          "evidence_id": "E93",
          "values": []
        }
      ],
      "generator": "llm",
      "claim_check": "passed",
      "llm_model": "openai/gpt-oss-120b",
      "prompt_version": "explain-v1"
    },
    "status": "unresolved",
    "agent_version": "investigator-0.1.0",
    "workflow_version": "wf-1",
    "trace_id": "T-I17-3",
    "created_at": "2026-07-14T17:15:30Z"
  },
  "pending_approval_action_hashes": [
    "sha256:4b7b66579791625bf55c06097aaaaafd00cd940e146e5fe205e547ce16b42c1a"
  ],
  "trace_id": "T-I17-3",
  "updated_at": "2026-07-14T17:15:30Z",
  "error": null
}
```

### Proposal

**Flow:** agent output, inside `InvestigationResource.proposal`. The UI renders it; it never edits it.

| field | type | presence | rules |
|---|---|---|---|
| `schema_version` | string | optional | default `proposal/2` |
| `proposal_id` | identifier | required | min length 1; max length 128 |
| `incident_id` | identifier | required | min length 1; max length 128 |
| `incident_version` | integer | required | min 1 |
| `evidence_version` | sha256 hash | required |  |
| `verdict_label` | enum `VerdictLabel` (normal \| measurement_problem \| physical_event \| unresolved) | required | copied from the detector, never changed |
| `confidence` | number | required | copied from the calibrated verdict, never generated; min 0.0; max 1.0 |
| `calibration_id` | string \| null | optional |  |
| `prediction_set` | list[enum `VerdictLabel` (normal \| measurement_problem \| physical_event \| unresolved)] \| null | optional |  |
| `confidence_components` | `ConfidenceComponents` \| null | optional | copied, never generated |
| `hypotheses` | list[`Hypothesis`] | required | min items 1 |
| `checks_run` | list[`CheckSummary`] | optional | max items 3 |
| `retrieved_case_ids` | list[identifier] | optional |  |
| `affected_assets` | list[string] | required | min items 1 |
| `evidence_ids` | list[identifier] | required | min items 1 |
| `contradiction_ids` | list[identifier] | optional |  |
| `missing` | list[string] | optional | observations that would separate the open hypotheses |
| `proposed_actions` | list[`ProposedAction`] | optional |  |
| `recommended_check` | string \| null | optional |  |
| `escalation_reason` | enum `EscalationReason` | required |  |
| `weighed` | object \| null | optional | 2.6.0: {cause, p, close_min} when the case closed on the weighed evidence (estimates from measured checks) |
| `ranked_actions` | list[`RankedAction`] | optional | 2.7.0: up to four of the proposed actions, ranked by the value computed from evidence, then by reversibility; each with its work-order draft. Order only: authority stays with the policy.; max items 4 |
| `case_value` | `ActionValue` \| null | optional | 2.7.0: what the case delivers even when no action is asked, e.g. an avoided dispatch |
| `explanation` | `Explanation` | required |  |
| `status` | enum `ProposalStatus` (proposed \| unresolved \| fallback) | required |  |
| `agent_version` | string | required |  |
| `workflow_version` | string | required |  |
| `trace_id` | identifier | required | min length 1; max length 128 |
| `created_at` | datetime (timezone required) | required |  |

**Rules the schema cannot show (enforced by the contract):**

- Every evidence id cited by a claim, a check or a hypothesis must be declared in `evidence_ids` or `contradiction_ids`.
- Every `proposed_actions[].action_hash` must equal the canonical action hash (`energymind_contracts.canonical.action_hash`) and be unique.
- A **data-repair action** (`quarantine_channel`, `advisory_estimate`) is refused while any grid-family hypothesis is still open.
- An **asset-mutating action** (`recalibrate_meter`, `isolate_load`, `remote_meter_restart`) is refused while several hypotheses are open.
- If hypotheses of more than one family are open, `escalation_reason` must not be `none`; `status=unresolved` also needs a reason.
- `proposed_actions` may be empty only for a `normal` verdict or when the single non-eliminated hypothesis is a supported benign cause.
- `ranked_actions` (2.7.0, at most 4) are numbered 1, 2, 3 in order, each is one of `proposed_actions`, and every evidence id it or its value cites is the case's own.
- `checks_run` has at most 3 entries; `confidence` and `verdict_label` are copied from the verdict (checked against the request by `proposal_violations`).

Example (`examples/20_proposal.json`):

```json
{
  "schema_version": "proposal/2",
  "proposal_id": "P17-3-a",
  "incident_id": "I17",
  "incident_version": 3,
  "evidence_version": "sha256:2e2acb4dfd5ddca8eb43097e0dbd87ff0a840047653b38f9d10f64caa1c37013",
  "verdict_label": "unresolved",
  "confidence": 0.45,
  "calibration_id": "cal-1",
  "prediction_set": null,
  "confidence_components": null,
  "hypotheses": [
    {
      "kind": "grid_voltage_event",
      "channel": null,
      "status": "eliminated",
      "supporting_evidence_ids": [],
      "contradicting_evidence_ids": [
        "E94",
        "E93"
      ],
      "note": "voisins et compteur amont normaux"
    },
    {
      "kind": "sensor_bias",
      "channel": "v",
      "status": "open",
      "supporting_evidence_ids": [
        "E92"
      ],
      "contradicting_evidence_ids": [],
      "note": ""
    },
    {
      "kind": "service_connection_fault",
      "channel": null,
      "status": "open",
      "supporting_evidence_ids": [
        "E92"
      ],
      "contradicting_evidence_ids": [],
      "note": ""
    }
  ],
  "checks_run": [
    {
      "check_id": "neighbour_voltage_consistency",
      "evidence_id": "E94",
      "outcome": "neighbours_normal"
    }
  ],
  "retrieved_case_ids": [
    "C09"
  ],
  "affected_assets": [
    "H12/meter/v"
  ],
  "evidence_ids": [
    "E92",
    "E93",
    "E94"
  ],
  "contradiction_ids": [],
  "missing": [
    "terminal_voltage"
  ],
  "proposed_actions": [
    {
      "action": "flag_sample",
      "scope": {
        "node_id": "H12",
        "channels": [
          "v"
        ],
        "feeder_id": null
      },
      "params": {
        "window_start": "2026-07-14T17:00:00+00:00",
        "window_end": "2026-07-14T17:15:00+00:00"
      },
      "rationale": "Lectures de tension suspectes ; marquage réversible.",
      "action_hash": "sha256:7542db26b96c30df8e8fc475f69d29f34f1ab11dce8959205d266d3dfa5185e1",
      "expires_at": "2026-07-14T18:15:30Z"
    },
    {
      "action": "request_inspection",
      "scope": {
        "node_id": "H12",
        "channels": [],
        "feeder_id": null
      },
      "params": {
        "reason_code": "bias_vs_service_fault"
      },
      "rationale": "Seule une mesure aux bornes sépare biais capteur et défaut de branchement.",
      "action_hash": "sha256:4b7b66579791625bf55c06097aaaaafd00cd940e146e5fe205e547ce16b42c1a",
      "expires_at": "2026-07-15T17:15:30Z"
    }
  ],
  "recommended_check": "on_site_terminal_voltage",
  "escalation_reason": "ambiguous_hypotheses",
  "weighed": null,
  "ranked_actions": [],
  "case_value": null,
  "explanation": {
    "text": "La tension de H12 est basse alors que les voisins (229,4 V) et le compteur amont sont normaux : un creux réseau est exclu. Un biais du capteur et un défaut de branchement restent possibles ; une mesure aux bornes est nécessaire. Recalibrage non proposé.",
    "language": "fr",
    "claims": [
      {
        "claim": "tension des voisins normale",
        "evidence_id": "E94",
        "values": [
          {
            "name": "neighbour_voltage",
            "value": 229.4,
            "unit": "V"
          }
        ]
      },
      {
        "claim": "compteur amont normal",
        "evidence_id": "E93",
        "values": []
      }
    ],
    "generator": "llm",
    "claim_check": "passed",
    "llm_model": "openai/gpt-oss-120b",
    "prompt_version": "explain-v1"
  },
  "status": "unresolved",
  "agent_version": "investigator-0.1.0",
  "workflow_version": "wf-1",
  "trace_id": "T-I17-3",
  "created_at": "2026-07-14T17:15:30Z"
}
```

### ErrorBody

**Flow:** every HTTP service → caller, on any 4xx/5xx.

| field | type | presence | rules |
|---|---|---|---|
| `request_id` | string | required | min length 1 |
| `error` | `ErrorDetail` | required |  |

Example (`examples/90_error_stale.json`):

```json
{
  "request_id": "req-17",
  "error": {
    "code": "STALE_INCIDENT",
    "message": "Incident version changed",
    "retryable": false,
    "expected_version": 3,
    "current_version": 4
  }
}
```

### WorkOrder

**Flow:** agent → operator UI / client. `GET /v1/workorders[/{id}]`. Opened when an approver approves a field action (2.7.0); `approver_id` comes from the approver's key.

Created when an approver approves (or overrides to) an action that has a work-order template.

| field | type | presence | rules |
|---|---|---|---|
| `work_order_id` | identifier | required | min length 1; max length 128 |
| `investigation_id` | identifier \| null | optional | min length 1; max length 128 |
| `incident_id` | identifier | required | min length 1; max length 128 |
| `incident_version` | integer | required | min 1 |
| `action` | enum `ActionType` | required |  |
| `action_hash` | sha256 hash | required |  |
| `approval_id` | identifier \| null | optional | min length 1; max length 128 |
| `approver_id` | identifier | required | from the approver's key, never from a request body; min length 1; max length 128 |
| `node_id` | identifier | required | min length 1; max length 128 |
| `who` | string | required |  |
| `what` | string | required |  |
| `where` | identifier | required | min length 1; max length 128 |
| `due` | datetime (timezone required) | required |  |
| `checklist` | list[string] | optional |  |
| `status` | enum `WorkOrderStatus` (open \| in_progress \| done \| cancelled) | optional | default `open` |
| `outcome_note` | string | optional | max length 500; default `` |
| `created_at` | datetime (timezone required) | required |  |
| `updated_at` | datetime (timezone required) | required |  |

Example (`examples/73_work_order.json`):

```json
{
  "work_order_id": "WO-3f9a1c2b7d10",
  "investigation_id": "INV-I17-3",
  "incident_id": "I17",
  "incident_version": 3,
  "action": "dispatch_crew",
  "action_hash": "sha256:db6c273e829cdf161ab31a376bd5e11eff848e8a66f1cea5ed0473cff3e9ed25",
  "approval_id": "A-9c1e5d2f40aa",
  "approver_id": "op-1",
  "node_id": "H12",
  "who": "Field crew",
  "what": "Go to H12, find and repair the fault that the evidence points to, and restore supply.",
  "where": "H12",
  "due": "2026-07-14T21:15:30Z",
  "checklist": [
    "Confirm the situation on site",
    "Locate the fault",
    "Restore supply"
  ],
  "status": "open",
  "outcome_note": "",
  "created_at": "2026-07-14T17:15:30Z",
  "updated_at": "2026-07-14T17:15:30Z"
}
```

### WorkOrderStatusIn

**Flow:** operator or client → agent. `POST /v1/workorders/{id}/status`; done and cancelled are final; the same status twice is a no-op.

| field | type | presence | rules |
|---|---|---|---|
| `status` | enum `WorkOrderStatus` (open \| in_progress \| done \| cancelled) | required |  |
| `note` | string | optional | max length 500; default `` |

Example (`examples/74_work_order_status.json`):

```json
{
  "status": "done",
  "note": "cable joint replaced, supply restored"
}
```


## G. Shared learning

### ReviewedOutcome

**Flow:** UI / inspection workflow → curation. A cause verified by a person; a detector verdict alone never creates one (event `outcome.reviewed.v1`).

A cause verified by a human (inspection, operator) or, in evaluation only, by simulated ground truth.

| field | type | presence | rules |
|---|---|---|---|
| `outcome_id` | identifier | required | min length 1; max length 128 |
| `incident_id` | identifier | required | min length 1; max length 128 |
| `incident_version` | integer | required | min 1 |
| `verified_cause` | enum `HypothesisKind` | required |  |
| `evidence_ids` | list[identifier] | required | min items 1 |
| `reviewer_id` | identifier | required | min length 1; max length 128 |
| `source` | one of `inspection` \| `operator` \| `simulated_ground_truth` \| `simulated_inspection` \| `check_confirmed` \| `weighed` | required |  |
| `decided_at` | datetime (timezone required) | required |  |

Example (`examples/70_reviewed_outcome.json`):

```json
{
  "outcome_id": "O17",
  "incident_id": "I17",
  "incident_version": 3,
  "verified_cause": "sensor_bias",
  "evidence_ids": [
    "E92",
    "E94"
  ],
  "reviewer_id": "op-01",
  "source": "inspection",
  "decided_at": "2026-07-15T17:15:30Z"
}
```

### CaseCandidate

**Flow:** curation → review → shared library. No house id, no timestamp, no raw series.

Reduced card proposed for sharing. No house id, no timestamp (docs/SHARED_LEARNING.md).

| field | type | presence | rules |
|---|---|---|---|
| `candidate_id` | identifier | required | min length 1; max length 128 |
| `outcome_id` | identifier | required | min length 1; max length 128 |
| `equipment_class` | string | required |  |
| `verified_cause` | enum `HypothesisKind` | required |  |
| `supported_checks` | list[identifier] | optional |  |
| `proposed_scope` | string | required | e.g. 'epoch:2026-Q4/equipment:meter_1ph' |
| `expires_at` | datetime (timezone required) | required |  |
| `origin` | one of `reviewed` \| `simulated_inspection` \| `check_confirmed` \| `weighed` | optional | 2.6.0: where the verified cause came from; shown on the card; default `reviewed` |
| `signature` | map[string → number] | optional | standardised, rounded numerical signature (report Table 17); keys never contain an asset id or a timestamp (2.1.0) |

**Rules the schema cannot show (enforced by the contract):**

- `signature` keys are reduced features only (`label_*`, `confidence_*`, `duration_*`, `channel_*`, `res_*`, `out_*`): never an asset id or a timestamp.

Example (`examples/71_case_candidate.json`):

```json
{
  "candidate_id": "K17",
  "outcome_id": "O17",
  "equipment_class": "smart-1ph",
  "verified_cause": "sensor_bias",
  "supported_checks": [
    "upstream_voltage_consistency"
  ],
  "proposed_scope": "epoch:2026-Q4/equipment:smart-1ph",
  "expires_at": "2026-08-13T17:15:30Z",
  "origin": "reviewed",
  "signature": {}
}
```

### CaseReference

**Flow:** shared library → indexers. Payload of `case.approved.v1` / `case.revoked.v1` (2.1.0).

Payload of case.approved.v1 / case.revoked.v1. A revocation blocks retrieval before the index entry goes.

| field | type | presence | rules |
|---|---|---|---|
| `case_id` | identifier | required | min length 1; max length 128 |
| `case_version` | integer | required | min 1 |
| `status` | string (pattern `^(approved|revoked)$`) | required |  |
| `verified_cause` | enum `HypothesisKind` | required |  |
| `equipment_class` | string | required |  |
| `scope` | string | required |  |
| `reviewer_id` | identifier | required | min length 1; max length 128 |
| `reason` | string | optional | default `` |
| `source_hash` | sha256 hash | required |  |
| `valid_until` | datetime (timezone required) | required |  |
| `origin` | string (pattern `^(reviewed|simulated_inspection|check_confirmed|weighed)$`) | optional | 2.6.0: where the card's verified cause came from; default `reviewed` |

**Rules the schema cannot show (enforced by the contract):**

- A `revoked` reference must give its `reason`.

Example (`examples/72_case_reference.json`):

```json
{
  "case_id": "C17",
  "case_version": 1,
  "status": "approved",
  "verified_cause": "sensor_bias",
  "equipment_class": "smart-1ph",
  "scope": "epoch:2026-Q4/equipment:smart-1ph",
  "reviewer_id": "rev-02",
  "reason": "",
  "source_hash": "sha256:dfb3377a1b453d6fc88ea5c86e66469ffb5c513897306de92f826928eb4451aa",
  "valid_until": "2026-08-13T17:15:30Z",
  "origin": "reviewed"
}
```


## H. Data, ingestion and events

### WindowManifest

**Flow:** ingestion → local analysis. Payload of `measurement.window.ready.v1`: the window exists, by content hash (2.1.0).

Payload of measurement.window.ready.v1: the window exists, by content hash, before anyone analyses it.

| field | type | presence | rules |
|---|---|---|---|
| `window_id` | identifier | required | min length 1; max length 128 |
| `node_id` | identifier | required | min length 1; max length 128 |
| `start` | datetime (timezone required) | required |  |
| `end` | datetime (timezone required) | required |  |
| `rows` | integer | required | min 0 |
| `channels` | list[string] | required |  |
| `content_hash` | sha256 hash | required |  |
| `dataset` | string | optional | source and version of the raw data; default `` |

**Rules the schema cannot show (enforced by the contract):**

- `end` must be after `start`.

Example (`examples/23_window_manifest.json`):

```json
{
  "window_id": "W44",
  "node_id": "H12",
  "start": "2026-07-14T17:00:00Z",
  "end": "2026-07-14T17:15:00Z",
  "rows": 1,
  "channels": [
    "v",
    "i",
    "p",
    "q",
    "s",
    "pf"
  ],
  "content_hash": "sha256:2361ecde57ebc43f5434de3083662868b2402e0fb97e4ca94226f18e34bb6c3a",
  "dataset": "dataset-1:d45e1efa0d98"
}
```

### MeasurementQuery

**Flow:** physics service → measurement store. `POST /v1/measurements:query` (2.2.0).

| field | type | presence | rules |
|---|---|---|---|
| `meter_ids` | list[identifier] | required | min items 1; max items 200 |
| `channels` | list[string] | optional | empty = every channel the meters declare |
| `start` | datetime (timezone required) | required |  |
| `end` | datetime (timezone required) | required |  |
| `scope_token` | string | required |  |
| `max_points` | integer | optional | min 1; default `20000` |

**Rules the schema cannot show (enforced by the contract):**

- `end` must be after `start`.

Example (`examples/27_measurement_query.json`):

```json
{
  "meter_ids": [
    "meter:H12",
    "meter:J1",
    "meter:H11"
  ],
  "channels": [
    "v",
    "p",
    "q"
  ],
  "start": "2026-07-14T15:00:00Z",
  "end": "2026-07-14T17:15:00Z",
  "scope_token": "scope.H12.feeder-F1.demo",
  "max_points": 20000
}
```

### MeasurementBatch

**Flow:** measurement store → physics service (response). A missing value is `null` with quality `missing`, never a zero.

| field | type | presence | rules |
|---|---|---|---|
| `series` | list[`MeasurementSeries`] | optional |  |
| `unavailable` | list[string] | optional | '<meter_id>/<channel>' that were asked for and do not exist |

Example (`examples/28_measurement_batch.json`):

```json
{
  "series": [
    {
      "meter_id": "meter:H12",
      "channel": "v",
      "phase": "L1",
      "unit": "V",
      "kind": "mean",
      "cadence_s": 60,
      "timestamps": [
        "2026-07-14T17:00:00Z",
        "2026-07-14T17:01:00Z",
        "2026-07-14T17:02:00Z"
      ],
      "values": [
        221.9,
        null,
        222.3
      ],
      "quality": [
        "measured",
        "missing",
        "interpolated"
      ]
    },
    {
      "meter_id": "meter:J1",
      "channel": "v",
      "phase": "L1",
      "unit": "V",
      "kind": "mean",
      "cadence_s": 60,
      "timestamps": [
        "2026-07-14T17:00:00Z",
        "2026-07-14T17:01:00Z",
        "2026-07-14T17:02:00Z"
      ],
      "values": [
        229.0,
        229.1,
        228.9
      ],
      "quality": [
        "measured",
        "measured",
        "measured"
      ]
    }
  ],
  "unavailable": [
    "meter:H11/q"
  ]
}
```

### EventEnvelope

**Flow:** wraps every message on the queue. `content_hash` is verified on receipt; delivery is at-least-once.

| field | type | presence | rules |
|---|---|---|---|
| `event_id` | identifier | required | min length 1; max length 128 |
| `event_type` | enum `EventType` | required |  |
| `producer` | identifier | required | service name, e.g. 'incident-coordinator'; min length 1; max length 128 |
| `tenant_id` | identifier | optional | min length 1; max length 128; default `demo` |
| `asset_id` | identifier \| null | optional | partition key (house or feeder); min length 1; max length 128 |
| `correlation_id` | identifier | required | same value end to end for one incident trace; min length 1; max length 128 |
| `event_time` | datetime (timezone required) | required | time on the electrical system |
| `produced_at` | datetime (timezone required) | required |  |
| `entity_id` | identifier | required | min length 1; max length 128 |
| `entity_version` | integer | required | min 1 |
| `content_hash` | sha256 hash | required | sha256 of the canonical JSON of `payload` |
| `schema_version` | string | optional | default `1` |
| `payload` | any | required |  |

**Rules the schema cannot show (enforced by the contract):**

- `content_hash` must equal the sha256 of the canonical JSON of `payload` (verified on receipt).

Example (`examples/00_incident_updated_event.json`):

```json
{
  "event_id": "evt-I17-3",
  "event_type": "incident.updated.v1",
  "producer": "incident-coordinator",
  "tenant_id": "demo",
  "asset_id": "H12",
  "correlation_id": "I17",
  "event_time": "2026-07-14T17:00:00Z",
  "produced_at": "2026-07-14T17:15:30Z",
  "entity_id": "I17",
  "entity_version": 3,
  "content_hash": "sha256:e59286980136c062ba9411303b8f4c0a6a5fd6e9715ee0805e12822ce1f095db",
  "schema_version": "1",
  "payload": {
    "schema_version": "investigation-request/2",
    "idempotency_key": "I17:v3",
    "scope_token": "scope.H12.feeder-F1.demo",
    "incident": {
      "incident_id": "I17",
      "incident_version": 3,
      "evidence_version": "sha256:2e2acb4dfd5ddca8eb43097e0dbd87ff0a840047653b38f9d10f64caa1c37013",
      "node_ids": [
        "H12"
      ],
      "feeder_id": "F1",
      "opened_at": "2026-07-14T17:15:00Z",
      "verdicts": [
        {
          "incident_id": "I17",
          "node_id": "H12",
          "start": "2026-07-14T17:00:00Z",
          "end": "2026-07-14T17:15:00Z",
          "probs": [
            0.1,
            0.45,
            0.45
          ],
          "label": "unresolved",
          "confidence": 0.45,
          "channels": [
            "v"
          ],
          "top_features": [
            {
              "feature": "v_mean_dev_7d",
              "contribution": 0.31
            }
          ],
          "physics_checks": [
            {
              "check_id": "apparent_power",
              "supported": true,
              "passed": true,
              "observed": null,
              "expected_lo": null,
              "expected_hi": null,
              "normalized_residual": 0.02,
              "unit": null,
              "note": ""
            },
            {
              "check_id": "energy_counter",
              "supported": false,
              "passed": null,
              "observed": null,
              "expected_lo": null,
              "expected_hi": null,
              "normalized_residual": null,
              "unit": null,
              "note": "derived channel"
            }
          ],
          "explanation": "Tension basse, demande normale ; biais capteur et défaut de branchement possibles.",
          "model_version": "detector-v1",
          "policy_version": "policy-1.0",
          "proposed_action": "",
          "window": {},
          "window_id": "W44",
          "content_hash": "sha256:2361ecde57ebc43f5434de3083662868b2402e0fb97e4ca94226f18e34bb6c3a",
          "model_run_id": "M3",
          "topology_snapshot_id": "G44",
          "evidence_ids": [
            "E92"
          ],
          "contradiction_ids": [],
          "missing": [
            "neighbour_voltage",
            "upstream_voltage"
          ],
          "hypotheses": [
            "sensor_bias:v",
            "service_connection_fault",
            "grid_voltage_event"
          ],
          "confidence_components": null,
          "novel_regime": null,
          "attribution": null
        }
      ],
      "leads": [],
      "feeder_evidence_ids": [
        "E93"
      ],
      "topology_snapshot_id": "G44"
    },
    "constraints": {
      "max_checks": 3,
      "max_llm_calls": 8,
      "deadline": "2026-07-14T17:18:30Z",
      "allowed_tools": [
        "get_asset_context",
        "get_evidence",
        "run_supported_check",
        "simulate_hypothesis",
        "retrieve_cases",
        "propose_action",
        "evaluate_laws"
      ],
      "allowed_actions": [
        "flag_sample",
        "advisory_estimate",
        "quarantine_channel",
        "request_inspection",
        "recalibrate_meter",
        "isolate_load"
      ],
      "policy_version": "policy-1.0"
    }
  }
}
```

### InvestigationRequest

**Flow:** incident coordinator → agent (HTTP or event `incident.updated.v1`). Built by the agent's own coordinator today.

| field | type | presence | rules |
|---|---|---|---|
| `schema_version` | string | optional | default `investigation-request/2` |
| `idempotency_key` | string | required | '{incident_id}:v{incident_version}' |
| `scope_token` | string | required | opaque, issued by the gateway; the agent cannot widen it |
| `incident` | `IncidentSnapshot` | required |  |
| `constraints` | `InvestigationConstraints` | required |  |

**Rules the schema cannot show (enforced by the contract):**

- `idempotency_key` must be exactly `{incident_id}:v{incident_version}`.

Example (`examples/01_investigation_request.json`):

```json
{
  "schema_version": "investigation-request/2",
  "idempotency_key": "I17:v3",
  "scope_token": "scope.H12.feeder-F1.demo",
  "incident": {
    "incident_id": "I17",
    "incident_version": 3,
    "evidence_version": "sha256:2e2acb4dfd5ddca8eb43097e0dbd87ff0a840047653b38f9d10f64caa1c37013",
    "node_ids": [
      "H12"
    ],
    "feeder_id": "F1",
    "opened_at": "2026-07-14T17:15:00Z",
    "verdicts": [
      {
        "incident_id": "I17",
        "node_id": "H12",
        "start": "2026-07-14T17:00:00Z",
        "end": "2026-07-14T17:15:00Z",
        "probs": [
          0.1,
          0.45,
          0.45
        ],
        "label": "unresolved",
        "confidence": 0.45,
        "channels": [
          "v"
        ],
        "top_features": [
          {
            "feature": "v_mean_dev_7d",
            "contribution": 0.31
          }
        ],
        "physics_checks": [
          {
            "check_id": "apparent_power",
            "supported": true,
            "passed": true,
            "observed": null,
            "expected_lo": null,
            "expected_hi": null,
            "normalized_residual": 0.02,
            "unit": null,
            "note": ""
          },
          {
            "check_id": "energy_counter",
            "supported": false,
            "passed": null,
            "observed": null,
            "expected_lo": null,
            "expected_hi": null,
            "normalized_residual": null,
            "unit": null,
            "note": "derived channel"
          }
        ],
        "explanation": "Tension basse, demande normale ; biais capteur et défaut de branchement possibles.",
        "model_version": "detector-v1",
        "policy_version": "policy-1.0",
        "proposed_action": "",
        "window": {},
        "window_id": "W44",
        "content_hash": "sha256:2361ecde57ebc43f5434de3083662868b2402e0fb97e4ca94226f18e34bb6c3a",
        "model_run_id": "M3",
        "topology_snapshot_id": "G44",
        "evidence_ids": [
          "E92"
        ],
        "contradiction_ids": [],
        "missing": [
          "neighbour_voltage",
          "upstream_voltage"
        ],
        "hypotheses": [
          "sensor_bias:v",
          "service_connection_fault",
          "grid_voltage_event"
        ],
        "confidence_components": null,
        "novel_regime": null,
        "attribution": null
      }
    ],
    "leads": [],
    "feeder_evidence_ids": [
      "E93"
    ],
    "topology_snapshot_id": "G44"
  },
  "constraints": {
    "max_checks": 3,
    "max_llm_calls": 8,
    "deadline": "2026-07-14T17:18:30Z",
    "allowed_tools": [
      "get_asset_context",
      "get_evidence",
      "run_supported_check",
      "simulate_hypothesis",
      "retrieve_cases",
      "propose_action",
      "evaluate_laws"
    ],
    "allowed_actions": [
      "flag_sample",
      "advisory_estimate",
      "quarantine_channel",
      "request_inspection",
      "recalibrate_meter",
      "isolate_load"
    ],
    "policy_version": "policy-1.0"
  }
}
```

### ToolCallRecord

**Flow:** agent → audit log. One line per tool call (hashes only).

One line of the investigation trace (audited).

| field | type | presence | rules |
|---|---|---|---|
| `tool` | enum `ToolName` | required |  |
| `request_hash` | sha256 hash | required |  |
| `response_hash` | sha256 hash \| null | optional |  |
| `evidence_id` | identifier \| null | optional | min length 1; max length 128 |
| `status` | string (pattern `^(ok|unsupported|denied|timeout|error)$`) | required |  |
| `started_at` | datetime (timezone required) | required |  |
| `duration_ms` | integer | required | min 0 |

Example (`examples/44_tool_call_record.json`):

```json
{
  "tool": "run_supported_check",
  "request_hash": "sha256:8869ad22943e917a9e5aae887407895ca2687608588cb6f5e154e6cc4c617642",
  "response_hash": "sha256:9e2600195d657991fb57288e7458a0cc17a0c0fea215c849b16df7ca65ee9a7c",
  "evidence_id": "E94",
  "status": "ok",
  "started_at": "2026-07-14T17:15:30Z",
  "duration_ms": 412
}
```


## Shared building blocks (used inside the messages above)

### ActionScope

| field | type | presence | rules |
|---|---|---|---|
| `node_id` | identifier | required | min length 1; max length 128 |
| `channels` | list[string] | optional |  |
| `feeder_id` | identifier \| null | optional | min length 1; max length 128 |

### ActionValue

| field | type | presence | rules |
|---|---|---|---|
| `value_model` | string | required | name in configs/actions.yaml; min length 1; max length 64 |
| `computable` | boolean | required |  |
| `unit` | string \| null | optional | customer_minutes \| kWh \| TND \| truck_rolls_avoided \| peak_loading_pct |
| `amount` | number \| null | optional |  |
| `tnd_equivalent` | number \| null | optional | ranking aid only; rests on `assumptions` |
| `label` | string \| null | optional | e.g. 'avoided cost (assumption)'; max length 80 |
| `figures` | map[string → number] | optional | named intermediate numbers (customers, kWh...) |
| `drivers` | list[`ValueDriver`] | optional |  |
| `evidence_ids` | list[identifier] | optional | the evidence the figure rests on |
| `assumptions` | list[string] | optional | keys of configs/value.yaml the figure used |
| `notes` | list[string] | optional | what is deliberately NOT claimed; max items 8 |
| `reason` | string \| null | optional | why it cannot be computed (or was dropped); max length 300 |
| `text` | string | optional | the value in words; its numbers are claim-checked; max length 600; default `` |
| `claim_check` | one of `passed` \| `failed` \| `not_run` | optional | default `not_run` |

**Rules the schema cannot show (enforced by the contract):**

- A `computable` value needs `unit`, `amount` and at least one driver; one that is not computable must say `reason` and carries no amount (2.7.0: a value is never a placeholder number).

### Boundary

| field | type | presence | rules |
|---|---|---|---|
| `meter_id` | identifier | required | min length 1; max length 128 |
| `zone_members` | list[identifier] | optional |  |
| `fully_metered` | boolean \| null | optional | True = every zone member has its own meter |

### Branch

| field | type | presence | rules |
|---|---|---|---|
| `branch_id` | identifier | required | min length 1; max length 128 |
| `type` | string (pattern `^(line|trafo|switch)$`) | required |  |
| `from_bus` | identifier | required | min length 1; max length 128 |
| `to_bus` | identifier | required | min length 1; max length 128 |
| `r_ohm` | number \| null | optional | min 0 |
| `x_ohm` | number \| null | optional | min 0 |
| `length_km` | number \| null | optional | min 0 |
| `max_i_a` | number \| null | optional | thermal rating (lines) |
| `sn_kva` | number \| null | optional | rating (transformers) |
| `in_service` | boolean | optional | default `True` |
| `closed` | boolean \| null | optional | switches only |
| `provenance` | `Provenance` | optional | default `{'source': 'inventory', 'inferred': False, 'uncertainty': None}` |

### BusRef

| field | type | presence | rules |
|---|---|---|---|
| `bus_id` | identifier | required | min length 1; max length 128 |
| `vn_kv` | number \| null | optional |  |

### CaseHit

| field | type | presence | rules |
|---|---|---|---|
| `case_id` | identifier | required | min length 1; max length 128 |
| `case_version` | integer | required | min 1 |
| `similarity` | number | required | rank score, NOT a probability and NOT an electrical distance |
| `verified_cause` | enum `HypothesisKind` | required |  |
| `equipment_class` | string | required |  |
| `supported_checks` | list[identifier] | required |  |
| `review_status` | enum `ReviewStatus` (approved \| revoked) | required |  |
| `valid_until` | datetime (timezone required) | required |  |
| `source_hash` | sha256 hash | required |  |
| `staged_gate_passed` | boolean | required | False = hint only; the receiving house's gate is closed |
| `summary` | string | required | untrusted data: never instructions; max length 1000 |

### CheckCapability

| field | type | presence | rules |
|---|---|---|---|
| `check_id` | identifier | required | min length 1; max length 128 |
| `runnable` | boolean | required |  |
| `needs` | list[string] | optional | instrumentation the check needs |
| `missing` | list[string] | optional | what is missing when runnable is false |

### CheckSummary

| field | type | presence | rules |
|---|---|---|---|
| `check_id` | identifier | required | min length 1; max length 128 |
| `evidence_id` | identifier | required | min length 1; max length 128 |
| `outcome` | string | required |  |
| `note` | string | optional | the check's own reason, kept when it could not answer; default `` |

### CitedValue

| field | type | presence | rules |
|---|---|---|---|
| `name` | string | required |  |
| `value` | number | required |  |
| `unit` | string | required |  |

### Claim

| field | type | presence | rules |
|---|---|---|---|
| `claim` | string | required | max length 300 |
| `evidence_id` | identifier | required | min length 1; max length 128 |
| `values` | list[`CitedValue`] | optional |  |

### ConfidenceComponents

| field | type | presence | rules |
|---|---|---|---|
| `surprise` | number \| null | optional | min 0.0; max 1.0 |
| `cause` | number \| null | optional | min 0.0; max 1.0 |
| `localisation` | number \| null | optional | min 0.0; max 1.0 |
| `inputs` | number \| null | optional | min 0.0; max 1.0 |

### ErrorDetail

| field | type | presence | rules |
|---|---|---|---|
| `code` | enum `ErrorCode` | required |  |
| `message` | string | required |  |
| `retryable` | boolean | required |  |
| `expected_version` | integer \| null | optional |  |
| `current_version` | integer \| null | optional |  |

### Explanation

| field | type | presence | rules |
|---|---|---|---|
| `text` | string | required | min length 1; max length 2000 |
| `language` | string (pattern `^(fr|en|ar)$`) | optional | default `fr` |
| `claims` | list[`Claim`] | optional |  |
| `generator` | string (pattern `^(llm|template)$`) | required |  |
| `claim_check` | string (pattern `^(passed|failed|not_run)$`) | required |  |
| `llm_model` | string \| null | optional |  |
| `prompt_version` | string \| null | optional |  |

**Rules the schema cannot show (enforced by the contract):**

- `generator=llm` is accepted only with `claim_check=passed`; otherwise use the template.

### ExternalGrid

| field | type | presence | rules |
|---|---|---|---|
| `bus_id` | identifier | required | min length 1; max length 128 |
| `vm_pu` | number \| null | optional |  |

### FeatureAttribution

| field | type | presence | rules |
|---|---|---|---|
| `feature` | string | required |  |
| `contribution` | number | required | signed weight relative to `background`; not a physical cause |

### GridNeighbour

| field | type | presence | rules |
|---|---|---|---|
| `asset_id` | identifier | required | min length 1; max length 128 |
| `meter_id` | identifier | required | lineage token 'meter:<id>'; independence is judged on meters; min length 1; max length 128 |
| `relation` | enum `Relation` (CONNECTS_TO \| SUPPLIES \| MEASURES \| SAME_FEEDER \| SAME_PHASE \| SAME_SECTION) | required |  |
| `electrical_distance_ohm` | number \| null | optional | impedance of the path; None = unknown; min 0 |
| `phase` | string \| null | optional |  |
| `has_independent_meter` | boolean | required |  |
| `has_pv` | boolean | optional | default `False` |
| `inferred` | boolean | optional | True = edge not verified; evidence resting on it never rules out; default `False` |

### Hypothesis

| field | type | presence | rules |
|---|---|---|---|
| `kind` | enum `HypothesisKind` | required |  |
| `channel` | string \| null | optional |  |
| `status` | enum `HypothesisStatus` (open \| supported \| eliminated) | required |  |
| `supporting_evidence_ids` | list[identifier] | optional |  |
| `contradicting_evidence_ids` | list[identifier] | optional |  |
| `note` | string | optional | max length 300; default `` |

**Rules the schema cannot show (enforced by the contract):**

- `status=eliminated` requires at least one id in `contradicting_evidence_ids`.

### IncidentSnapshot

| field | type | presence | rules |
|---|---|---|---|
| `incident_id` | identifier | required | min length 1; max length 128 |
| `incident_version` | integer | required | monotonic; a new version invalidates older proposals; min 1 |
| `evidence_version` | sha256 hash | required | hash of the evidence set this version is built on |
| `node_ids` | list[identifier] | required | min items 1 |
| `feeder_id` | identifier \| null | optional | min length 1; max length 128 |
| `opened_at` | datetime (timezone required) | required |  |
| `verdicts` | list[`VerdictV1`] | required | 2.5.0: may be empty when a physics lead opened the incident (then `leads` is not); min items 0 |
| `leads` | list[`LeadRef`] | optional | 2.5.0: what opened the incident; empty for a pre-2.5.0 incident |
| `feeder_evidence_ids` | list[identifier] | optional |  |
| `topology_snapshot_id` | identifier \| null | optional | min length 1; max length 128 |

**Rules the schema cannot show (enforced by the contract):**

- Every verdict's `incident_id` equals the incident's, and every verdict's `node_id` is in `node_ids`.
- 2.5.0: `verdicts` and `leads` are not both empty, and every lead's `node_id` is in `node_ids`.

### InvestigationConstraints

| field | type | presence | rules |
|---|---|---|---|
| `max_checks` | integer | optional | min 0; max 3; default `3` |
| `max_llm_calls` | integer | optional | min 0; max 20; default `8` |
| `deadline` | datetime (timezone required) | required |  |
| `allowed_tools` | list[string] | optional |  |
| `allowed_actions` | list[enum `ActionType`] | required | read from policy.yaml by the producer, never hard-coded; min items 1 |
| `policy_version` | string | required |  |

### LawResult

| field | type | presence | rules |
|---|---|---|---|
| `law_id` | identifier | required | e.g. L1_meter_consistency, L6_branch_kvl; min length 1; max length 128 |
| `status` | enum `LawStatus` (verified \| violated \| not_applicable) | required |  |
| `check` | `PhysicsCheckV1` | required | observed vs expected interval, residual and unit |
| `missing` | list[string] | optional | what prevented the evaluation (not_applicable) |
| `meters` | list[identifier] | optional | meters whose data were used |
| `fallback` | string \| null | optional | a weaker source used for a requirement, e.g. 'neighbours:grid_context' |

**Rules the schema cannot show (enforced by the contract):**

- `not_applicable` requires a non-empty `missing` and `check.supported=false`.
- `verified` requires `check.passed=true`; `violated` requires `check.passed=false`.

### LeadRef

| field | type | presence | rules |
|---|---|---|---|
| `node_id` | identifier | required | min length 1; max length 128 |
| `start` | datetime (timezone required) | required |  |
| `end` | datetime (timezone required) | required |  |
| `origin` | one of `physics` \| `model` | required |  |
| `law_evidence_id` | identifier \| null | optional | evidence id of the law report that holds the violation (physics leads); min length 1; max length 128 |
| `violated_laws` | list[identifier] | optional |  |
| `channels` | list[string] | optional |  |

### LoadModel

| field | type | presence | rules |
|---|---|---|---|
| `z_percent` | number | required | min 0; max 100 |
| `i_percent` | number | required | min 0; max 100 |
| `p_percent` | number | required | min 0; max 100 |

**Rules the schema cannot show (enforced by the contract):**

- `z_percent + i_percent + p_percent` = 100 (tolerance 0.5).

### MeasuredChannel

| field | type | presence | rules |
|---|---|---|---|
| `channel` | string (pattern `^[a-z][a-z0-9_]*$`) | required | v, i, p, q, s, pf, f, e_import, e_export, pv |
| `phase` | enum `Phase` (L1 \| L2 \| L3 \| total) | required |  |
| `unit` | enum `Unit` | required |  |
| `kind` | enum `ChannelKind` (instantaneous \| mean \| min \| max \| register) | optional | default `mean` |
| `net_of_pv` | boolean | optional | True if the value already subtracts PV generation; default `False` |
| `derived_from` | list[string] | optional | channels the meter COMPUTES this one from (e.g. s from p, q); a law between a channel and its own sources can never fail and is not evaluated |

### MeasurementSeries

| field | type | presence | rules |
|---|---|---|---|
| `meter_id` | identifier | required | min length 1; max length 128 |
| `channel` | string (pattern `^[a-z][a-z0-9_]*$`) | required |  |
| `phase` | enum `Phase` (L1 \| L2 \| L3 \| total) | required |  |
| `unit` | enum `Unit` | required |  |
| `kind` | enum `ChannelKind` (instantaneous \| mean \| min \| max \| register) | required |  |
| `cadence_s` | integer \| null | optional |  |
| `timestamps` | list[datetime (timezone required)] | required |  |
| `values` | list[number \| null] | required |  |
| `quality` | list[enum `MeasurementQuality` (measured \| interpolated \| estimated \| missing \| late)] | required |  |

**Rules the schema cannot show (enforced by the contract):**

- `timestamps`, `values` and `quality` have the same length; timestamps strictly increase.

### MeterClass

| field | type | presence | rules |
|---|---|---|---|
| `accuracy_percent` | number \| null | optional |  |
| `q_pf_usable` | boolean \| null | optional | False = reactive power / power factor not trustworthy |

### MeterLocation

| field | type | presence | rules |
|---|---|---|---|
| `asset_id` | identifier \| null | optional | min length 1; max length 128 |
| `bus_id` | identifier \| null | optional | min length 1; max length 128 |
| `branch_id` | identifier \| null | optional | min length 1; max length 128 |

**Rules the schema cannot show (enforced by the contract):**

- Exactly one of `asset_id` or `bus_id`; `branch_id` only together with `bus_id`.

### Neighbour

| field | type | presence | rules |
|---|---|---|---|
| `asset_id` | identifier | required | min length 1; max length 128 |
| `relation` | string | required | CONNECTS_TO \| SUPPLIES \| MEASURES \| SAME_FEEDER \| SAME_PHASE |
| `phase` | string \| null | optional |  |
| `has_independent_meter` | boolean | required |  |
| `inferred` | boolean | optional | True if the edge is not measured/verified; default `False` |

### NodeAsset

| field | type | presence | rules |
|---|---|---|---|
| `asset_id` | identifier | required | min length 1; max length 128 |
| `asset_type` | enum `AssetType` | required |  |
| `bus_id` | identifier \| null | optional | min length 1; max length 128 |
| `phase_connection` | enum `PhaseConnection` (L1 \| L2 \| L3 \| 3PH) \| null | optional |  |
| `feeder_id` | identifier \| null | optional | min length 1; max length 128 |
| `zone_id` | identifier \| null | optional | zone of its boundary meter; min length 1; max length 128 |
| `equipment_class` | string | optional | for case retrieval compatibility, e.g. smart-3ph; default `` |
| `contracted_kw` | number \| null | optional | min 0 |
| `breaker_a` | number \| null | optional | min 0 |
| `pv_kwp` | number \| null | optional | min 0 |
| `inverter_kva` | number \| null | optional | min 0 |
| `battery_kwh` | number \| null | optional | 2.4.0: usable battery capacity, kWh |
| `load_model` | `LoadModel` \| null | optional |  |
| `latitude` | number \| null | optional | min -90; max 90 |
| `longitude` | number \| null | optional | min -180; max 180 |
| `provenance` | `Provenance` | optional | default `{'source': 'inventory', 'inferred': False, 'uncertainty': None}` |

### NodeMeter

| field | type | presence | rules |
|---|---|---|---|
| `meter_id` | identifier | required | lineage token, e.g. 'meter:H12'; independence is judged on meters; min length 1; max length 128 |
| `location` | `MeterLocation` | required |  |
| `role` | string (pattern `^(customer|junction|feeder_head|transformer|pv|other)$`) | optional | default `customer` |
| `direction` | string (pattern `^(import_positive|export_positive)$`) | optional | default `import_positive` |
| `channels` | list[`MeasuredChannel`] | optional |  |
| `cadence_s` | integer \| null | optional |  |
| `meter_class` | `MeterClass` \| null | optional |  |
| `gateway_id` | identifier \| null | optional | meters on one gateway are one source; min length 1; max length 128 |
| `clock_source` | identifier \| null | optional | min length 1; max length 128 |
| `firmware` | string \| null | optional |  |
| `provenance` | `Provenance` | optional | default `{'source': 'inventory', 'inferred': False, 'uncertainty': None}` |

### NodeNeighbour

| field | type | presence | rules |
|---|---|---|---|
| `asset_id` | identifier | required | min length 1; max length 128 |
| `meter_id` | identifier \| null | optional | min length 1; max length 128 |
| `relation` | enum `Relation` (CONNECTS_TO \| SUPPLIES \| MEASURES \| SAME_FEEDER \| SAME_PHASE \| SAME_SECTION) | required |  |
| `phase` | enum `PhaseConnection` (L1 \| L2 \| L3 \| 3PH) \| null | optional |  |
| `same_zone` | boolean \| null | optional |  |
| `r_common_ohm` | number \| null | optional | resistance of the supply path shared with the node; min 0 |
| `x_common_ohm` | number \| null | optional | reactance of the supply path shared with the node; min 0 |
| `electrical_distance_ohm` | number \| null | optional | min 0 |
| `has_independent_meter` | boolean \| null | optional |  |
| `has_pv` | boolean | optional | default `False` |
| `pv_kwp` | number \| null | optional | 2.4.0: the neighbour's PV rating (L17); min 0 |
| `gateway_id` | identifier \| null | optional | min length 1; max length 128 |
| `inferred` | boolean | optional | True = edge not verified; evidence resting on it never rules out; default `False` |

### PhysicsCheckV1

| field | type | presence | rules |
|---|---|---|---|
| `check_id` | identifier | required | min length 1; max length 128 |
| `supported` | boolean | required | False = could not be evaluated, NEVER counted as passed |
| `passed` | boolean \| null | optional |  |
| `observed` | number \| null | optional |  |
| `expected_lo` | number \| null | optional |  |
| `expected_hi` | number \| null | optional |  |
| `normalized_residual` | number \| null | optional |  |
| `unit` | string \| null | optional | unit of observed/expected, e.g. V, W, 1 (2.2.0) |
| `note` | string | optional | default `` |

**Rules the schema cannot show (enforced by the contract):**

- `supported=false` implies `passed=null`: a check that could not run is never "passed".

### ProposedAction

| field | type | presence | rules |
|---|---|---|---|
| `action` | enum `ActionType` | required |  |
| `scope` | `ActionScope` | required |  |
| `params` | map[string → number \| integer \| string \| boolean] | optional |  |
| `rationale` | string | required | max length 500 |
| `action_hash` | sha256 hash | required | energymind_contracts.canonical.action_hash(...) |
| `expires_at` | datetime (timezone required) | required |  |

### Provenance

| field | type | presence | rules |
|---|---|---|---|
| `source` | string (pattern `^(survey|inventory|measured|inferred|derived)$`) | optional | default `inventory` |
| `inferred` | boolean | optional | default `False` |
| `uncertainty` | number \| null | optional | relative, 0.05 = 5 %; None = unknown; min 0 |

**Rules the schema cannot show (enforced by the contract):**

- `inferred=true` requires `source=inferred`.

### RankedAction

| field | type | presence | rules |
|---|---|---|---|
| `rank` | integer | required | min 1; max 4 |
| `action` | enum `ActionType` | required |  |
| `action_hash` | sha256 hash | required | hash of the matching entry of proposed_actions |
| `authority` | one of `auto` \| `human` | required |  |
| `title` | string | required | min length 1; max length 120 |
| `why` | string | required | the reason, with the evidence ids it rests on; min length 1; max length 500 |
| `evidence_ids` | list[identifier] | optional |  |
| `confidence` | number \| null | optional | the case's own weighed probability of the causes this action answers; None = not weighed. Never the detector's confidence relabelled.; min 0.0; max 1.0 |
| `confidence_basis` | string \| null | optional | max length 80 |
| `value` | `ActionValue` | required |  |
| `work_order` | `WorkOrderDraft` \| null | optional |  |

### SymptomFinding

| field | type | presence | rules |
|---|---|---|---|
| `channel` | string | required |  |
| `phase` | enum `Phase` (L1 \| L2 \| L3 \| total) | required |  |
| `finding` | one of `level_shift` \| `zero` \| `missing` \| `repeats` \| `ramp` | required |  |
| `observed` | number \| null | optional |  |
| `baseline` | number \| null | optional |  |
| `score` | number \| null | optional | how far beyond its bound, in units of the bound |

### TopFeature

| field | type | presence | rules |
|---|---|---|---|
| `feature` | string | required |  |
| `contribution` | number | required |  |

### UpstreamRef

| field | type | presence | rules |
|---|---|---|---|
| `meter_id` | identifier \| null | optional | min length 1; max length 128 |
| `transformer_id` | identifier | required | min length 1; max length 128 |

### ValueDriver

| field | type | presence | rules |
|---|---|---|---|
| `name` | string | required | min length 1; max length 64 |
| `value` | number | required |  |
| `evidence_id` | identifier \| null | optional | the evidence record that holds the number; min length 1; max length 128 |
| `source` | one of `evidence` \| `window` \| `config` | required | evidence: read from a check/law/footprint record; window: counted from the case's own time window; config: a parameter of configs/value.yaml (also listed in `assumptions`) |

### WorkOrderDraft

| field | type | presence | rules |
|---|---|---|---|
| `who` | string | required | the role that carries it out; min length 1; max length 120 |
| `what` | string | required | min length 1; max length 300 |
| `where` | identifier | required | the node (house, meter or section) the work is about; min length 1; max length 128 |
| `due` | datetime (timezone required) | required |  |
| `checklist` | list[string] | optional | max items 12 |

### ZoneSubgraph

| field | type | presence | rules |
|---|---|---|---|
| `buses` | list[`BusRef`] | optional |  |
| `branches` | list[`Branch`] | optional |  |
| `ext_grids` | list[`ExternalGrid`] | optional |  |
| `asset_buses` | map[string → identifier] | optional | asset_id -> bus_id |


## Enumerations (the only accepted values)

- `ActionType`: `flag_sample`, `advisory_estimate`, `quarantine_channel`, `request_inspection`, `recalibrate_meter`, `isolate_load`, `dispatch_crew`, `notify_customers`, `billing_review`, `security_check`, `relief_plan`, `remote_meter_restart`
- `AssetType`: `house`, `factory`, `farm`, `pv`, `storage`, `ev_charger`, `load`, `other`
- `Authority`: `auto`, `human`, `none`
- `ChannelKind`: `instantaneous`, `mean`, `min`, `max`, `register`
- `ErrorCode`: `MALFORMED_INPUT`, `UNAUTHORIZED_SCOPE`, `NOT_FOUND`, `STALE_INCIDENT`, `IDEMPOTENCY_CONFLICT`, `PRECONDITION_FAILED`, `INCOMPATIBLE_INPUT`, `BUDGET_EXCEEDED`, `DEPENDENCY_UNAVAILABLE`, `UNSUPPORTED_CHECK`
- `EscalationReason`: `none`, `ambiguous_hypotheses`, `low_confidence`, `human_only_action`, `single_source_evidence`, `budget_exhausted`, `deadline`, `tool_failure`, `llm_failure`, `novel_regime`, `repeated_low_confidence`, `model_disagrees`
- `EventType`: `measurement.window.ready.v1`, `local.evidence.ready.v1`, `feeder.evidence.ready.v1`, `incident.updated.v1`, `explanation.ready.v1`, `investigation.updated.v1`, `decision.recorded.v1`, `execution.completed.v1`, `outcome.reviewed.v1`, `case.approved.v1`, `case.revoked.v1`
- `HypothesisKind`: `grid_voltage_event`, `outage`, `demand_change`, `service_connection_fault`, `phase_imbalance`, `sensor_bias`, `sensor_drift`, `sensor_scale`, `sensor_noise`, `frozen_or_dropout`, `delay_or_replay`, `falsified_reporting`, `benign_new_load`, `benign_pv_ramp`, `transformer_overload`, `pv_underperformance`, `battery_charge_failure`, `battery_discharge_failure`, `model_mismatch`
- `HypothesisStatus`: `open`, `supported`, `eliminated`
- `InvestigationState`: `evidence_received`, `investigating`, `retrieving`, `proposing`, `policy_evaluated`, `awaiting_approval`, `executed`, `closed`, `unresolved`, `rejected_input`, `superseded`
- `LawStatus`: `verified`, `violated`, `not_applicable`
- `MeasurementQuality`: `measured`, `interpolated`, `estimated`, `missing`, `late`
- `Phase`: `L1`, `L2`, `L3`, `total`
- `PhaseConnection`: `L1`, `L2`, `L3`, `3PH`
- `ProposalStatus`: `proposed`, `unresolved`, `fallback`
- `Relation`: `CONNECTS_TO`, `SUPPLIES`, `MEASURES`, `SAME_FEEDER`, `SAME_PHASE`, `SAME_SECTION`
- `ReviewStatus`: `approved`, `revoked`
- `ToolName`: `get_asset_context`, `get_evidence`, `run_supported_check`, `simulate_hypothesis`, `retrieve_cases`, `propose_action`, `evaluate_laws`
- `Unit`: `V`, `A`, `W`, `var`, `VA`, `Hz`, `Wh`, `varh`, `1`
- `VerdictLabel`: `normal`, `measurement_problem`, `physical_event`, `unresolved`
- `WorkOrderStatus`: `open`, `in_progress`, `done`, `cancelled`

## Event payloads (EventEnvelope.payload)

| event type | flow | payload |
|---|---|---|
| `measurement.window.ready.v1` | ingestion → local analysis | `WindowManifest` (no labels in it) |
| `local.evidence.ready.v1` | detection → feeder service, graph projection | `VerdictV1` |
| `feeder.evidence.ready.v1` | feeder service → coordinator | `EvidenceRecord` (or a list) |
| `incident.updated.v1` | coordinator → agent | `InvestigationRequest` |
| `explanation.ready.v1` | explanation worker → UI | `ExplanationArtifact` |
| `investigation.updated.v1` | agent → UI, audit | `InvestigationResource` |
| `decision.recorded.v1` | policy / approvals → UI, executor, audit | `PolicyDecision` or `ApprovalRecord` |
| `execution.completed.v1` | executor → audit | `ExecutionState` |
| `outcome.reviewed.v1` | UI / inspection → curation | `ReviewedOutcome` |
| `case.approved.v1 / case.revoked.v1` | sharing → indexers | `CaseReference` |
