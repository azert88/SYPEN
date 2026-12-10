"""HTTP adapters: the agent reaches every teammate service over the contract messages (TEAM_CONTRACTS §2-3).

A stand-in or the teammate's real service answers at the configured URL; swapping one for the other changes the URL
only. Failures become exceptions the tool gateway already turns into typed results: TimeoutError, ConnectionError, or
PortError (the service answered with an ErrorBody).
"""
from __future__ import annotations

import httpx
from pydantic import TypeAdapter

import energymind_contracts as c


class PortError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


class _Http:
    def __init__(self, base_url: str, *, timeout_s: float, client: httpx.Client | None = None,
                 headers: dict | None = None):
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(timeout=timeout_s, headers=headers or {})

    def _call(self, method: str, path: str, **kw):
        try:
            r = self._client.request(method, self.base_url + path, **kw)
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"{method} {path}: timeout") from exc
        except httpx.TransportError as exc:
            raise ConnectionError(f"{method} {path}: {type(exc).__name__}") from exc
        if r.status_code >= 400:
            try:
                body = c.ErrorBody.model_validate(r.json())
                raise PortError(r.status_code, str(body.error.code), body.error.message)
            except (ValueError, TypeError):
                raise PortError(r.status_code, "HTTP_ERROR", r.text[:200]) from None
        return r.json()


class HttpFeederPort(_Http):
    """ContextPort + EvidencePort + CheckPort + SimulationPort + GridPort + EstimatePort (feeder/grid stand-in or C/D)."""

    def get_context(self, req: c.AssetContextRequest) -> c.AssetContext:
        params = {"scope_token": req.scope_token}
        if req.topology_snapshot_id:
            params["topology_snapshot_id"] = req.topology_snapshot_id
        return c.AssetContext.model_validate(self._call("GET", f"/v1/assets/{req.asset_id}/context", params=params))

    def get_evidence(self, req: c.EvidenceRequest) -> list[c.EvidenceRecord]:
        data = self._call("GET", "/v1/evidence", params={"ids": ",".join(req.evidence_ids), "scope_token": req.scope_token})
        return TypeAdapter(list[c.EvidenceRecord]).validate_python(data)

    def run_check(self, req: c.CheckRequest) -> c.CheckResult:
        return c.CheckResult.model_validate(self._call("POST", "/v1/checks", json=req.model_dump(mode="json")))

    def simulate(self, req: c.SimulationRequest) -> c.SimulationResult:
        return c.SimulationResult.model_validate(
            self._call("POST", "/v1/scenarios/evaluate", json=req.model_dump(mode="json")))

    def get_grid(self, asset_id: str, scope_token: str, snapshot: str | None = None) -> c.GridContext:
        params = {"scope_token": scope_token, **({"snapshot": snapshot} if snapshot else {})}
        return c.GridContext.model_validate(self._call("GET", f"/v1/grid/assets/{asset_id}", params=params))

    def get_node_context(self, asset_id: str, scope_token: str, snapshot: str | None = None) -> dict:
        """NodeContext (2.2.0) as RAW JSON: the engine parses it part by part, so one broken part never loses the rest."""
        params = {"scope_token": scope_token, **({"snapshot": snapshot} if snapshot else {})}
        return self._call("GET", f"/v1/nodes/{asset_id}/context", params=params)

    def measurements(self, query: c.MeasurementQuery) -> c.MeasurementBatch:
        return c.MeasurementBatch.model_validate(
            self._call("POST", "/v1/measurements:query", json=query.model_dump(mode="json")))

    def explore(self, asset_id: str, relation: str, depth: int, scope_token: str) -> dict:
        return self._call("GET", f"/v1/nodes/{asset_id}/explore",
                          params={"relation": relation, "depth": depth, "scope_token": scope_token})

    def evaluate_laws(self, req: c.LawRequest) -> c.LawReport:
        return c.LawReport.model_validate(self._call("POST", "/v1/laws/evaluate", json=req.model_dump(mode="json")))

    def estimate(self, req: c.EstimateRequest) -> c.EstimateResult:
        return c.EstimateResult.model_validate(self._call("POST", "/v1/estimates", json=req.model_dump(mode="json")))


class HttpRetrievalPort(_Http):
    def query_cases(self, q: c.CaseQuery) -> c.EvidenceCertificate:
        return c.EvidenceCertificate.model_validate(
            self._call("POST", "/v1/retrieval/evidence", json=q.model_dump(mode="json")))


class HttpCasesPort(_Http):
    """Submits candidate cards to the shared library (curation key)."""

    def submit(self, cand: c.CaseCandidate) -> dict:
        return self._call("POST", "/v1/cases/candidates", json=cand.model_dump(mode="json"))


class HttpPolicyPort(_Http):
    def evaluate(self, req: c.PolicyRequest) -> c.PolicyDecision:
        return c.PolicyDecision.model_validate(self._call("POST", "/v1/policy/evaluate", json=req.model_dump(mode="json")))


class HttpApprovalPort(_Http):
    def get_approval(self, approval_id: str) -> c.ApprovalRecord | None:
        try:
            return c.ApprovalRecord.model_validate(self._call("GET", f"/v1/approvals/{approval_id}"))
        except PortError as exc:
            if exc.status == 404:
                return None
            raise


class HttpExecutionPort(_Http):
    def submit(self, req: c.ExecutionRequest) -> c.ExecutionState:
        return c.ExecutionState.model_validate(self._call("POST", "/v1/executions", json=req.model_dump(mode="json")))

    def status(self, idempotency_key: str) -> c.ExecutionState | None:
        try:
            return c.ExecutionState.model_validate(self._call("GET", f"/v1/executions/{idempotency_key}"))
        except PortError as exc:
            if exc.status == 404:
                return None
            raise
