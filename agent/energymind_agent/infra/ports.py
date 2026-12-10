"""What the agent needs from the rest of the system. Adapters: fake (tests), local (Phase 1 code), http (Phase 2).

One method per port, named distinctly so a single object may serve several ports.
"""
from __future__ import annotations

from typing import Protocol

import energymind_contracts as c


class ContextPort(Protocol):
    def get_context(self, req: c.AssetContextRequest) -> c.AssetContext: ...


class EvidencePort(Protocol):
    def get_evidence(self, req: c.EvidenceRequest) -> list[c.EvidenceRecord]: ...


class CheckPort(Protocol):
    def run_check(self, req: c.CheckRequest) -> c.CheckResult: ...


class SimulationPort(Protocol):
    def simulate(self, req: c.SimulationRequest) -> c.SimulationResult: ...


class RetrievalPort(Protocol):
    def query_cases(self, q: c.CaseQuery) -> c.EvidenceCertificate: ...


class PolicyPort(Protocol):
    def evaluate(self, req: c.PolicyRequest) -> c.PolicyDecision: ...


class ExecutionPort(Protocol):
    def submit(self, req: c.ExecutionRequest) -> c.ExecutionState: ...
    def status(self, idempotency_key: str) -> c.ExecutionState | None: ...


class ApprovalPort(Protocol):
    def get_approval(self, approval_id: str) -> c.ApprovalRecord | None: ...
