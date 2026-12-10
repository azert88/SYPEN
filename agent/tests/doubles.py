"""TEST DOUBLES ONLY (never imported by energymind_agent; tests/test_no_scripting.py enforces it): a simulated feeder whose check outcomes follow a known ground-truth cause.

FakeWorld is the stand-in for the team's services until the real adapters exist. The ground truth never leaves it:
the agent only sees check results, exactly as it would from a real service.
"""
from __future__ import annotations

from collections import Counter
from datetime import timedelta

import energymind_contracts as c

from energymind_agent.adapters.policy_file import PolicyFilePort
from energymind_agent.case.catalog import CHECKS
from energymind_agent.infra.clock import Clock

LOCAL_CHECKS = ["frozen_run", "replay_match", "noise_level", "load_context"]
VOLTAGE_EVENTS = {"grid_voltage_event", "outage"}
POWER_FAULTS = {"falsified_reporting", "sensor_scale", "sensor_bias", "sensor_drift", "frozen_or_dropout",
                "delay_or_replay"}  # zero-mean noise cancels in a sum: it does not break the balance


class FakeWorld:
    """ContextPort + EvidencePort + CheckPort + SimulationPort + RetrievalPort for one suspect house."""

    def __init__(self, truth: str, suspect: str = "H12", channels=("v",), neighbours=("H11", "H13"),
                 has_upstream: bool = True, per_phase: bool = False, clock: Clock | None = None,
                 check_latency_s: float = 0.0, feeder_wide: bool = False, evidence: dict | None = None):
        self.truth, self.suspect, self.channels = truth, suspect, tuple(channels)
        self.neighbours, self.has_upstream, self.per_phase = tuple(neighbours), has_upstream, per_phase
        self.clock, self.check_latency_s, self.feeder_wide = clock, check_latency_s, feeder_wide
        self.calls: Counter = Counter()
        self.check_calls: Counter = Counter()
        self.evidence: dict[str, c.EvidenceRecord] = dict(evidence or {})
        self.cases: list[c.CaseHit] = []
        self._by_key: dict[str, c.CheckResult] = {}
        self._seq = 100

    # ---- topology ----
    def supported_checks(self) -> list[str]:
        out = list(LOCAL_CHECKS) + (["phase_balance"] if self.per_phase else [])
        if self.neighbours:
            out += ["neighbour_voltage_consistency", "neighbour_pv_consistency"]
            if self.has_upstream:
                out += ["upstream_voltage_consistency", "feeder_power_balance"]
        return out

    def get_context(self, req: c.AssetContextRequest) -> c.AssetContext:
        self.calls["get_context"] += 1
        return c.AssetContext(
            asset_id=req.asset_id, asset_type="house", feeder_id="F1", phase="L1", meter_class="smart-1ph",
            upstream_meter_id="TR1-M" if self.has_upstream else None,
            neighbours=[c.Neighbour(asset_id=n, relation="SAME_FEEDER", phase="L1", has_independent_meter=True)
                        for n in self.neighbours],
            topology_snapshot_id="G44", supported_checks=self.supported_checks())

    def add_evidence(self, evidence_id: str, *lineage: str) -> None:
        self.evidence[evidence_id] = c.EvidenceRecord(
            evidence_id=evidence_id, kind="model_run", produced_by="detector-v1", source_lineage=list(lineage),
            content_hash="sha256:" + "2" * 64, created_at=self.clock.now() if self.clock else _EPOCH)

    def get_evidence(self, req: c.EvidenceRequest) -> list[c.EvidenceRecord]:
        self.calls["get_evidence"] += 1
        for eid in req.evidence_ids:
            if eid not in self.evidence:
                self.add_evidence(eid, f"meter:{self.suspect}", "window:W44")
        return [self.evidence[e] for e in req.evidence_ids]

    # ---- checks, driven by the ground truth ----
    def _outcome(self, check_id: str) -> tuple[str, float | None]:
        t = self.truth
        if check_id == "neighbour_voltage_consistency":
            return ("neighbours_moved", 207.0) if t in VOLTAGE_EVENTS else ("neighbours_normal", 229.4)
        if check_id == "upstream_voltage_consistency":
            moved = t == "grid_voltage_event" or (t == "outage" and self.feeder_wide)
            return ("upstream_moved", 208.0) if moved else ("upstream_normal", 230.1)
        if check_id == "feeder_power_balance":
            return ("balance_broken", None) if t in POWER_FAULTS else ("balance_ok", None)
        if check_id == "neighbour_pv_consistency":
            return ("pv_ramp_shared", None) if t == "benign_pv_ramp" else ("pv_not_shared", None)
        if check_id == "load_context":
            return ("within_known_pattern", None) if t in {"benign_new_load", "benign_pv_ramp"} \
                else ("outside_known_pattern", None)
        if check_id == "phase_balance":
            return ("phase_unbalanced", None) if t == "phase_imbalance" else ("phase_balanced", None)
        if check_id == "frozen_run":
            return ("frozen_confirmed", None) if t == "frozen_or_dropout" else ("not_frozen", None)
        if check_id == "replay_match":
            return ("replay_confirmed", None) if t == "delay_or_replay" else ("no_replay", None)
        if check_id == "noise_level":
            return ("noise_high", None) if t == "sensor_noise" else ("noise_normal", None)
        raise ValueError(f"unknown check {check_id}")

    def _evaluable(self, check_id: str) -> bool:
        if check_id in ("feeder_power_balance", "upstream_voltage_consistency"):
            return bool(self.neighbours) and self.has_upstream
        if check_id in ("neighbour_voltage_consistency", "neighbour_pv_consistency"):
            return bool(self.neighbours)
        return True

    def run_check(self, req: c.CheckRequest) -> c.CheckResult:
        self.calls["run_check"] += 1
        self.check_calls[req.check_id] += 1
        if req.idempotency_key in self._by_key:
            return self._by_key[req.idempotency_key]
        if self.clock and self.check_latency_s:
            self.clock.advance(self.check_latency_s)
        self._seq += 1
        eid = f"E{self._seq}"
        spec = CHECKS[req.check_id]
        independent = spec.lineage == "independent"
        if not self._evaluable(req.check_id):
            res = c.CheckResult(
                request_check_id=req.check_id, evidence_id=eid, outcome="unsupported",
                check=c.PhysicsCheckV1(check_id=req.check_id, supported=False, note="no instrumentation"),
                source_lineage=[f"meter:{self.suspect}"], duration_ms=1)
        else:
            outcome, observed = self._outcome(req.check_id)
            lineage = [f"meter:{n}" for n in self.neighbours] if independent else [f"meter:{self.suspect}"]
            if independent and self.has_upstream and req.check_id in ("feeder_power_balance", "upstream_voltage_consistency"):
                lineage.append("meter:TR1-M")
            res = c.CheckResult(
                request_check_id=req.check_id, evidence_id=eid, outcome=outcome, discriminates=[],
                check=c.PhysicsCheckV1(check_id=req.check_id, supported=True, passed=True, observed=observed),
                source_lineage=lineage, duration_ms=5)
        self._by_key[req.idempotency_key] = res
        self.evidence[eid] = c.EvidenceRecord(
            evidence_id=eid, kind="feeder_check" if independent else "physics_check", produced_by=req.check_id,
            source_lineage=res.source_lineage, content_hash="sha256:" + "3" * 64,
            created_at=self.clock.now() if self.clock else _EPOCH)
        return res

    def simulate(self, req: c.SimulationRequest) -> c.SimulationResult:
        self.calls["simulate"] += 1
        self._seq += 1
        return c.SimulationResult(evidence_id=f"E{self._seq}", hypothesis=req.hypothesis, fit_residual=0.1,
                                  solver_status="ok", sandbox=True)

    def query_cases(self, q: c.CaseQuery) -> c.EvidenceCertificate:
        self.calls["query_cases"] += 1
        self.last_case_query = q
        now = self.clock.now() if self.clock else _EPOCH
        cert = c.EvidenceCertificate(certificate_id=f"CERT-{q.incident_id}", incident_id=q.incident_id,
                                     incident_version=q.incident_version, hits=list(self.cases),
                                     expires_at=now + timedelta(hours=1))
        return cert.model_copy(update=getattr(self, "cert_extra", {}))


from datetime import datetime, timezone  # noqa: E402

_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


class FaultyPort:
    """Wraps a port and injects a fault on chosen methods: down | garbage | slow | flaky."""

    def __init__(self, inner, mode: str, *, methods: set[str] | None = None, clock=None, slow_s: float = 0.0,
                 fail_times: int = 1):
        self._inner, self._mode, self._methods = inner, mode, methods
        self._clock, self._slow_s, self._fails_left = clock, slow_s, fail_times

    def __getattr__(self, name):
        target = getattr(self._inner, name)
        if not callable(target) or (self._methods is not None and name not in self._methods):
            return target

        def wrapped(*a, **kw):
            if self._mode == "down":
                raise ConnectionError(f"{name}: service down")
            if self._mode == "garbage":
                return {"garbage": True}
            if self._mode == "slow":
                if self._clock:
                    self._clock.advance(self._slow_s)
                return target(*a, **kw)
            if self._mode == "flaky":
                if self._fails_left > 0:
                    self._fails_left -= 1
                    raise ConnectionError(f"{name}: flaky")
                return target(*a, **kw)
            raise ValueError(f"unknown fault mode {self._mode}")
        return wrapped


class LocalPolicyPort(PolicyFilePort):
    """Kept under its old name for the existing tests."""


class FakeApprovals:
    def __init__(self):
        self._records: dict[str, c.ApprovalRecord] = {}

    def put(self, record: c.ApprovalRecord) -> None:
        self._records[record.approval_id] = record

    def get_approval(self, approval_id: str) -> c.ApprovalRecord | None:
        return self._records.get(approval_id)


class ScriptedLLM:
    """LLMPort double: `handler(schema, system, user, purpose)` returns the answer object or raises."""

    def __init__(self, handler):
        self.handler, self.calls = handler, []

    def structured(self, schema_model, system: str, user: str, *, purpose: str, deadline):
        from energymind_agent.llm.client import LLMResult
        self.calls.append(purpose)
        obj = self.handler(schema_model, system, user, purpose)
        return LLMResult(obj=obj, model="scripted-model", prompt_tokens=100, completion_tokens=20, latency_ms=1,
                         prompt_hash=c.sha256_of(system), input_hash=c.sha256_of(user), output_hash=c.sha256_of(repr(obj)))


class FakeGrid:
    """GridPort double: the graph service's answer for the simulated feeder (feeder, section, snapshot, edges)."""

    def __init__(self, *, feeder="FDR-9", section="FDR-9-S1", snapshot="S1", inferred=(), neighbours=("H11", "H13"),
                 sections=None):
        self.feeder, self.section, self.snapshot = feeder, section, snapshot
        self.inferred, self.neighbours, self.sections = set(inferred), tuple(neighbours), dict(sections or {})
        self.calls = 0

    def get_grid(self, asset_id: str, scope_token: str, snapshot: str | None = None) -> c.GridContext:
        self.calls += 1
        return c.GridContext(
            asset_id=asset_id, asset_type="house", feeder_id=self.feeder,
            section_id=self.sections.get(asset_id, self.section), transformer_id="TR-1", meter_ids=[f"meter:{asset_id}"],
            equipment_class="smart-1ph", upstream=c.UpstreamRef(meter_id="meter:TR1-M", transformer_id="TR-1"),
            neighbours=[c.GridNeighbour(asset_id=n, meter_id=f"meter:{n}", relation="SAME_FEEDER",
                                        has_independent_meter=True, inferred=n in self.inferred)
                        for n in self.neighbours if n != asset_id],
            topology_snapshot_id=self.snapshot, snapshot_hash=c.sha256_of({"s": self.snapshot}),
            valid_from=_EPOCH)


class PlannerLLM:
    """Test double for the AGENT's LLM (tests only, never production): on each turn it asks the engine's former rules
    planner (`_n_plan` on a copy of the live state) what it would have done and calls that tool, so the carried safety
    tests keep exercising the same evidence order through the real agent loop. Its draft is not claim-checked text, so
    the published explanation is the template (as it was without an LLM)."""

    def __init__(self, engine_ref, *, proposed_action: str = "quarantine_channel"):
        self.engine_ref, self.proposed_action, self.calls = engine_ref, proposed_action, 0

    def _turn(self, name: str, args: dict):
        import json as _json
        from energymind_agent.harness.groq_client import LLMTurn, ToolCallReq
        self.calls += 1
        return LLMTurn(content=None, reasoning=f"planner double: {name}",
                       tool_calls=[ToolCallReq(id=f"call-{self.calls}", name=name, arguments=_json.dumps(args))],
                       prompt_tokens=10, completion_tokens=5, model="planner-double", latency_ms=0)

    def complete(self, messages, tools, *, tool_choice="auto", priority=1, deadline):
        import copy as _copy
        from energymind_agent.case.inquiry import primary_of
        eng = self.engine_ref()
        st = eng.agent_state()
        offered = [t["function"]["name"] for t in tools]
        v = primary_of(eng._req(st).incident)
        if offered != ["submit_proposal"]:
            if st.get("law_screen") is None and "evaluate_laws" in offered:
                return self._turn("evaluate_laws", {"node_id": v.node_id})
            s = _copy.deepcopy(st)
            s["step"] = "plan"
            eng._n_plan(s)
            if s["step"] == "act":
                if s.get("pending_sim"):
                    return self._turn("simulate_hypothesis", {"hypothesis": s["pending_sim"]["hypothesis"]})
                return self._turn("run_check", {"check_id": s["pending_check"], "node_id": v.node_id})
            if not st.get("retrieval_attempted") and "search_cases" in offered:
                return self._turn("search_cases", {"query": "reviewed cases like this one"})
        return self._turn("submit_proposal", {
            "summary": "Planner double: evidence gathered in the rules order.",
            "explanation": "Planner double draft; the template explanation is published instead.",
            "proposed_action": self.proposed_action})
