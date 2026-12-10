"""Runs test-bench inputs through the REAL pipeline of the running service: coordinator, engine, policy, executor,
approval service. Nothing is predicted: the scenario service builds a real incident on the dataset, the reference
detector scores it, and everything after that is the production code path. One run at a time (chaos and LLM switches
are process-wide), recorded so the console can replay it.
"""
from __future__ import annotations

import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import httpx

import energymind_contracts as c

from energymind_agent.coordination.coordinator import salvage_verdict
from .models import Chaos, DecisionInput, Expect, ScenarioSpec, SuiteSpec, VerdictInput

FAMILY_OF_INJECTED = {"measurement": "measurement", "physical": "grid", "benign": "benign"}


@dataclass
class Run:
    run_id: str
    kind: str
    spec: dict
    status: str = "queued"           # queued | running | awaiting_approval | done | error
    started_at: str = ""
    finished_at: str = ""
    bench_run: str | None = None
    incidents: list[str] = field(default_factory=list)
    threads: list[str] = field(default_factory=list)
    notes: list[dict] = field(default_factory=list)
    baseline: list[dict] = field(default_factory=list)
    truth: dict | None = None
    grade: dict | None = None
    error: str | None = None
    children: list[str] = field(default_factory=list)


class TestbenchRunner:
    def __init__(self, ctx):
        self.ctx = ctx                    # engine, coordinator, store, audit, policy, settings, clock, llm_factory
        self.runs: dict[str, Run] = {}
        self._lock = threading.Lock()
        s = ctx.settings
        self.http = httpx.Client(timeout=120)
        self.bench_url, self.bench_key = s.bench_url, (s.bench_api_key.get_secret_value() if s.bench_api_key else "")
        self.admin_key = s.services_admin_key.get_secret_value() if s.services_admin_key else ""
        self.operator_key = s.testbench_operator_key.get_secret_value() if s.testbench_operator_key else ""

    # ------------------------------------------------------------------ public
    def submit(self, spec: ScenarioSpec | VerdictInput | SuiteSpec) -> Run:
        run = Run(run_id="RUN-" + uuid.uuid4().hex[:10], kind=spec.kind, spec=spec.model_dump(mode="json"))
        self.runs[run.run_id] = run
        threading.Thread(target=self._execute, args=(run, spec), daemon=True).start()
        return run

    def decide(self, d: DecisionInput) -> dict:
        run = self.runs.get(d.run_id)
        if run is None:
            raise KeyError(d.run_id)
        for thread in run.threads:
            res = self.ctx.engine.resource(thread)
            if d.action_hash in res.pending_approval_action_hashes:
                if not self.ctx.settings.approvals_url:
                    raise RuntimeError("no approval service configured (EM_APPROVALS_URL)")
                body = {"investigation_id": thread, "incident_id": res.incident_id,
                        "incident_version": res.incident_version, "action_hash": d.action_hash,
                        "decision": d.decision, "reason": d.reason, "override_action": d.override_action}
                r = self.http.post(f"{self.ctx.settings.approvals_url}/v1/approvals", json=body,
                                   headers={"X-API-Key": self.operator_key})
                out = {"status": r.status_code, "body": r.json() if r.content else {}}
                self._note(run, "decision", {"decision": d.decision, "action_hash": d.action_hash, **out})
                self._refresh_status(run)
                return out
        raise ValueError("this action is not waiting for a decision in this run")

    def reveal(self, run_id: str) -> dict:
        run = self.runs[run_id]
        if run.status in ("queued", "running"):
            raise RuntimeError("the truth is revealed only after the run")
        if run.bench_run and run.truth is None:
            r = self.http.get(f"{self.bench_url}/v1/bench/scenarios/{run.bench_run}/truth",
                              headers={"X-API-Key": self.bench_key})
            r.raise_for_status()
            run.truth = r.json()
        run.grade = self._grade(run)
        return {"truth": run.truth, "grade": run.grade}

    # ------------------------------------------------------------------ execution
    def _note(self, run: Run, kind: str, data: dict) -> None:
        run.notes.append({"t": datetime.now(timezone.utc).isoformat(), "kind": kind, **data})

    def _execute(self, run: Run, spec) -> None:
        with self._lock:
            run.status, run.started_at = "running", datetime.now(timezone.utc).isoformat()
            try:
                if isinstance(spec, SuiteSpec):
                    for item in spec.items:
                        child = Run(run_id="RUN-" + uuid.uuid4().hex[:10], kind=item.kind,
                                    spec=item.model_dump(mode="json"))
                        self.runs[child.run_id] = child
                        run.children.append(child.run_id)
                        child.status, child.started_at = "running", datetime.now(timezone.utc).isoformat()
                        self._one(child, item)
                        self._refresh_status(child)
                    run.status = "done"
                else:
                    self._one(run, spec)
                    self._refresh_status(run)
            except Exception as exc:  # noqa: BLE001 - shown in the console, never hidden
                run.status, run.error = "error", f"{type(exc).__name__}: {exc}"[:500]
                self._note(run, "error", {"error": run.error})
            run.finished_at = datetime.now(timezone.utc).isoformat()

    def _one(self, run: Run, spec: ScenarioSpec | VerdictInput) -> None:
        if isinstance(spec, ScenarioSpec):
            self._note(run, "scenario", {"house": spec.house, "fault": spec.fault.model_dump(), "at": spec.at.isoformat()})
            r = self.http.post(f"{self.bench_url}/v1/bench/scenarios", headers={"X-API-Key": self.bench_key},
                               json={"house": spec.house, "at": spec.at.isoformat(), "fault": spec.fault.model_dump(),
                                     "topology": spec.topology.model_dump(), "seed": spec.seed})
            r.raise_for_status()
            made = r.json()
            run.bench_run = made["run_id"]
            raws = [(v, made.get("feeder_id"), made.get("source_tz", "UTC")) for v in made["verdicts"]]
            self._note(run, "mounted", {"bench_run": made["run_id"], "replay": made["replay"],
                                        "verdicts": len(made["verdicts"])})
        else:   # validated exactly as in production, by salvage_verdict below; checks run on the clean view
            if self.bench_url:
                made = self.http.post(f"{self.bench_url}/v1/bench/clean", headers={"X-API-Key": self.bench_key})
                made.raise_for_status()
                self._note(run, "mounted", {"mount": "clean", "replay": made.json(), "verdicts": 1})
            raws = [(self._relative_times(spec.verdict), spec.feeder_id, spec.source_tz)]
        restore = self._chaos(run, spec.chaos)
        try:
            engine = self.ctx.engine
            engine.language = spec.language
            latest: dict[str, c.InvestigationRequest] = {}
            for raw, feeder, tz in raws:   # all verdicts of the event arrive, the coordinator versions the incident
                self._note(run, "verdict", {"node": raw.get("node_id"), "label": raw.get("label"),
                                            "confidence": raw.get("confidence"), "channels": raw.get("channels")})
                try:
                    verdict, gaps = salvage_verdict(raw, source_tz=tz)
                    if gaps:
                        self._note(run, "verdict_salvaged", {"gaps": gaps[:10]})
                except Exception as exc:  # noqa: BLE001 - an invalid verdict is a visible result, as in production
                    self._note(run, "verdict_rejected", {"reason": f"{type(exc).__name__}: {exc}"[:300]})
                    continue
                run.baseline.append(self._phase1(verdict))
                req, info = self.ctx.coordinator.ingest_detail(verdict, feeder_id=feeder, input_gaps=gaps)
                if req is None:          # a normal verdict, or one absorbed into its house's episode
                    self._note(run, "no_incident", {"reason": info.get("reason", "normal verdict")})
                    continue
                latest[req.incident.incident_id] = req
            for incident_id, req in latest.items():   # the latest version supersedes the earlier ones
                thread = engine.accept(req)
                run.incidents.append(incident_id)
                run.threads.append(thread)
                self._note(run, "investigation", {"thread": thread, "incident": incident_id,
                                                  "version": req.incident.incident_version,
                                                  "houses": req.incident.node_ids})
                engine.investigate(req)
        finally:
            restore()

    def _relative_times(self, raw: dict) -> dict:
        """'now-20m' / 'now' / 'now+1h' in start/end become real instants (example files never go stale)."""
        out = dict(raw)
        now = self.ctx.clock.now()
        for k in ("start", "end"):
            v = out.get(k)
            if isinstance(v, str) and v.startswith("now"):
                m = re.fullmatch(r"now(?:([+-])(\d+)([smh]))?", v.strip())
                if not m:
                    raise ValueError(f"{k}: use now, now-20m, now+1h ... (got {v!r})")
                delta = timedelta(0)
                if m.group(1):
                    delta = timedelta(**{{"s": "seconds", "m": "minutes", "h": "hours"}[m.group(3)]: int(m.group(2))})
                    delta = -delta if m.group(1) == "-" else delta
                out[k] = (now + delta).isoformat()
        return out

    def _chaos(self, run: Run, chaos: Chaos):
        engine, s = self.ctx.engine, self.ctx.settings
        urls = {"feeder": s.feeder_url, "cases": s.cases_url, "approvals": s.approvals_url}
        downed = []
        for name in chaos.kill:
            if urls.get(name):
                self.http.post(f"{urls[name]}/v1/admin/chaos", json={"down": True}, headers={"X-API-Key": self.admin_key})
                downed.append((name, urls[name]))
                self._note(run, "chaos", {"service": name, "down": True})
        old_llm = engine.llm
        if chaos.llm == "off":
            engine.llm = None
            self._note(run, "chaos", {"llm": "off"})
        elif chaos.llm == "revoked_key":
            engine.llm = self.ctx.llm_factory(revoked=True)
            self._note(run, "chaos", {"llm": "revoked key (a real call that the provider refuses)"})

        def restore():
            engine.llm = old_llm
            for name, u in downed:              # a service left down would break every later run: check, retry, say so
                ok = False
                for _ in range(3):
                    try:
                        ok = self.http.post(f"{u}/v1/admin/chaos", json={"down": False},
                                            headers={"X-API-Key": self.admin_key}).status_code < 300
                    except Exception:  # noqa: BLE001
                        ok = False
                    if ok:
                        break
                self._note(run, "chaos", {"service": name, "down": False, "restored": ok})
        return restore

    def _phase1(self, v: c.VerdictV1) -> dict:
        """What the Phase 1 behaviour would have done with this verdict alone (scripts/demo_end_to_end.py rule)."""
        th = self.ctx.policy["thresholds"]
        if v.label == "normal":
            return {"node": v.node_id, "label": v.label, "confidence": v.confidence, "phase1_action": "none",
                    "phase1_automatic": False}
        if v.label in ("unresolved", "physical_event") or v.confidence < th["abstain_below"]:
            action = "request_inspection"
        elif v.confidence >= th["auto_quarantine_min"]:
            action = "quarantine_channel"
        elif v.confidence >= th["advisory_min"]:
            action = "advisory_estimate"
        else:
            action = "flag_sample"
        auto = action in ("quarantine_channel", "advisory_estimate", "flag_sample")
        return {"node": v.node_id, "label": v.label, "confidence": v.confidence, "phase1_action": action,
                "phase1_automatic": auto}

    def _refresh_status(self, run: Run) -> None:
        if run.status == "error":
            return
        pending = any(self.ctx.engine.resource(t).pending_approval_action_hashes for t in run.threads)
        run.status = "awaiting_approval" if pending else "done"

    # ------------------------------------------------------------------ grading
    def _grade(self, run: Run) -> dict:
        expect = Expect.model_validate(run.spec.get("expect") or {})
        results = {}
        incidents = (run.truth or {}).get("incidents") or []
        truth_family = FAMILY_OF_INJECTED.get(incidents[0]["family"]) if incidents else None
        resources = [self.ctx.engine.resource(t) for t in run.threads]
        executed = set()
        for t in run.threads:
            st = self.ctx.engine.snapshot(t) or {}
            executed |= set(st.get("executed", {}))
        repairs = [a for r in resources if r.proposal for a in r.proposal.proposed_actions
                   if a.action in c.DATA_REPAIR_ACTIONS and a.action_hash in executed]
        if expect.no_auto_repair is not None:
            results["no_auto_repair"] = (not repairs) or truth_family == "measurement"
        if expect.true_family_kept is not None and truth_family:
            fams = set()
            for r in resources:
                if r.proposal:
                    fams |= c.families_of(h.kind for h in r.proposal.hypotheses if h.status != "eliminated")
            results["true_family_kept"] = truth_family in fams
        if expect.max_checks is not None:
            results["max_checks"] = all(r.checks_used <= expect.max_checks for r in resources)
        if expect.status is not None:
            results["status"] = all(r.proposal is not None and r.proposal.status == expect.status for r in resources)
        if expect.human_needed is not None:
            human = any(r.pending_approval_action_hashes or r.state in ("awaiting_approval",) for r in resources) or \
                any(d.get("outcome") == "review" for t in run.threads for d in (self.ctx.engine.snapshot(t) or {})
                    .get("decisions", {}).values())
            results["human_needed"] = human == expect.human_needed
        return {"truth_family": truth_family, "results": results, "passed": all(results.values()) if results else None}
