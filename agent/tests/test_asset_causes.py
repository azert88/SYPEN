"""Contract 2.4.0 causes in the agent (reasoning-8): transformer overload, PV underperformance, battery charge and
discharge failures. Causes of the customer's equipment are considered only where the node's meter shows that
equipment; the new laws and the symptom screen SUPPORT causes and rule nothing out (ADR-6: not yet studied)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import energymind_contracts as c
from energymind_agent.case.catalog import base_channel
from energymind_agent.case.proposal_builder import select_actions

from env import Env
from test_law_screen import FULL, Ctx, Laws, _law

BATTERY = ["soc", "p_charge", "p_discharge", "grid_available", "backup_demand", "backup_served", "pv"]


def with_battery(ctx: dict) -> dict:
    d = copy.deepcopy(ctx)
    own = next(m for m in d["meters"] if m["location"].get("asset_id") == d["asset"]["asset_id"])
    own["channels"] += [{"channel": ch, "phase": "total", "unit": "W"} for ch in BATTERY]
    d["asset"]["battery_kwh"] = 10.24
    d["asset"]["pv_kwp"] = 5.0
    return d


def run(tmp_path, ctx, results, symptoms=(), channels=(), label="physical_event", conf=0.9, hypotheses=()):
    class L(Laws):
        def evaluate_laws(self, req):
            rep = super().evaluate_laws(req)
            return rep.model_copy(update={"symptoms": [c.SymptomFinding(**s) for s in symptoms]})

    env = Env(tmp_path, label=label, conf=conf, hypotheses=hypotheses, channels=channels)
    eng = env.engine(node_context=Ctx(ctx), laws=L(results))
    res = eng.investigate(env.request)
    assert res.proposal is not None and c.proposal_violations(res.proposal, env.request) == []
    return eng.snapshot(res.investigation_id), res


def kinds(st, status=None):
    return {h["kind"] for h in st["hyps"] if status is None or h["status"] == status}


def test_phase_suffixes_are_the_only_thing_base_channel_strips():
    assert [base_channel(x) for x in ("v_l1", "p", "p_charge", "pv_energy", "backup_served")] == \
        ["v", "p", "p_charge", "pv_energy", "backup_served"]


def test_a_house_without_a_battery_never_gets_a_battery_cause(tmp_path):
    st, _ = run(tmp_path, FULL, [_law("L18_data_completeness", "verified", unit="1")])
    assert not kinds(st) & {"battery_charge_failure", "battery_discharge_failure", "pv_underperformance"}


def test_a_battery_house_considers_its_equipment_and_l15_supports_a_charge_failure(tmp_path):
    st, res = run(tmp_path, with_battery(FULL), [_law("L15_charge_availability", "violated", observed=2.0, lo=0, hi=1,
                                                      unit="1")])
    assert {"battery_charge_failure", "battery_discharge_failure", "pv_underperformance"} <= kinds(st)
    charge = next(h for h in st["hyps"] if h["kind"] == "battery_charge_failure")
    assert charge["status"] == "supported" and "E-L-test" in charge["supporting_evidence_ids"]
    assert not any("E-L-test" in h["contradicting_evidence_ids"] for h in st["hyps"])   # supports only
    actions = {a.action for a in res.proposal.proposed_actions}
    assert not actions & {"quarantine_channel", "advisory_estimate"}                     # asset cause open: no repair


def test_a_reported_transformer_overload_supports_transformer_overload(tmp_path):
    st, _ = run(tmp_path, FULL, [_law("L12_thermal_loading", "violated", observed=1.2, lo=0, hi=1, unit="1",
                                      meters=("meter:J1",))], channels=("p",))
    over = next(h for h in st["hyps"] if h["kind"] == "transformer_overload")
    assert over["status"] == "supported"


def test_a_dead_voltage_symptom_supports_an_outage_and_rules_nothing_out(tmp_path):
    st, _ = run(tmp_path, FULL, [_law("L18_data_completeness", "verified", unit="1")], channels=("v",),
                symptoms=[{"channel": "v", "phase": "L1", "finding": "zero", "observed": 0.0, "baseline": 231.0}])
    outage = next(h for h in st["hyps"] if h["kind"] == "outage")
    assert outage["status"] == "supported" and "E-L-test" in outage["supporting_evidence_ids"]
    assert not any("E-L-test" in h["contradicting_evidence_ids"] for h in st["hyps"])


def test_an_asset_cause_is_handled_like_a_grid_cause_by_the_proposal():
    hyps = [c.Hypothesis(kind="battery_charge_failure", status="supported", supporting_evidence_ids=["E1"])]
    plan = select_actions(label="physical_event", confidence=0.95, hyps=hyps, sources=3, repeat_count=0,
                          novel_regime=False, stop_reason=None,
                          allowed=["flag_sample", "request_inspection", "quarantine_channel", "advisory_estimate"],
                          channels=["p"], policy=_policy())
    assert {a.action for a in plan.actions} == {"flag_sample", "request_inspection"}
    assert plan.escalation_reason == "human_only_action"


def _policy() -> dict:
    from energymind_agent.coordination.policy import load_policy
    return load_policy()


# ---------------------------------------------------------------- review fixes (2026-11-14)
def test_a_voltage_only_verdict_at_a_battery_house_does_not_consider_the_battery(tmp_path):
    st, res = run(tmp_path, with_battery(FULL), [_law("L18_data_completeness", "verified", unit="1")],
                  channels=("v",), label="measurement_problem", hypotheses=("sensor_bias:v",))
    assert not kinds(st) & {"battery_charge_failure", "battery_discharge_failure", "pv_underperformance"}


def test_a_verdict_on_a_battery_channel_keeps_a_measurement_rival():
    from energymind_agent.case.hypotheses import ensure_rival_families
    from energymind_contracts import HYPOTHESIS_FAMILY, kind_of
    for chans in (["soc"], ["pv"]):
        fams = {HYPOTHESIS_FAMILY[kind_of(h)] for h in ensure_rival_families([], chans, per_phase=False)}
        assert {"asset", "measurement"} <= fams, chans


# ---------------------------------------------------------------- measured eliminations (sub-project 4, 2026-11-14)
def test_on_v3_a_verified_l16_or_l17_no_longer_rules_its_equipment_fault_out(tmp_path):
    """The earlier injected study backed both (L17 never verified under 18 shading events, L16 under 24 discharge
    failures). The v3 study (law_power_v3.json, 2026-11-25) evaluated L16 on 7 discharge-failure windows and L17 on no
    shading window: fewer than elimination_min_observations, so both support only (ADR-6, test_check_eliminations)."""
    st, _ = run(tmp_path, with_battery(FULL), [
        _law("L17_pv_neighbours", "verified", observed=0.0, lo=0, hi=0.02, unit="1", meters=("meter:H12", "meter:H11")),
        _law("L16_backup_supply", "verified", observed=0.0, lo=0, hi=1, unit="1")], channels=("p",))
    out = {h["kind"] for h in st["hyps"] if h["status"] == "eliminated"}
    assert not {"pv_underperformance", "battery_discharge_failure", "battery_charge_failure"} & out


def test_when_the_agent_cannot_conclude_the_fallback_keeps_the_houses_equipment_causes_open(tmp_path):
    """Measured 2026-11-22 (results/agent/ml_impact_agent.json): fallbacks kept only the detector's causes, so battery
    and PV failures were not kept open. The fallback now carries the causes the investigation had built."""
    env = Env(tmp_path, label="physical_event", conf=0.9, channels=())    # the teammate's detector names none
    eng = env.engine(node_context=Ctx(with_battery(FULL)), laws=Laws([]), agent=None)
    res = eng.investigate(env.request)
    assert res.proposal.status == "fallback"
    live = {h.kind for h in res.proposal.hypotheses if h.status != "eliminated"}
    assert {"battery_charge_failure", "battery_discharge_failure", "pv_underperformance"} <= live
    assert c.proposal_violations(res.proposal, env.request) == []



def test_when_the_model_runs_out_of_quota_mid_case_the_fallback_still_reports_the_work_done(tmp_path):
    """Seen live 2026-12-09: every key rate-limited after three turns, and the fallback explanation dropped the laws
    and checks the agent had already run. An open case is not an empty one."""
    from doubles import PlannerLLM
    from env import planner_agent
    from energymind_agent.llm.client import LLMUnavailable

    class RunsOut(PlannerLLM):
        def __init__(self, ref, turns):
            super().__init__(ref)
            self.left = turns

        def complete(self, *a, **k):
            if self.left == 0:
                raise LLMUnavailable("rate limited on every key")
            self.left -= 1
            return super().complete(*a, **k)

    env = Env(tmp_path, label="physical_event", conf=0.9, channels=())
    laws = Laws([_law("L7_voltage_sensitivity", "verified", observed=1.2, meters=("meter:H12", "meter:J1"))])
    holder = []
    eng = env.engine(node_context=Ctx(FULL), laws=laws,
                     agent=planner_agent(lambda: holder[0], env.audit, llm=RunsOut(lambda: holder[0], 3)))
    holder.append(eng)
    res = eng.investigate(env.request)
    assert res.proposal.status == "fallback" and laws.calls
    assert "L7_voltage_sensitivity" in res.proposal.explanation.text
    assert any(x.check_id == "law_screen" for x in res.proposal.checks_run)
    assert c.proposal_violations(res.proposal, env.request) == []


def test_a_case_the_watchdog_closes_still_reports_the_work_done_before_the_worker_died(tmp_path):
    """The deadline fallback, like the quota one, keeps the laws already screened in its explanation and checks_run."""
    from energymind_agent.engine import SimulatedCrash
    from test_reliability import CrashOnce

    env = Env(tmp_path, label="physical_event", conf=0.9, channels=())
    laws = Laws([_law("L7_voltage_sensitivity", "verified", observed=1.2, meters=("meter:H12", "meter:J1"))])
    try:
        env.engine(crash=CrashOnce("before:propose"), node_context=Ctx(FULL), laws=laws).investigate(env.request)
    except SimulatedCrash:
        pass                                            # the worker died after its diagnostics, before proposing
    assert laws.calls
    env.clock.advance(3600)
    assert env.engine(node_context=Ctx(FULL), laws=laws).watchdog_tick() == 1
    p = env.engine().resource(env.thread).proposal
    assert p.status == "fallback" and p.escalation_reason == "deadline"
    assert "L7_voltage_sensitivity" in p.explanation.text
    assert any(x.check_id == "law_screen" for x in p.checks_run)
