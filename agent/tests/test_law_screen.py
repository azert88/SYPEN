"""Law screen (plan 2026-11-10, section 3): one call to the law engine on the node's context, one of the 3 diagnostics.

Law outcomes SUPPORT causes only until the check-power study measures them (ADR-6); a not-applicable law changes
nothing; only a VIOLATED comparison of the node with other meters (L6, L7) adds those meters as corroboration.
"""
from __future__ import annotations

import json
from pathlib import Path

import energymind_contracts as c

from env import Env

EX = Path(__file__).resolve().parents[2] / "contracts" / "examples"
FULL = json.loads((EX / "26_node_context.json").read_text(encoding="utf-8"))


class Ctx:
    def __init__(self, answer):
        self.answer = answer

    def get_node_context(self, asset_id, scope_token, snapshot=None):
        return self.answer


def _law(law, status, observed=0.1, lo=-0.5, hi=0.5, unit="V", meters=("meter:H12",)):
    if status == "not_applicable":
        return c.LawResult(law_id=law, status=status, missing=["something"],
                           check=c.PhysicsCheckV1(check_id=law, supported=False))
    return c.LawResult(law_id=law, status=status, meters=list(meters), check=c.PhysicsCheckV1(
        check_id=law, supported=True, passed=status == "verified", observed=observed, expected_lo=lo,
        expected_hi=hi, unit=unit))


class Laws:
    def __init__(self, results=None, fail=False):
        self.results, self.fail, self.calls = results, fail, 0

    def evaluate_laws(self, req: c.LawRequest) -> c.LawReport:
        self.calls += 1
        if self.fail:
            raise ConnectionError("physics service down")
        return c.LawReport(evidence_id="E-L-test", asset_id=req.asset_id, results=self.results,
                           source_lineage=["meter:H12"], duration_ms=5)


def _run(tmp_path, laws, ctx=FULL, **env_kw):
    env = Env(tmp_path, label="measurement_problem", conf=0.93, hypotheses=("sensor_bias:v",), **env_kw)
    eng = env.engine(node_context=Ctx(ctx), laws=laws)
    res = eng.investigate(env.request)
    assert res.proposal is not None and c.proposal_violations(res.proposal, env.request) == []
    return eng.snapshot(res.investigation_id), res, env


VIOLATED_L7 = [_law("L7_voltage_sensitivity", "violated", observed=6.8, meters=("meter:H12", "meter:J1", "meter:H11")),
               _law("L4_zone_balance_p", "verified", observed=0.002, lo=-0.02, hi=0.02, unit="1",
                    meters=("meter:J1", "meter:H11", "meter:H12", "meter:H13")),
               _law("L10_pv_bounds", "not_applicable")]


def test_the_screen_runs_once_and_costs_one_diagnostic(tmp_path):
    laws = Laws(VIOLATED_L7)
    st, res, _ = _run(tmp_path, laws)
    assert laws.calls == 1 and st["law_screen"]["status"] == "ok"
    assert [x["check_id"] for x in st["checks_run"]][0] == "law_screen"
    assert res.checks_used <= 3 and st["checks_used"] >= 1


def test_a_violated_comparison_with_other_meters_corroborates_and_supports(tmp_path):
    st, _, _ = _run(tmp_path, Laws(VIOLATED_L7))
    lineage = st["evidence"]["E-L-test"]["source_lineage"]
    assert "meter:J1" in lineage and "meter:H11" in lineage
    assert "meter:H13" not in lineage                        # only in a VERIFIED law: corroborates nothing
    bias = next(h for h in st["hyps"] if h["kind"] == "sensor_bias")
    assert "E-L-test" in bias["supporting_evidence_ids"]


def _ruled_out_by_laws(st):
    return {h["kind"] for h in st["hyps"] if "E-L-test" in h["contradicting_evidence_ids"]}


def test_law_outcomes_rule_out_only_what_the_power_study_allows(tmp_path):
    st, _, _ = _run(tmp_path, Laws(VIOLATED_L7))
    out = _ruled_out_by_laws(st)
    # v3 study (law_power_v3 / check_power_v3, 2026-11-25): L7 read 'violated' 8x under real undervoltages, so it no longer rules a grid event out
    assert not out & {"grid_voltage_event", "sensor_bias", "service_connection_fault", "outage", "demand_change"}


def test_on_v3_a_node_consistent_with_its_cable_no_longer_rules_out_bias_or_connection_faults(tmp_path):
    # v3 study (law_power_v3 / check_power_v3, 2026-11-25): L6 verified on 8 bias windows and no connection-fault window (< 18): supports only
    held = [_law("L6_branch_kvl", "verified", observed=-0.9, lo=-2.1, hi=0.1, meters=("meter:H12", "meter:J1"))]
    st, _, _ = _run(tmp_path, Laws(held))
    assert not {"sensor_bias", "service_connection_fault"} & _ruled_out_by_laws(st)
    assert "meter:J1" not in st["evidence"]["E-L-test"]["source_lineage"]     # still not a source for automation


def test_a_law_the_study_never_saw_fire_rules_nothing_out(tmp_path):
    st, _, _ = _run(tmp_path, Laws([_law("L5_zone_balance_q", "violated", unit="1", meters=("meter:J1", "meter:H12")),
                                    _law("L10_pv_bounds", "violated", unit="1")]))
    assert _ruled_out_by_laws(st) == set()


def test_verified_laws_add_no_independent_source(tmp_path):
    only_verified = [_law("L4_zone_balance_p", "verified", unit="1", meters=("meter:J1", "meter:H11", "meter:H13"))]
    st, _, _ = _run(tmp_path, Laws(only_verified))
    assert st["evidence"]["E-L-test"]["source_lineage"][0] == "meter:H12"
    assert not {"meter:J1", "meter:H11", "meter:H13"} & set(st["evidence"]["E-L-test"]["source_lineage"])


def test_the_explanation_carries_the_law_numbers_and_still_passes_the_claim_check(tmp_path):
    _, res, _ = _run(tmp_path, Laws(VIOLATED_L7))
    text = res.proposal.explanation.text
    assert "L7_voltage_sensitivity" in text and "6.8" in text and "L10_pv_bounds" in text
    if res.proposal.explanation.generator == "template":
        assert res.proposal.explanation.claim_check == "passed"


def test_a_law_engine_outage_never_stops_the_investigation(tmp_path):
    laws = Laws(fail=True)
    st, res, _ = _run(tmp_path, laws)
    assert st["law_screen"]["status"] == "error" and res.proposal is not None


def test_nothing_checkable_means_no_call_and_no_diagnostic_spent(tmp_path):
    laws = Laws(VIOLATED_L7)
    st, _, _ = _run(tmp_path, laws, ctx={"asset": {"asset_id": "H12", "asset_type": "house"}})
    assert laws.calls == 0 and st["law_screen"]["status"] == "skipped"
    assert "law_screen" not in [x["check_id"] for x in st["checks_run"]]


def test_the_llm_sees_the_laws_and_must_name_a_violated_one(tmp_path):
    from energymind_agent.llm.explainer import must_mention
    from energymind_agent.llm.packet import build_packet
    env = Env(tmp_path, label="measurement_problem", conf=0.93, hypotheses=("sensor_bias:v",))
    eng = env.engine(node_context=Ctx(FULL), laws=Laws(VIOLATED_L7))
    res = eng.investigate(env.request)
    inq = eng._inquiry(eng.snapshot(res.investigation_id))
    packet = json.loads(build_packet(inq).text)
    assert {x["law"] for x in packet["physical_laws"]} == {"L7_voltage_sensitivity", "L4_zone_balance_p"}
    assert packet["laws_not_checkable"] == ["L10_pv_bounds"] and 6.8 in packet["allowed_numbers"]
    assert "L7_voltage_sensitivity" in must_mention(inq) and "L4_zone_balance_p" not in must_mention(inq)


def test_which_laws_corroborate_is_domain_knowledge_in_reasoning_yaml():
    # batch 2, C3: a knowledge table in code moved to the versioned rules (hash-pinned per investigation)
    from energymind_agent import engine
    from energymind_agent.case.catalog import LAWS
    assert {k for k, s in LAWS.items() if s.corroborates} == {"L6_branch_kvl", "L7_voltage_sensitivity"}
    assert not hasattr(engine.Engine, "_CORROBORATING_LAWS")


def test_a_law_evaluated_through_a_fallback_supports_but_never_rules_out(tmp_path):
    """Found 2026-11-14 on the ML owner's injected data: without a transformer voltage L7 falls back to comparing the
    node with its neighbours, and that form read 'violated' on 106 of 130 real undervoltages, where the full model's
    'violated' rules a grid voltage event out. A fallback result may support a cause, never rule one out."""
    fb = c.LawResult(law_id="L7_voltage_sensitivity", status="violated", meters=["meter:H12", "meter:H11"],
                     fallback="no_impedance", check=c.PhysicsCheckV1(check_id="L7_voltage_sensitivity", supported=True,
                                                                    passed=False, observed=6.8, expected_lo=-1.2,
                                                                    expected_hi=1.2, unit="V"))
    st, _, _ = _run(tmp_path, Laws([fb]))
    assert not _ruled_out_by_laws(st)
    assert any("E-L-test" in h["supporting_evidence_ids"] for h in st["hyps"])
