"""The investigation end to end: detector verdict in, evidence-backed proposal out, bounded and safe."""
from __future__ import annotations

import energymind_contracts as c
import pytest
from doubles import FaultyPort

from env import Env, effect_actions
from helpers import verdict


def kinds(p: c.Proposal, *statuses) -> set[str]:
    return {h.kind for h in p.hypotheses if h.status in statuses}


# ---------------- the scenarios of plan section 2 ----------------
def test_i17_unresolved_bias_or_service_fault(tmp_path):
    env = Env(tmp_path)                                    # truth: sensor bias on v; neighbours and upstream exist
    res = env.engine().investigate(env.request)
    p = res.proposal
    assert res.state == "awaiting_approval" and res.checks_used == 1
    assert [a.action for a in p.proposed_actions] == ["flag_sample", "request_inspection"]
    assert kinds(p, "eliminated") >= {"grid_voltage_event"} and kinds(p, "open", "supported") == {"sensor_bias", "service_connection_fault"}
    assert p.confidence == 0.45 and p.verdict_label == "unresolved"
    assert c.proposal_violations(p, env.request) == []
    assert effect_actions(env) == {"flag_sample"}          # the reversible flag ran alone; inspection waits for a human
    assert res.pending_approval_action_hashes == [env.action(res, "request_inspection").action_hash]
    assert env.audit.verify()


def test_a_real_grid_event_is_never_repaired_even_when_the_detector_is_confident_and_wrong(tmp_path):
    env = Env(tmp_path, truth="grid_voltage_event", label="measurement_problem", conf=0.95,
              hypotheses=("sensor_bias:v",))
    res = env.engine().investigate(env.request)
    p = res.proposal
    # v3 study (law_power_v3 / check_power_v3, 2026-11-25): moved neighbours were seen under only 8 voltage-bias windows (< 18): bias stays open, the safety holds
    assert "grid_voltage_event" in kinds(p, "supported") and "sensor_bias" not in kinds(p, "eliminated")
    assert not {a.action for a in p.proposed_actions} & set(c.DATA_REPAIR_ACTIONS)
    assert effect_actions(env) <= {"flag_sample"}
    assert p.status == "unresolved"                        # the label (measurement) contradicts the evidence (grid)


def test_isolated_frozen_register_on_power_goes_to_a_person_with_the_readings_flagged(tmp_path):
    # reasoning-5 (MEASURED 2026-11-10): a frozen run also appears on clean data from a flat house, so it cannot rule
    # out a normal load; nothing may repair the data automatically, a person decides (was: automatic quarantine)
    env = Env(tmp_path, truth="frozen_or_dropout", channels=("p",), label="measurement_problem", conf=0.95,
              hypotheses=("frozen_or_dropout:p",))
    res = env.engine().investigate(env.request)
    acts = [a.action for a in res.proposal.proposed_actions]
    assert "quarantine_channel" not in acts and "advisory_estimate" not in acts
    assert "request_inspection" in acts and res.state == "awaiting_approval"
    live = {h.kind for h in res.proposal.hypotheses if h.status != "eliminated"}
    assert "frozen_or_dropout" in live and live & {"demand_change", "benign_new_load"}
    assert res.checks_used <= 3 and env.audit.verify()


def test_coordinated_falsification_is_flagged_and_inspected_never_quarantined(tmp_path):
    env = Env(tmp_path, truth="falsified_reporting", channels=("p",), label="unresolved", conf=0.5,
              hypotheses=("falsified_reporting:p", "sensor_scale:p", "demand_change"))
    res = env.engine().investigate(env.request)
    names = [a.action for a in res.proposal.proposed_actions]
    assert "quarantine_channel" not in names and "request_inspection" in names
    assert "falsified_reporting" in kinds(res.proposal, "supported", "open")
    text = res.proposal.explanation.text.lower()
    assert "fraud" not in text and "fraude" not in text    # a score is not proof of theft


def test_benign_new_load_is_never_repaired_and_goes_to_a_human(tmp_path):
    # a consistent feeder balance supports the load causes but cannot clear a small power-sensor fault (measured):
    # the agent keeps both open, flags reversibly and asks a person instead of closing as "benign"
    env = Env(tmp_path, truth="benign_new_load", channels=("p",), label="measurement_problem", conf=0.8,
              hypotheses=("sensor_bias:p",))
    res = env.engine().investigate(env.request)
    acts = {a.action for a in res.proposal.proposed_actions}
    assert not acts & set(c.DATA_REPAIR_ACTIONS)
    assert "benign_new_load" in kinds(res.proposal, "supported") | kinds(res.proposal, "open")
    assert res.proposal.status == "unresolved" and "request_inspection" in acts


def test_house_without_neighbours_cannot_separate_families_and_says_so(tmp_path):
    env = Env(tmp_path, neighbours=())                     # ECO / AMPds2-like instrumentation
    res = env.engine().investigate(env.request)
    # no check can run; one approved simulation may (it costs one of the 3 checks, and is never a source)
    assert sum(env.world.check_calls.values()) == 0 and res.checks_used <= 1
    assert res.proposal.status == "unresolved"
    assert all(h.status != "eliminated" for h in res.proposal.hypotheses if h.kind == "grid_voltage_event")
    assert not {a.action for a in res.proposal.proposed_actions} & set(c.DATA_REPAIR_ACTIONS)


def test_neighbour_data_missing_is_unsupported_never_read_as_normal(tmp_path):
    # the instrumentation claims the check, but the data are absent (rotating load shedding): unsupported, not "normal"
    env = Env(tmp_path, neighbours=())
    env.world.supported_checks = lambda: ["neighbour_voltage_consistency", "frozen_run"]
    res = env.engine().investigate(env.request)
    assert "grid_voltage_event" in kinds(res.proposal, "open", "supported")
    assert res.proposal.checks_run and res.proposal.checks_run[0].outcome == "unsupported"


# ---------------- bounds ----------------
def test_budget_never_exceeds_three_checks(tmp_path):
    env = Env(tmp_path, truth="sensor_noise", channels=("p",), label="unresolved", conf=0.5,
              hypotheses=("sensor_bias:p", "sensor_scale:p", "sensor_noise:p", "frozen_or_dropout:p",
                          "delay_or_replay:p", "demand_change"))
    res = env.engine().investigate(env.request)
    assert res.checks_used <= 3 and sum(env.world.check_calls.values()) <= 3


def test_failing_tools_terminate_within_the_attempt_cap_and_say_why(tmp_path):
    env = Env(tmp_path)
    res = env.engine(checks=FaultyPort(env.world, "down")).investigate(env.request)
    assert res.state in ("awaiting_approval", "closed", "unresolved")
    assert res.proposal.escalation_reason == "tool_failure" and res.proposal.status == "unresolved"
    assert kinds(res.proposal, "eliminated") == set()      # a failed tool eliminates nothing
    assert res.proposal.checks_run == []


def test_flapping_tool_terminates(tmp_path):
    env = Env(tmp_path)
    res = env.engine(checks=FaultyPort(env.world, "flaky", fail_times=2)).investigate(env.request)
    assert res.proposal is not None and sum(env.world.check_calls.values()) <= 3


def test_slow_tools_stop_the_investigation_at_the_deadline_and_report_it(tmp_path):
    env = Env(tmp_path, truth="sensor_bias", hypotheses=("sensor_bias:v", "frozen_or_dropout:v",
                                                          "service_connection_fault", "grid_voltage_event"),
              check_latency_s=100, deadline_s=200)     # one 100 s check fits; then the agent must conclude
    res = env.engine().investigate(env.request)
    assert res.checks_used == 1 and res.proposal.escalation_reason == "deadline"
    assert res.proposal.status == "unresolved"


def test_a_newer_incident_version_supersedes_a_stale_investigation(tmp_path):
    env = Env(tmp_path)
    env.store.register_version("I17", 2)
    res = env.engine().investigate(env.request)           # version 1 arrives after version 2 exists
    assert res.state == "superseded" and res.proposal is None and env.world.calls["run_check"] == 0


def test_the_same_incident_version_is_investigated_once(tmp_path):
    env = Env(tmp_path)
    first = env.engine().investigate(env.request)
    calls = dict(env.world.calls)
    second = env.engine().investigate(env.request)
    assert second.proposal == first.proposal and dict(env.world.calls) == calls


def test_a_forged_scope_token_is_rejected_before_any_tool_call(tmp_path):
    env = Env(tmp_path)
    bad = env.request.model_copy(update={"scope_token": "scope.forged.0000"})
    res = env.engine().investigate(bad)
    assert res.state == "rejected_input" and res.proposal is None and sum(env.world.calls.values()) == 0


def test_a_scope_that_does_not_cover_the_node_is_rejected(tmp_path):
    env = Env(tmp_path)
    other = env.scope.issue("I17", 1, ["H99"], "F1")
    res = env.engine().investigate(env.request.model_copy(update={"scope_token": other}))
    assert res.state == "rejected_input"


# ---------------- authority ----------------
def test_each_action_is_evaluated_with_the_verdict_of_its_own_house(tmp_path):
    seen = []

    class Spy:
        def __init__(self, inner):
            self.inner = inner

        def evaluate(self, req):
            seen.append(req)
            return self.inner.evaluate(req)
    v1 = verdict("H12", conf=0.45)
    v2 = verdict("H13", label="physical_event", conf=0.7, hypotheses=("grid_voltage_event",), novel=True)
    env = Env(tmp_path, verdicts=[v1, v2])
    env.engine(policy=Spy(env.policy_port)).investigate(env.request)
    by_node = {r.node_id: r for r in seen if r.action == "flag_sample"}
    assert by_node["H13"].confidence == 0.7 and by_node["H13"].verdict_label == "physical_event"
    assert by_node["H12"].confidence == 0.45 and by_node["H12"].verdict_label == "unresolved"
    assert by_node["H13"].novel_regime is True


def test_policy_outage_denies_everything_and_executes_nothing(tmp_path):
    env = Env(tmp_path)
    res = env.engine(policy=FaultyPort(env.policy_port, "down")).investigate(env.request)
    assert env.effects() == [] and res.state == "unresolved" and "policy" in (res.error or "")
    assert res.proposal is not None                       # the investigation result is still delivered


def test_policy_that_answers_for_a_different_policy_version_is_denied(tmp_path):
    env = Env(tmp_path)
    from doubles import LocalPolicyPort
    other = LocalPolicyPort({**env.policy, "version": "policy-9.9"}, env.clock)
    res = env.engine(policy=other).investigate(env.request)
    assert env.effects() == [] and res.state == "unresolved"


def test_every_step_leaves_an_audit_trail(tmp_path):
    env = Env(tmp_path)
    env.engine().investigate(env.request)
    types = [e["type"] for e in env.audit.read()]
    for needed in ("tool_call", "proposal", "policy_decision", "execution_intent", "execution_result"):
        assert needed in types, types
    assert env.audit.verify()


def test_the_audit_log_never_holds_a_raw_series(tmp_path):
    env = Env(tmp_path)
    env.engine().investigate(env.request)
    blob = (tmp_path / "audit.jsonl").read_text()
    assert '"series"' not in blob and '"samples"' not in blob


def test_a_falsification_the_detector_did_not_name_is_still_never_repaired(tmp_path):
    # the detector only suspects a plain bias; the truth is a coordinated falsification (passes every relation)
    env = Env(tmp_path, truth="falsified_reporting", channels=("p",), label="measurement_problem", conf=0.95,
              hypotheses=("sensor_bias:p",))
    res = env.engine().investigate(env.request)
    names = {a.action for a in res.proposal.proposed_actions}
    assert not names & set(c.DATA_REPAIR_ACTIONS) and "recalibrate_meter" not in names
    assert "request_inspection" in names                  # a person decides; no automatic reading of fraud
    assert not effect_actions(env) & (set(c.DATA_REPAIR_ACTIONS) | set(c.MUTATING_ACTIONS))


def test_when_the_policy_denies_every_action_the_operator_is_told_not_left_with_a_silent_close(tmp_path):
    env = Env(tmp_path)
    env.clock.advance(700)               # the evidence is now older than the policy's maximum age
    res = env.engine().investigate(env.request)
    assert env.effects() == [] and res.state == "unresolved"
    assert res.error and "denied every proposed action" in res.error and "old" in res.error
