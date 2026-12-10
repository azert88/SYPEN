"""Data actions take real, reversible effect (Task 10); learning starts only from reviewed outcomes (Task 11)."""
from __future__ import annotations

from datetime import timedelta

import pytest

import energymind_contracts as c
from energymind_agent.coordination.curation import CurationRefused, curate
from energymind_agent.coordination.executor import SandboxExecutor

from doubles import FakeGrid
from env import Env, effect_actions
from helpers import NOW


class Estimates:
    """EstimatePort double that computes a neighbour median from the request window it is given."""

    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def estimate(self, req: c.EstimateRequest) -> c.EstimateResult:
        self.calls.append(req)
        if self.fail:
            raise ConnectionError("estimates down")
        steps = int((req.end - req.start) / timedelta(minutes=15)) or 1
        ts = [req.start + k * timedelta(minutes=15) for k in range(steps)]
        return c.EstimateResult(evidence_id="E-est", asset_id=req.asset_id, channel=f"estimate:{req.channel}",
                                method="neighbour_median", values=[229.0 + k for k in range(steps)], timestamps=ts,
                                uncertainty=0.5, source_lineage=["meter:H11"], expires_at=NOW + timedelta(hours=1))


def advisory_env(tmp_path, *, loading_known=True):
    # measurement cause vs a grid event the neighbours can rule out; confidence 0.8 = the advisory band (0.70-0.90).
    # These tests are about HOW an automatic estimate is executed: they assume the supply path's loading was checked
    # and normal. The fake world has no law engine, so that premise is stated in the policy (policy-1.3 would
    # otherwise send the estimate to a person, as test_an_unknown_loading_sends_the_estimate_to_a_person shows)
    env = Env(tmp_path, truth="sensor_bias", label="measurement_problem", conf=0.8,
              hypotheses=("sensor_bias:v", "grid_voltage_event"))
    if loading_known:
        from doubles import LocalPolicyPort
        env.policy = {**env.policy, "consequence_unknown_review": False}
        env.policy_port = LocalPolicyPort(env.policy, env.clock)
    return env


def test_an_unknown_loading_sends_the_estimate_to_a_person(tmp_path):
    env = advisory_env(tmp_path, loading_known=False)
    res = env.engine().investigate(env.request)
    adv = [a for a in res.proposal.proposed_actions if a.action == "advisory_estimate"]
    assert adv and adv[0].action_hash in res.pending_approval_action_hashes
    assert not [e for e in env.executor.ledger.effects() if e["action"] == "advisory_estimate"]


def test_flag_keeps_the_raw_value_and_is_recorded(tmp_path):
    env = Env(tmp_path, version=3)
    env.engine().investigate(env.request)
    flags = env.executor.ledger.effects(status="active")
    assert flags and flags[0]["action"] == "flag_sample"
    assert flags[0]["window_start"] and flags[0]["window_end"]          # the effect is bound to its window
    states = [env.executor.status(k) for k in env.effects()]
    assert all("raw value kept" in s.detail for s in states)


def test_effects_survive_a_restart(tmp_path):
    env = Env(tmp_path, version=3)
    env.engine().investigate(env.request)
    fresh = SandboxExecutor(env.store, env.clock)                       # a new process over the same store
    assert len(fresh.ledger.effects(status="active")) == 1


def test_quarantine_reverts_on_request_and_on_expiry(tmp_path):
    env = Env(tmp_path, version=3)
    env.engine().investigate(env.request)
    eff = env.executor.ledger.effects(status="active")[0]
    with pytest.raises(ValueError):
        env.executor.ledger.revert(eff["action_hash"], "")
    assert env.executor.ledger.revert(eff["action_hash"], "operator: the reading was right") == 1
    assert env.executor.ledger.effects(status="reverted")[0]["closed_reason"].startswith("operator")
    (tmp_path / "b").mkdir()
    env2 = Env(tmp_path / "b", version=3)
    env2.engine().investigate(env2.request)
    assert env2.executor.ledger.expire(NOW + timedelta(days=2)) == 1


def test_estimate_is_on_a_separate_channel_with_expiry(tmp_path):
    env = advisory_env(tmp_path)
    est = Estimates()
    env.executor = SandboxExecutor(env.store, env.clock, estimates=est, scope=env.scope)
    res = env.engine(execution=env.executor).investigate(env.request)
    assert "advisory_estimate" in {a.action for a in res.proposal.proposed_actions}
    effects = [e for e in env.executor.ledger.effects() if e["action"] == "advisory_estimate"]
    assert effects and effects[0]["detail"]["estimate"][0]["channel"] == "estimate:v"
    assert est.calls and est.calls[0].start < est.calls[0].end


def test_estimate_without_a_service_fails_visibly(tmp_path):
    env = advisory_env(tmp_path)
    env.executor = SandboxExecutor(env.store, env.clock, estimates=Estimates(fail=True), scope=env.scope)
    res = env.engine(execution=env.executor).investigate(env.request)
    adv = [a for a in res.proposal.proposed_actions if a.action == "advisory_estimate"]
    assert adv
    st = env.executor.status(f"{adv[0].action_hash}:v1")
    assert st is not None and st.state == "failed" and "not computed" in st.detail
    assert not [e for e in env.executor.ledger.effects() if e["action"] == "advisory_estimate"]


def test_mutating_action_has_no_effect_and_a_rollback_record(tmp_path):
    env = Env(tmp_path, version=3)
    eng = env.engine()
    res = eng.investigate(env.request)
    h = env.action(res, "request_inspection").action_hash
    over = c.build_action(action="recalibrate_meter", scope=c.ActionScope(node_id="H12", channels=["v"]), params={},
                          rationale="human override", expires_at=NOW + timedelta(hours=2), incident_id="I17",
                          incident_version=3, evidence_version=env.request.incident.evidence_version)
    eng.resume(env.thread, env.resume_request(h, decision="overridden", reason="technician confirmed bias",
                                              override_action=over))
    recs = [e for e in env.executor.ledger.effects() if e["action"] == "recalibrate_meter"]
    assert recs and recs[0]["detail"]["sandbox"] is True and "restore" in recs[0]["detail"]["rollback"]


# ------------------------------------------------------------------ curation
def reviewed(env, res, **kw):
    base = dict(outcome_id="O-1", incident_id=res.incident_id, incident_version=res.incident_version,
                verified_cause="sensor_bias", evidence_ids=res.proposal.evidence_ids[:1], reviewer_id="op-1",
                source="inspection", decided_at=NOW + timedelta(days=1))
    return c.ReviewedOutcome(**{**base, **kw})


def test_card_has_no_identity_or_timestamp(tmp_path):
    env = Env(tmp_path, version=3)
    eng = env.engine(grid=FakeGrid())
    res = eng.investigate(env.request)
    cand = curate(reviewed(env, res), res.proposal, eng.snapshot(env.thread), card_ttl_days=30)
    text = cand.model_dump_json()
    for forbidden in ("H12", "H11", "I17", "op-1", "2026-07-14T"):
        assert forbidden not in text, forbidden
    assert cand.proposed_scope.startswith("epoch:2026-Q3") and cand.signature
    assert cand.expires_at == NOW + timedelta(days=31)


def test_simulated_ground_truth_is_refused_outside_the_benchmark(tmp_path):
    env = Env(tmp_path, version=3)
    eng = env.engine()
    res = eng.investigate(env.request)
    out = reviewed(env, res, source="simulated_ground_truth")
    with pytest.raises(CurationRefused):
        curate(out, res.proposal, eng.snapshot(env.thread), card_ttl_days=30)
    assert curate(out, res.proposal, eng.snapshot(env.thread), card_ttl_days=30, benchmark_mode=True)


def test_an_outcome_for_another_version_is_refused(tmp_path):
    env = Env(tmp_path, version=3)
    eng = env.engine()
    res = eng.investigate(env.request)
    with pytest.raises(CurationRefused):
        curate(reviewed(env, res, incident_version=2), res.proposal, eng.snapshot(env.thread), card_ttl_days=30)


def test_hit_never_changes_a_hypothesis_or_action(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a, b = Env(tmp_path / "a", version=3), Env(tmp_path / "b", version=3)
    b.world.cases = [c.CaseHit(case_id="C1", case_version=1, similarity=0.99, verified_cause="grid_voltage_event",
                               equipment_class="smart-1ph", supported_checks=[], review_status="approved",
                               valid_until=NOW + timedelta(days=1), source_hash=c.sha256_of("C1"),
                               staged_gate_passed=True, summary="a sag, verified")]
    ra, rb = a.engine().investigate(a.request), b.engine().investigate(b.request)
    assert [x.action for x in ra.proposal.proposed_actions] == [x.action for x in rb.proposal.proposed_actions]
    assert [(h.kind, h.status) for h in ra.proposal.hypotheses] == [(h.kind, h.status) for h in rb.proposal.hypotheses]
    assert rb.proposal.retrieved_case_ids == ["C1"]


def _separating(res, cause):
    """Evidence ids that ruled out a rival of the verified cause, from the proposal itself."""
    return {e for h in res.proposal.hypotheses if h.status == "eliminated" and h.kind != cause
            for e in h.contradicting_evidence_ids}


def test_a_card_lists_only_the_checks_that_separated_the_cause(tmp_path):
    # review 2026-11-11: the card listed every supported check that ran, whether it separated anything or not
    env = Env(tmp_path, version=3)
    eng = env.engine(grid=FakeGrid())
    res = eng.investigate(env.request)
    cand = curate(reviewed(env, res), res.proposal, eng.snapshot(env.thread), card_ttl_days=30)
    ids = _separating(res, "sensor_bias")
    expected = {x.check_id for x in res.proposal.checks_run if x.evidence_id in ids}
    assert set(cand.supported_checks) == expected
    ran = {x.check_id for x in res.proposal.checks_run}
    assert ran - expected == ran - set(cand.supported_checks)          # a check that separated nothing is left out


def test_a_card_names_the_law_that_separated_the_cause(tmp_path):
    from test_law_screen import VIOLATED_L7, Laws, _run
    st, res, env = _run(tmp_path, Laws(VIOLATED_L7))
    cand = curate(reviewed(env, res), res.proposal, st, card_ttl_days=30)
    # v3 study (law_power_v3 / check_power_v3, 2026-11-25): a violated L7 no longer rules the grid event out (seen 8x under real undervoltages): no law separated it
    assert "L7_voltage_sensitivity" not in cand.supported_checks
    assert "L4_zone_balance_p" not in cand.supported_checks            # verified, ruled nothing out on a voltage fault


def test_a_simulated_inspection_makes_a_marked_candidate(tmp_path):
    env = Env(tmp_path, version=3)
    eng = env.engine()
    res = eng.investigate(env.request)
    cand = curate(reviewed(env, res, source="simulated_inspection", reviewer_id="simulated-inspector"), res.proposal,
                  eng.snapshot(env.thread), card_ttl_days=30)
    assert cand.origin == "simulated_inspection"


def test_a_check_confirmed_case_makes_a_marked_candidate(tmp_path):
    env = Env(tmp_path, version=3)
    eng = env.engine()
    res = eng.investigate(env.request)
    cand = curate(reviewed(env, res, source="check_confirmed", reviewer_id="agent"), res.proposal,
                  eng.snapshot(env.thread), card_ttl_days=30)
    assert cand.origin == "check_confirmed"
    assert curate(reviewed(env, res), res.proposal, eng.snapshot(env.thread), card_ttl_days=30).origin == "reviewed"
