from __future__ import annotations

from datetime import timedelta

import pytest

import energymind_contracts as c
from energymind_agent.coordination.policy import evaluate_action, load_policy, validate_approval

from helpers import EV_VERSION, NOW, POLICY_PATH

POL = load_policy(POLICY_PATH)


def preq(action, label, conf, src, novel, *, age=30, repeat=0, node="H12", pv=None, consequence="none",
         basis="scored"):
    return c.PolicyRequest(
        request_id="R1", incident_id="I17", incident_version=3, evidence_version=EV_VERSION, proposal_id="P1",
        action=action, action_hash="sha256:" + "a" * 64, node_id=node, channels=["v"], verdict_label=label,
        confidence=conf, independent_evidence_sources=src, novel_regime=novel, repeat_count=repeat,
        evidence_age_s=age, consequence_grade=consequence, expires_at=NOW + timedelta(hours=1), lead_basis=basis)


@pytest.mark.parametrize("action,label,conf,src,novel,expected", [
    ("flag_sample", "unresolved", .45, 1, False, "allow"),
    ("flag_sample", "physical_event", .93, 2, False, "allow"),
    ("advisory_estimate", "measurement_problem", .70, 1, False, "allow"),
    ("advisory_estimate", "measurement_problem", .69, 2, False, "deny"),
    ("quarantine_channel", "measurement_problem", .95, 2, False, "allow"),
    ("quarantine_channel", "measurement_problem", .95, 1, False, "review"),
    ("quarantine_channel", "measurement_problem", .95, 2, True, "review"),
    ("quarantine_channel", "measurement_problem", .95, 2, None, "review"),
    ("quarantine_channel", "measurement_problem", .89, 2, False, "deny"),
    ("quarantine_channel", "physical_event", .95, 2, False, "review"),
    ("request_inspection", "unresolved", .45, 1, False, "review"),       # without auto_dispatch (see conftest)
    ("recalibrate_meter", "measurement_problem", .99, 3, False, "review"),
    ("isolate_load", "physical_event", .99, 3, False, "review"),
])
def test_table_15(action, label, conf, src, novel, expected):
    d = evaluate_action(preq(action, label, conf, src, novel), load_policy(POLICY_PATH), NOW)
    assert d.outcome == expected, d.reason


def test_unknown_action_is_denied_not_raised():
    d = evaluate_action(preq("flag_sample", "unresolved", .5, 1, False), POL, NOW, action_override="disconnect_service")
    assert d.outcome == "deny" and "deny-by-default" in d.reason


def test_unknown_novel_regime_is_never_reassuring():
    assert evaluate_action(preq("quarantine_channel", "measurement_problem", .95, 3, None), POL, NOW).outcome == "review"


def test_stale_evidence_is_denied():
    d = evaluate_action(preq("flag_sample", "unresolved", .5, 1, False, age=901), POL, NOW)
    assert d.outcome == "deny" and "old" in d.reason


def test_under_trust_forces_review():
    d = evaluate_action(preq("advisory_estimate", "measurement_problem", .70, 3, False, repeat=3), POL, NOW)
    assert d.outcome == "review" and "under-trust" in d.reason


def test_decision_is_bound_to_the_request_hash_and_policy_version():
    d = evaluate_action(preq("flag_sample", "unresolved", .5, 1, False), POL, NOW)
    assert d.action_hash == "sha256:" + "a" * 64 and d.policy_version == "policy-1.6" and d.request_id == "R1"


def test_decision_expiry_follows_the_policy_table():
    d = evaluate_action(preq("request_inspection", "unresolved", .5, 1, False), POL, NOW)
    assert d.expires_at == NOW + timedelta(minutes=1440)


def _approval(**over):
    base = dict(approval_id="A1", incident_id="I17", incident_version=3, action_hash="sha256:" + "a" * 64,
                decision="approved", operator_id="op-1", decided_at=NOW, expires_at=NOW + timedelta(hours=2))
    base.update(over)
    return c.ApprovalRecord(**base)


def test_valid_approval_is_accepted():
    ok, why = validate_approval(_approval(), pending_hash="sha256:" + "a" * 64, current_version=3, now=NOW)
    assert ok, why


@pytest.mark.parametrize("over,pending,version,now_delta,fragment", [
    ({"action_hash": "sha256:" + "b" * 64}, "sha256:" + "a" * 64, 3, 0, "hash"),
    ({}, "sha256:" + "a" * 64, 4, 0, "stale"),
    ({}, "sha256:" + "a" * 64, 3, 3 * 3600, "expired"),
    ({"incident_version": 2}, "sha256:" + "a" * 64, 3, 0, "stale"),
    ({"decision": "rejected", "reason": "no"}, "sha256:" + "a" * 64, 3, 0, "not an approval"),
])
def test_invalid_approvals_are_refused(over, pending, version, now_delta, fragment):
    ok, why = validate_approval(_approval(**over), pending_hash=pending, current_version=version,
                                now=NOW + timedelta(seconds=now_delta))
    assert not ok and fragment in why


def test_slow_approval_within_expiry_is_not_refused_for_evidence_age():
    ok, _ = validate_approval(_approval(), pending_hash="sha256:" + "a" * 64, current_version=3,
                              now=NOW + timedelta(hours=1))
    assert ok  # evidence age applies at evaluation time only (plan G30)


# ---- policy-1.3 (2026-11-10): the thermal consequence of a real event (law L12) reaches the policy ----
def test_an_overload_sends_data_repairs_to_a_person():
    pol = load_policy(POLICY_PATH)
    allowed = preq("quarantine_channel", "measurement_problem", .95, 2, False).model_copy(
        update={"consequence_grade": "none"})
    assert evaluate_action(allowed, pol, NOW).outcome == "allow"
    over = allowed.model_copy(update={"consequence_grade": "overload"})
    d = evaluate_action(over, pol, NOW)
    assert d.outcome == "review" and "overload" in d.reason
    flag = preq("flag_sample", "measurement_problem", .95, 2, False).model_copy(update={"consequence_grade": "overload"})
    assert evaluate_action(flag, pol, NOW).outcome == "allow"          # a flag keeps the raw value: still automatic


def test_an_unknown_consequence_is_not_reassuring():
    # review 2026-11-11: like an unknown regime, a supply path whose loading could not be checked (L12 not applicable)
    # may be overloaded: data repairs go to a person; a flag (raw value kept) stays automatic
    pol = load_policy(POLICY_PATH)
    unknown = preq("quarantine_channel", "measurement_problem", .95, 2, False, consequence=None)
    assert unknown.consequence_grade is None
    d = evaluate_action(unknown, pol, NOW)
    assert d.outcome == "review" and "unknown" in d.reason
    assert evaluate_action(preq("flag_sample", "measurement_problem", .95, 2, False), pol, NOW).outcome == "allow"
    off = {**pol, "consequence_unknown_review": False}
    assert evaluate_action(unknown, off, NOW).outcome == "allow"


# ---- policy-1.4 (2026-11-18): a case with no calibrated confidence (physics alone) or no law broken (model alone)
# may only flag automatically; every other action goes to a person ----
@pytest.mark.parametrize("basis", ["physics_unscored", "model_only"])
def test_unscored_or_model_only_cases_allow_only_flag(basis):
    flag = evaluate_action(preq("flag_sample", "measurement_problem", .99, 2, False, basis=basis), POL, NOW)
    assert flag.outcome == "allow"
    for action in ("advisory_estimate", "quarantine_channel"):
        d = evaluate_action(preq(action, "measurement_problem", .99, 2, False, basis=basis), POL, NOW)
        assert d.outcome == "review", (action, d.reason)
        assert "only flagging is automatic" in d.reason and basis in d.reason


def test_scored_case_is_unchanged_by_the_flag_only_rule():
    d = evaluate_action(preq("quarantine_channel", "measurement_problem", .95, 2, False, basis="scored"), POL, NOW)
    assert d.outcome == "allow"


def test_policy_version_is_1_6():
    assert POL["version"] == "policy-1.6"



# policy-1.6 (10 Dec 2026): a visit or an office check opens a cancellable work order and changes no data or asset:
# the agent may open it alone. Repairs, customer notices and asset changes stay with a person.
@pytest.mark.autonomy
@pytest.mark.parametrize("action", ["request_inspection", "security_check", "billing_review"])
def test_the_agent_may_send_a_technician_or_ask_steg_for_a_check_alone(action):
    pol = load_policy(POLICY_PATH)
    for basis in ("scored", "model_only", "physics_unscored"):
        d = evaluate_action(preq(action, "unresolved", .40, 1, None, basis=basis), pol, NOW)
        assert d.outcome == "allow" and d.authority == "auto", (basis, d.reason)
    assert evaluate_action(preq(action, "unresolved", .40, 1, None, age=10_000), pol, NOW).outcome == "deny"


@pytest.mark.autonomy
@pytest.mark.parametrize("action", ["dispatch_crew", "notify_customers", "relief_plan", "remote_meter_restart",
                                    "recalibrate_meter", "isolate_load"])
def test_repairs_notices_and_asset_changes_stay_with_a_person(action):
    assert evaluate_action(preq(action, "physical_event", .99, 3, False), load_policy(POLICY_PATH), NOW).outcome == "review"
