"""2.6.0 (design 2026-11-27): a confirming check is an evidence basis; an outcome may come from a simulated inspection
or from a check that confirmed the model's suspect, and the card carries that origin."""
from datetime import datetime, timedelta, timezone

import energymind_contracts as c

T = datetime(2026, 11, 27, 12, tzinfo=timezone.utc)


def test_the_version_moved_on_in_2_7_0():
    assert c.CONTRACT_VERSION == "2.7.0"  # 2.7.0: value-oriented actions (test_contracts_v27)


def test_an_outcome_may_come_from_a_simulated_inspection_or_a_confirming_check():
    for src in ("simulated_inspection", "check_confirmed"):
        o = c.ReviewedOutcome(outcome_id="O-1", incident_id="I-1", incident_version=1, verified_cause="frozen_or_dropout",
                              evidence_ids=["E-1"], reviewer_id="simulated-inspector", source=src, decided_at=T)
        assert o.source == src


def test_a_card_carries_its_origin_reviewed_by_default():
    base = dict(candidate_id="K-1", outcome_id="O-1", equipment_class="smart-3ph", verified_cause="frozen_or_dropout",
                proposed_scope="epoch:2026-Q4/equipment:smart-3ph", expires_at=T + timedelta(days=30))
    assert c.CaseCandidate(**base).origin == "reviewed"
    assert c.CaseCandidate(**base, origin="simulated_inspection").origin == "simulated_inspection"
    ref = c.CaseReference(case_id="C-1", case_version=1, status="approved", verified_cause="frozen_or_dropout",
                          equipment_class="smart-3ph", scope="s", reviewer_id="rev-1", source_hash="sha256:" + "a" * 64,
                          valid_until=T, origin="check_confirmed")
    assert ref.origin == "check_confirmed"


def test_a_weighed_card_and_outcome_are_allowed():
    o = c.ReviewedOutcome(outcome_id="O-1", incident_id="I-1", incident_version=1, verified_cause="frozen_or_dropout",
                          evidence_ids=["E-1"], reviewer_id="agent", source="weighed", decided_at=T)
    assert o.source == "weighed"
    base = dict(candidate_id="K-1", outcome_id="O-1", equipment_class="smart-3ph", verified_cause="frozen_or_dropout",
                proposed_scope="epoch:2026-Q4/equipment:smart-3ph", expires_at=T + timedelta(days=30))
    assert c.CaseCandidate(**base, origin="weighed").origin == "weighed"
