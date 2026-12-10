"""The vault: approval by role, k-anonymity, no identity on a card, verified reads, quarantine, alerts, revoke."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from energymind_knowledge.cardvault import MemoryKeys, Outcome, lint_body
from energymind_knowledge.sealed_index import SealedIndex
from energymind_knowledge.vault import APPROVER_ROLES, CARD_KEYS, Refused, Vault, validate_card
from energymind_knowledge.vaultstore import MemoryVaultStore

NOW = datetime(2026, 12, 8, 9, 30, tzinfo=timezone.utc)
VERDICT = {"label_measurement": 1.0, "label_physical": 0.0, "confidence_bucket": 2.0, "duration_bucket": 1.0,
           "channel_v": 1.0, "channel_power": 0.0}
SIG = {**VERDICT, "res_neighbour": 3.4, "out_neighbour": 1.0}
HOUSES = [("H1", VERDICT), ("H2", VERDICT), ("H3", VERDICT)]


def candidate(cid="K-aaaa", sig=None, **kw):
    return {"candidate_id": cid, "outcome_id": "O-1", "equipment_class": "meter_1ph", "verified_cause": "sensor_bias:v",
            "supported_checks": ["neighbour_voltage_consistency"], "proposed_scope": "epoch:2026-Q4/equipment:meter_1ph",
            "expires_at": "2027-06-01T00:00:00Z", "origin": "reviewed", "signature": dict(sig or SIG), **kw}


def make(catalogue=HOUSES, k=3):
    alerts = []
    v = Vault(MemoryVaultStore(), MemoryKeys(), k=k, now=lambda: NOW, index=SealedIndex(location=":memory:", now=lambda: NOW),
              catalogue=lambda: catalogue, on_alert=alerts.append)
    return v, alerts


def sealed_card(v, cid="K-aaaa", sig=None, role="client", **kw):
    v.register_candidate(candidate(cid, sig))
    v.approve(cid, role)
    return v.publish(cid, role, **kw)["card_id"]


Q = {"equipment_class": "meter_1ph", "top_k": 3}


# ---------------------------------------------------------------- who may approve
@pytest.mark.parametrize("role", ["client", "operator"])
def test_a_client_or_an_operator_approval_seals_a_card(role):
    v, _ = make()
    cid = sealed_card(v, role=role)
    entry = [r["body"] for r in v.store.ledger_rows() if r["body"]["event"] == "publish"][0]
    assert entry["approved_by_role"] == role and entry["card_id"] == cid


@pytest.mark.parametrize("role", ["detector", "viewer", "approvals", "inspector", "tech_manager", "ops", "", "agent"])
def test_nobody_else_can_turn_a_candidate_into_a_card(role):
    v, _ = make()
    v.register_candidate(candidate())
    with pytest.raises(Refused) as e:
        v.approve("K-aaaa", role)
    assert e.value.code == "role" and v.store.card_list() == []
    assert v.store.candidate_get("K-aaaa")["status"] == "pending"
    assert set(APPROVER_ROLES) == {"client", "operator"}


def test_the_approver_is_on_the_ledger_never_on_the_card():
    v, _ = make()
    cid = sealed_card(v, role="operator")
    r = v.read(cid, "tunis-feeder")
    assert r.outcome is Outcome.OK and "approved" not in json.dumps(r.card) and "operator" not in json.dumps(r.card)
    assert "operator" in json.dumps(v.store.ledger_rows())


def test_publishing_twice_makes_one_card():
    v, _ = make()
    first = sealed_card(v)
    assert v.publish("K-aaaa", "operator")["card_id"] == first and len(v.store.card_list()) == 1


# ---------------------------------------------------------------- approve, then publish (two decisions)
def test_an_approval_alone_shares_nothing():
    v, _ = make()
    v.register_candidate(candidate())
    assert v.approve("K-aaaa", "operator")["status"] == "approved"
    assert v.store.card_list() == [] and not [r for r in v.store.ledger_rows() if r["body"]["event"] == "publish"]
    assert v.summary()["counts"]["approved"] == 1


def test_a_card_is_published_only_after_an_approval():
    v, _ = make()
    v.register_candidate(candidate())
    with pytest.raises(Refused) as e:
        v.publish("K-aaaa", "operator")
    assert e.value.code == "state" and v.store.card_list() == []


def test_publishing_an_approved_candidate_seals_it_and_marks_it_published():
    v, _ = make()
    cid = sealed_card(v, role="operator")
    assert v.store.candidate_get("K-aaaa")["status"] == "published"
    assert v.summary()["counts"]["sealed"] == 1 and v.summary()["counts"]["approved"] == 0
    assert v.read(cid, "tunis-feeder").outcome is Outcome.OK


@pytest.mark.parametrize("role", ["tech_manager", "ops", "agent"])
def test_nobody_else_can_publish(role):
    v, _ = make()
    v.register_candidate(candidate())
    v.approve("K-aaaa", "operator")
    with pytest.raises(Refused) as e:
        v.publish("K-aaaa", role)
    assert e.value.code == "role" and v.store.card_list() == []


# ---------------------------------------------------------------- minimum data
def test_the_card_carries_no_identity_and_only_the_reduced_fields():
    v, _ = make()
    r = v.read(sealed_card(v), "tunis-feeder")
    assert set(r.card) == CARD_KEYS
    text = json.dumps(r.card)
    for word in ("house", "operator", "reviewer", "feeder", "node", "O-1", "decided", "T09:", "2026-12-08"):
        assert word not in text
    assert r.card["valid_until"] == "2027-06-01" and r.card["scope"].startswith("epoch:2026-Q4/")


@pytest.mark.parametrize("extra", [{"house_id": "H12"}, {"operator_id": "op-1"}, {"decided_at": "2026-12-08T09:30:00Z"},
                                   {"series": [1, 2, 3]}, {"node_id": "H1"}, {"anything": 1}])
def test_a_card_with_an_identity_or_raw_field_is_refused(extra):
    v, _ = make()
    v.register_candidate(candidate())
    good = v.read(sealed_card(v, "K-bbbb"), "tunis-feeder").card
    with pytest.raises(Refused) as e:
        validate_card({**good, **extra})
    assert e.value.code == "identity"


def test_a_precise_timestamp_or_a_date_scope_is_refused():
    v, _ = make()
    good = v.read(sealed_card(v), "tunis-feeder").card
    for bad in ({"valid_until": "2027-06-01T10:00:00Z"}, {"scope": "2026-12-08/equipment:meter_1ph"},
                {"signature": {"house_h1": 1.0}}):
        with pytest.raises(Refused):
            validate_card({**good, **bad})


def test_the_index_holds_no_cause_text_only_ids_and_filters():
    v, _ = make()
    cid = sealed_card(v)
    (payload,) = v.index.payloads()
    assert set(payload) == {"card_id", "status", "equipment_class", "valid_until_ts"} and payload["card_id"] == cid
    assert "sensor_bias" not in json.dumps(payload)


# ---------------------------------------------------------------- k-anonymity
def test_a_card_that_fewer_than_k_houses_could_match_is_refused_with_the_reason():
    v, _ = make(catalogue=HOUSES[:2])
    v.register_candidate(candidate())
    v.approve("K-aaaa", "client")
    with pytest.raises(Refused) as e:
        v.publish("K-aaaa", "client")
    assert e.value.code == "kanon" and "at most 2" in str(e.value) and "3 are needed" in str(e.value)
    assert v.store.candidate_get("K-aaaa")["status"] == "refused" and v.store.card_list() == []


def test_the_same_house_counted_twice_is_still_one():
    v, _ = make(catalogue=[("H1", VERDICT)] * 5)
    v.register_candidate(candidate())
    v.approve("K-aaaa", "client")
    with pytest.raises(Refused):
        v.publish("K-aaaa", "client")


def test_the_signature_is_coarsened_only_as_far_as_k_needs():
    near = [("H1", {**SIG, "res_neighbour": 3.3}), ("H2", {**SIG, "res_neighbour": 3.2}), ("H3", {**SIG, "res_neighbour": 3.1})]
    v, _ = make(catalogue=near)
    card = v.read(sealed_card(v), "tunis-feeder").card
    assert card["k"] == 3 and card["generalisation"] == 1            # whole units: 3.4, 3.3, 3.2 and 3.1 all read 3
    assert card["signature"]["res_neighbour"] == 3.0
    v2, _ = make()                                                  # only verdict-level houses: everything else is dropped
    card2 = v2.read(sealed_card(v2), "tunis-feeder").card
    assert card2["generalisation"] == 4 and set(card2["signature"]) == set(VERDICT)


# ---------------------------------------------------------------- reading
def test_search_opens_each_card_for_this_site_and_logs_the_read():
    v, alerts = make()
    cid = sealed_card(v)
    got = v.retrieve(SIG, **Q)
    assert [r.card_id for r in got.cards] == [cid] and not got.quarantined and not alerts
    meta = got.cards[0].integrity
    assert meta["status"] == "verified" and meta["sealed_by"] == "tunis-feeder" and meta["k"] == 3
    assert meta["expires"] == "2027-06-01" and meta["fingerprint"] == v.keys.public("tunis-feeder").fingerprint
    assert [r["body"]["event"] for r in v.store.ledger_rows()] == ["publish", "read"]


def test_a_peer_reads_the_card_through_the_same_door():
    v, _ = make()
    cid = sealed_card(v)
    assert v.read(cid, "sfax-factory").outcome is Outcome.OK
    assert v.read(cid, "sfax-factory").card["verified_cause"] == "sensor_bias:v"


def test_a_tampered_card_is_quarantined_alerted_and_never_returned():
    v, alerts = make()
    cid = sealed_card(v)
    out = v.demo_tamper_card(cid)
    assert out["outcome"] == "TAMPERED" and out["alert"]["kind"] == "integrity" and out["alert"]["severity"] == "critical"
    got = v.retrieve(SIG, **Q)
    assert got.cards == []                                           # not returned, not even to look at
    assert v.store.card_get(cid)["status"] == "quarantined"
    assert v.alerts()[0]["card_id"] == cid and alerts
    assert "tamper_detected" in [r["body"]["event"] for r in v.store.ledger_rows()]
    with pytest.raises(Refused):
        v.read(cid, "tunis-feeder")


def test_an_unauthorized_read_is_denied_logged_and_alerted():
    v, _ = make()
    cid = sealed_card(v, recipients=["sfax-factory"])               # not djerba, not tunis-2 (this site is always in)
    r = v.demo_unauthorized_read(cid, "djerba-microgrid")
    assert r["outcome"] == "UNAUTHORIZED" and r["alert"]["kind"] == "unauthorized_access"
    assert r["alert"]["reader_site"] == "djerba-microgrid" and r["alert"]["card_id"] == cid
    assert v.store.card_get(cid)["status"] == "sealed"               # a stranger's attempt does not damage the card
    ev = [r["body"] for r in v.store.ledger_rows() if r["body"]["event"] == "denied"]
    assert ev and ev[0]["site"] == "djerba-microgrid" and "verified_cause" not in json.dumps(ev)
    assert v.read(cid, "sfax-factory").outcome is Outcome.OK        # recipients are unaffected


def test_an_unregistered_site_gets_its_own_keys_and_is_still_refused():
    v, _ = make()
    cid = sealed_card(v)
    assert v.demo_unauthorized_read(cid, "intruder")["outcome"] == "UNAUTHORIZED"


def test_the_demo_will_not_fake_an_unauthorized_read_for_a_recipient():
    v, _ = make()
    cid = sealed_card(v)
    with pytest.raises(Refused):
        v.demo_unauthorized_read(cid, "sfax-factory")


def test_a_tampered_ledger_stops_reads_and_alerts():
    v, alerts = make()
    cid = sealed_card(v)
    out = v.demo_tamper_ledger(0)
    assert out["ok"] is False and out["first_broken"] == 0
    assert v.alerts()[0]["kind"] == "integrity" and v.alerts()[0]["outcome"] == "LEDGER_BROKEN"
    got = v.retrieve(SIG, **Q)
    assert got.cards == [] and [r.outcome for r in got.quarantined] == [Outcome.LEDGER_BROKEN]
    assert v.check_ledger(record=False)["first_broken"] == 0


def test_a_ledger_edit_deletion_or_reorder_breaks_the_chain():
    for mutate in (lambda rows: rows[1]["body"].update(site="x"), lambda rows: rows.pop(0), lambda rows: rows.reverse()):
        v, _ = make()
        cid = sealed_card(v)
        v.read(cid, "sfax-factory")
        mutate(v.store.raw_ledger())
        assert v.check_ledger(record=False)["ok"] is False
        assert v.read(cid, "sfax-factory").outcome is Outcome.LEDGER_BROKEN


def test_deleting_the_last_rows_is_caught_by_the_anchored_head():
    v, _ = make()
    heads = []
    v.anchor, v.last_anchor = heads.append, lambda: heads[-1] if heads else None
    cid = sealed_card(v)
    v.read(cid, "sfax-factory")
    assert v.check_ledger(record=False)["ok"] is True and heads[-1]["index"] == 1
    v.store.raw_ledger().pop()                       # the chain alone still verifies: only the head notices
    out = v.check_ledger(record=False)
    assert out["ok"] is False and out["first_broken"] == 1


def test_the_same_open_alert_is_counted_not_duplicated():
    v, _ = make()
    cid = sealed_card(v, recipients=["sfax-factory"])
    for _ in range(3):
        v.demo_unauthorized_read(cid, "djerba-microgrid")
    (a,) = v.alerts()
    assert a["count"] == 3
    v.ack(a["id"], "tech_manager")
    v.demo_unauthorized_read(cid, "djerba-microgrid")
    assert len(v.alerts()) == 2 and len(v.alerts(open_only=True)) == 1


# ---------------------------------------------------------------- revoke
def test_revoking_needs_a_reason_and_blocks_retrieval_first():
    v, _ = make()
    cid = sealed_card(v)
    with pytest.raises(Refused):
        v.revoke(cid, "operator", "  ")
    assert v.retrieve(SIG, **Q).cards                                  # still retrievable: nothing was revoked
    v.revoke(cid, "operator", "wrong cause")
    assert v.index.search(SIG, equipment_class="meter_1ph", k=3) == []
    assert v.retrieve(SIG, **Q).cards == [] and v.store.card_get(cid)["status"] == "revoked"
    ev = [r["body"] for r in v.store.ledger_rows() if r["body"]["event"] == "revoke"]
    assert ev[0]["actor_role"] == "operator" and ev[0]["reason"] == "wrong cause"


# ---------------------------------------------------------------- the ledger carries no data, the summary tells the lifecycle
def test_every_ledger_body_passes_the_privacy_lint():
    v, _ = make()
    cid = sealed_card(v)
    v.retrieve(SIG, **Q)
    v.demo_unauthorized_read(cid, "intruder")
    v.demo_tamper_card(cid)
    v.revoke(cid, "ops", "cleanup")
    rows = v.store.ledger_rows()
    assert len(rows) >= 5
    for r in rows:
        lint_body(r["body"])
        assert "verified_cause" not in json.dumps(r["body"]) and "signature" not in r["body"]


def test_the_summary_follows_a_card_from_pending_to_revoked():
    v, _ = make()
    v.register_candidate(candidate("K-aaaa"))
    assert v.summary()["cards"][0]["stage"] == "pending" and v.summary()["counts"]["pending"] == 1
    assert v.approve("K-aaaa", "client")["status"] == "approved" and v.summary()["cards"][0]["stage"] == "approved"
    cid = v.publish("K-aaaa", "client")["card_id"]
    s = v.summary()["cards"][0]
    assert s["stage"] == "sealed" and s["approved_by_role"] == "client" and s["card_id"] == cid
    assert "sfax-factory" in s["recipients"] and s["fingerprint"] and s["k"] == 3
    assert s["verified_cause"] == "sensor_bias:v" and s["supported_checks"] == ["neighbour_voltage_consistency"]
    assert s["content_hash"].startswith("sha256:")                     # this site's console shows its own card's face
    v.retrieve(SIG, **Q)
    assert v.summary()["cards"][0]["stage"] == "retrieved" and v.summary()["cards"][0]["retrieved_count"] == 1
    v.revoke(cid, "client", "duplicate")
    s = v.summary()
    assert s["cards"][0]["stage"] == "revoked" and s["counts"]["revoked"] == 1
    assert {p["site"] for p in s["peers"]} == {"tunis-feeder", "sfax-factory", "djerba-microgrid", "tunis-2"}


def test_a_scan_reports_the_integrity_of_every_stored_card_and_can_record():
    v, _ = make()
    a = sealed_card(v, "K-aaaa")
    b = sealed_card(v, "K-bbbb", sig={**SIG, "res_neighbour": 5.0})
    assert {x["card_id"]: x["integrity"] for x in v.scan()} == {a: "verified", b: "verified"}
    raw = v.store.raw_cards()[b]["sealed"]
    raw["signature"] = raw["signature"][:-2] + ("AA" if not raw["signature"].endswith("AA") else "BB")
    assert {x["card_id"]: x["integrity"] for x in v.scan()}[b] == "tampered" and v.alerts() == []
    v.scan(record=True)
    assert len(v.alerts()) == 1 and v.store.card_get(b)["status"] == "quarantined"


# ---------------------------------------------------------------- another key set: an alert, never a quarantine
def test_another_checkouts_keys_raise_a_key_mismatch_alert_and_quarantine_nothing():
    v, alerts = make()
    cid = sealed_card(v)
    original = v.keys
    v.keys = MemoryKeys()                                            # the stack was started from a second worktree
    r = v.read(cid, "tunis-feeder")
    assert r.outcome is Outcome.KEY_MISMATCH and r.card is None
    assert r.alert["kind"] == "key_mismatch" and r.alert["severity"] == "medium"
    assert "this site's keys differ from the ones the card was sealed for" in r.alert["reason"]
    assert v.store.card_get(cid)["status"] == "sealed"               # not quarantined, not tampered
    got = v.retrieve(SIG, **Q)
    assert got.cards == [] and [x.outcome for x in got.quarantined] == [Outcome.KEY_MISMATCH]
    assert [x["integrity"] for x in v.scan()] == ["key_mismatch"]
    assert "tamper_detected" not in [e["body"]["event"] for e in v.store.ledger_rows()]
    v.keys = original                                                # the right keys are back: the same card opens
    assert v.read(cid, "tunis-feeder").outcome is Outcome.OK and [c.card_id for c in v.retrieve(SIG, **Q).cards] == [cid]


def test_real_tampering_is_still_quarantined_with_the_original_keys():
    v, _ = make()
    cid = sealed_card(v)
    assert v.demo_tamper_card(cid)["outcome"] == "TAMPERED" and v.store.card_get(cid)["status"] == "quarantined"


# ---------------------------------------------------------------- the demo can be undone
def test_the_demo_tampering_is_undone_and_the_cards_work_again():
    v, _ = make()
    cid = sealed_card(v)
    v.demo_tamper_card(cid)
    assert v.store.card_get(cid)["status"] == "quarantined" and v.retrieve(SIG, **Q).cards == []
    out = v.demo_restore()
    assert out["cards"] == [cid] and out["chain"]["ok"] is True
    assert v.store.card_get(cid)["status"] == "sealed" and [c.card_id for c in v.retrieve(SIG, **Q).cards] == [cid]
    v.demo_tamper_ledger(0)
    assert v.check_ledger(record=False)["ok"] is False and v.retrieve(SIG, **Q).cards == []
    out = v.demo_restore()
    assert out["ledger"] == [0] and out["chain"]["ok"] is True
    assert [c.card_id for c in v.retrieve(SIG, **Q).cards] == [cid]
    assert "demo_restore" in [r["body"]["event"] for r in v.store.ledger_rows()]
    assert v.demo_restore()["ledger"] == [] == v.demo_restore()["cards"]       # nothing left to undo, nothing written


def test_a_racing_second_approval_writes_no_second_publish_entry():
    v, _ = make()
    cid = sealed_card(v)                                             # the first approval won: one card, one publish entry
    v.store._cands["K-aaaa"]["status"] = "approved"                  # the loser still sees the candidate unpublished ...
    real_get, seen = v.store.card_get, []
    v.store.card_get = lambda c: None if not seen and not seen.append(c) else real_get(c)       # ... and no card yet
    assert v.publish("K-aaaa", "operator")["card_id"] == cid
    publishes = [r["body"] for r in v.store.ledger_rows() if r["body"]["event"] == "publish"]
    assert len(publishes) == 1 and publishes[0]["approved_by_role"] == "client" and len(v.store.card_list()) == 1
