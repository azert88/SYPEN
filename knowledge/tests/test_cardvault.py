"""Sealed cards: the round trip, and every way of damaging one is told apart (cardvault + the ledger chain)."""
from __future__ import annotations

import base64
import copy

import pytest

from energymind_knowledge.cardvault import (KeyStore, MemoryKeys, Outcome, chain_hash, lint_body, new_site_keys,
                                            open_card, seal, verify_chain)
from energymind_knowledge.vault import LedgerSnapshot

CARD = {"card_id": "N-0123456789", "version": 1, "verified_cause": "sensor_bias:v", "equipment_class": "meter_1ph"}
ORIGIN, PEER, OUTSIDER = "tunis-feeder", "sfax-factory", "djerba-microgrid"


def _ledger(sealed: dict, recipients: list[str], **extra) -> LedgerSnapshot:
    body0 = {"idx": 0, "event": "publish", "card_id": sealed["card_id"], "origin": sealed["origin"],
             "recipients": recipients, "content_hash": sealed["content_hash"], **extra}
    from energymind_knowledge.cardvault import GENESIS
    return LedgerSnapshot([{"idx": 0, "body": body0, "prev_hash": GENESIS, "hash": chain_hash(GENESIS, body0)}])


@pytest.fixture()
def world():
    keys = MemoryKeys()
    sealed = seal(CARD, ORIGIN, {s: keys.public(s) for s in (ORIGIN, PEER)}, origin_keys=keys.private(ORIGIN))
    return keys, sealed, _ledger(sealed, [ORIGIN, PEER])


def _open(keys, sealed, ledger, reader=PEER):
    try:
        rk = keys.private(reader)
    except KeyError:
        rk = None
    return open_card(sealed, reader, rk, ledger, keys.public)


def _flip(b64: str, i: int) -> str:
    raw = bytearray(base64.urlsafe_b64decode(b64))
    raw[i] ^= 0x01
    return base64.urlsafe_b64encode(bytes(raw)).decode()


def test_a_recipient_opens_the_card_and_sees_who_signed_it(world):
    keys, sealed, ledger = world
    for reader in (ORIGIN, PEER):
        r = _open(keys, sealed, ledger, reader)
        assert r.outcome is Outcome.OK and r.card == CARD
        assert r.sealed_by == ORIGIN and r.fingerprint == keys.public(ORIGIN).fingerprint


def test_the_envelope_holds_no_plaintext(world):
    _, sealed, _ = world
    assert set(sealed) >= {"card_id", "ciphertext", "nonce", "signature", "wrapped_keys", "origin", "content_hash"}
    assert "sensor_bias" not in str(sealed)


def test_a_site_that_is_not_a_recipient_is_unauthorized(world):
    keys, sealed, ledger = world
    assert _open(keys, sealed, ledger, OUTSIDER).outcome is Outcome.UNAUTHORIZED
    assert _open(keys, sealed, ledger, "no-such-site").outcome is Outcome.UNAUTHORIZED


def test_flipping_any_single_byte_of_the_ciphertext_nonce_or_signature_is_tampered(world):
    keys, sealed, ledger = world
    for field in ("ciphertext", "nonce", "signature"):
        n = len(base64.urlsafe_b64decode(sealed[field]))
        for i in range(n):
            bad = {**sealed, field: _flip(sealed[field], i)}
            assert _open(keys, bad, ledger).outcome is Outcome.TAMPERED, (field, i)


def test_flipping_any_single_byte_of_the_readers_wrapped_key_is_tampered(world):
    keys, sealed, ledger = world
    for part in ("eph", "nonce", "wrapped"):
        n = len(base64.urlsafe_b64decode(sealed["wrapped_keys"][PEER][part]))
        for i in range(n):
            bad = copy.deepcopy(sealed)
            bad["wrapped_keys"][PEER][part] = _flip(bad["wrapped_keys"][PEER][part], i)
            assert _open(keys, bad, ledger).outcome is Outcome.TAMPERED, (part, i)


def test_flipping_any_character_of_the_content_hash_is_tampered(world):
    keys, sealed, ledger = world
    h = sealed["content_hash"]
    for i in range(len("sha256:"), len(h)):
        bad = {**sealed, "content_hash": h[:i] + ("0" if h[i] != "0" else "1") + h[i + 1:]}
        assert _open(keys, bad, ledger).outcome is Outcome.TAMPERED, i


def test_changing_the_id_version_or_origin_is_tampered(world):
    keys, sealed, ledger = world
    assert _open(keys, {**sealed, "version": 2}, ledger).outcome is Outcome.TAMPERED
    assert _open(keys, {**sealed, "origin": PEER}, ledger).outcome is Outcome.TAMPERED
    assert _open(keys, {**sealed, "card_id": "N-other"}, ledger).outcome is Outcome.TAMPERED     # no publish entry for it


def test_a_listed_recipient_whose_wrapped_key_vanished_is_tampered_not_unauthorized(world):
    keys, sealed, ledger = world
    bad = copy.deepcopy(sealed)
    del bad["wrapped_keys"][PEER]
    assert _open(keys, bad, ledger).outcome is Outcome.TAMPERED


def test_a_card_whose_content_differs_from_the_ledger_record_is_tampered(world):
    """Re-sealed by someone with the origin's key but not recorded at publication: the ledger's hash disagrees."""
    keys, sealed, _ = world
    forged = seal({**CARD, "verified_cause": "grid_voltage_event"}, ORIGIN, {PEER: keys.public(PEER)},
                  origin_keys=keys.private(ORIGIN))
    forged["card_id"] = sealed["card_id"]
    real_ledger = _ledger(sealed, [ORIGIN, PEER])
    assert _open(keys, forged, real_ledger).outcome is Outcome.TAMPERED


def test_a_signature_by_another_site_is_tampered(world):
    keys, _, _ = world
    forger = new_site_keys(ORIGIN)           # same name, different key
    sealed = seal(CARD, ORIGIN, {PEER: keys.public(PEER)}, origin_keys=forger)
    assert _open(keys, sealed, _ledger(sealed, [PEER])).outcome is Outcome.TAMPERED


def _chain(n=4):
    rows, prev = [], "0" * 64
    for i in range(n):
        body = {"idx": i, "event": "read", "card_id": f"N-{i}"}
        h = chain_hash(prev, body)
        rows.append({"idx": i, "body": body, "prev_hash": prev, "hash": h})
        prev = h
    return rows


def test_the_chain_notices_an_edit_a_deletion_and_a_reorder():
    assert verify_chain(_chain()) is None
    edited = _chain(); edited[1]["body"]["card_id"] = "N-x"
    assert verify_chain(edited) == 1
    deleted = _chain(); del deleted[1]
    assert verify_chain(deleted) == 1
    swapped = _chain(); swapped[1], swapped[2] = swapped[2], swapped[1]
    assert verify_chain(swapped) == 1
    truncated_head = _chain()[1:]
    assert verify_chain(truncated_head) == 0


def test_a_broken_ledger_stops_every_open_before_anything_else(world):
    keys, sealed, ledger = world
    ledger.rows[0]["body"]["recipients"] = [ORIGIN, PEER, OUTSIDER]          # someone grants themselves access
    r = _open(keys, sealed, LedgerSnapshot(ledger.rows), OUTSIDER)
    assert r.outcome is Outcome.LEDGER_BROKEN and r.card is None


def test_ledger_bodies_may_not_carry_raw_data():
    lint_body({"event": "read", "card_id": "N-1", "site": "x"})
    for bad in ({"raw": 1}, {"a": {"series": []}}, {"values": [1]}, {"samples": 2}, {"x": list(range(17))}):
        with pytest.raises(ValueError):
            lint_body(bad)


def test_keys_are_created_once_and_a_private_key_never_prints(tmp_path):
    ks = KeyStore(tmp_path / "keys")
    made = ks.generate(["tunis-feeder", "sfax-factory"])
    assert made == ["tunis-feeder", "sfax-factory"]
    fp = ks.public("tunis-feeder").fingerprint
    assert ks.generate(["tunis-feeder", "sfax-factory"]) == [] and ks.public("tunis-feeder").fingerprint == fp
    sk = ks.private("tunis-feeder")
    assert "PRIVATE" not in repr(sk) and "sign_private" not in repr(sk)
    assert not any("PRIVATE" in p.read_text() for p in (tmp_path / "keys" / "public").glob("*.json"))
    with pytest.raises(KeyError):
        ks.private("djerba-microgrid")


# ---------------------------------------------------------------- another key set is not tampering
def _published(keys, sealed, *, recipients=(ORIGIN, PEER), fingerprints=True):
    """The publish entry the vault writes: the fingerprints of the keys the card was sealed with (an older entry has only the
    signing key's `fingerprint`, no recipients')."""
    extra = {"fingerprint": keys.public(ORIGIN).fingerprint}
    if fingerprints:
        extra["recipient_fingerprints"] = sealed["recipient_fingerprints"]
    return _ledger(sealed, list(recipients), **extra)


def test_the_envelope_and_the_ledger_name_the_keys_it_was_sealed_with(world):
    keys, sealed, _ = world
    assert sealed["origin_fingerprint"] == keys.public(ORIGIN).fingerprint
    assert sealed["recipient_fingerprints"] == {s: keys.public(s).kx_fingerprint for s in (ORIGIN, PEER)}


@pytest.mark.parametrize("fingerprints", [True, False])         # False: a card published before the recipients' fingerprints existed
def test_another_key_set_is_a_key_mismatch_never_tampered_and_the_right_keys_open_it_again(world, fingerprints):
    keys, sealed, _ = world
    ledger = _published(keys, sealed, fingerprints=fingerprints)
    other = MemoryKeys()                                         # a second checkout generated its own keys
    for reader in (ORIGIN, PEER):
        r = open_card(sealed, reader, other.private(reader), ledger, other.public)
        assert r.outcome is Outcome.KEY_MISMATCH and "this site's keys differ" in r.reason and r.card is None
    assert _open(keys, sealed, ledger).outcome is Outcome.OK     # nothing was damaged: the original keys open it


def test_real_tampering_is_still_tampered_when_the_keys_are_the_right_ones(world):
    keys, sealed, _ = world
    ledger = _published(keys, sealed)
    bad = {**sealed, "ciphertext": _flip(sealed["ciphertext"], 3)}
    assert _open(keys, bad, ledger).outcome is Outcome.TAMPERED
    bad_wrap = copy.deepcopy(sealed)
    bad_wrap["wrapped_keys"][PEER]["wrapped"] = _flip(sealed["wrapped_keys"][PEER]["wrapped"], 0)
    assert _open(keys, bad_wrap, ledger).outcome is Outcome.TAMPERED


def test_the_envelopes_own_fingerprints_cannot_hide_tampering(world):
    """Only the ledger's copy decides: an edited card that also claims other fingerprints is still tampered."""
    keys, sealed, _ = world
    ledger = _published(keys, sealed)
    forged = {**sealed, "ciphertext": _flip(sealed["ciphertext"], 0),
              "recipient_fingerprints": {ORIGIN: "0" * 16, PEER: "0" * 16}, "origin_fingerprint": "0" * 16}
    assert _open(keys, forged, ledger).outcome is Outcome.TAMPERED
