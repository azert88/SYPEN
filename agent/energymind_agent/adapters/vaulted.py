"""`search_cases` over sealed cards: the retrieval port the agent uses when the Noosphere vault is on.

The index finds sealed card ids; each one is opened for THIS site through the real verification
(`energymind_knowledge.cardvault.open_card`). A card that does not verify is never returned: it is quarantined, and the
vault has already written the ledger event and the alert for the technical manager. What comes back is what was sealed
(cause, checks, scope, expiry), a hint exactly like before and never proof; the `summary` is built here from those
structured fields, never copied from free text.
"""
from __future__ import annotations

import uuid
from datetime import datetime, time, timedelta, timezone

import energymind_contracts as c


def _summary(card: dict) -> str:
    checks = ", ".join(card.get("supported_checks") or []) or "none"
    return (f"Reviewed case shared by another site: verified cause {card['verified_cause']}; checks that separated it: "
            f"{checks}; scope {card['scope']}; seen at {card['k']} or more houses.")


class VaultedRetrieval:
    def __init__(self, vault, clock, *, ttl_s: int):
        self.vault, self.clock, self.ttl_s = vault, clock, ttl_s
        self.last_integrity: dict[str, dict] = {}        # case id -> the integrity metadata of its last verified read

    def query_cases(self, q: c.CaseQuery) -> c.EvidenceCertificate:
        got = self.vault.retrieve(q.signature, equipment_class=q.equipment_class, top_k=q.top_k)
        hits = []
        for rd in got.cards:                           # only cards that verified; the quarantined ones are not here
            card = rd.card
            valid = datetime.combine(datetime.fromisoformat(card["valid_until"]).date(), time.max, tzinfo=timezone.utc)
            shared = set(card["signature"]) & set(q.signature)
            self.last_integrity[rd.card_id] = rd.integrity or {}
            hits.append(c.CaseHit(
                case_id=rd.card_id, case_version=card["version"], similarity=round(max(0.0, min(1.0, rd.similarity or 0.0)), 4),
                verified_cause=card["verified_cause"], equipment_class=card["equipment_class"],
                supported_checks=list(card["supported_checks"]), review_status="approved", valid_until=valid,
                source_hash=(rd.integrity or {})["content_hash"],
                staged_gate_passed=len(shared) >= 0.5 * max(len(card["signature"]), 1), summary=_summary(card)))
        now = self.clock.now()
        return c.EvidenceCertificate(certificate_id="CERT-" + uuid.uuid4().hex[:10], incident_id=q.incident_id,
                                     incident_version=q.incident_version, hits=hits,
                                     expires_at=now + timedelta(seconds=self.ttl_s))
