"""Design 2026-11-27 (5.7): a case the agent closed alone because a check confirmed the model's suspect becomes a
candidate card (origin "check_confirmed"), like a cause a person recorded. A reviewer still publishes or declines it."""
from __future__ import annotations

import secrets
from datetime import datetime

import energymind_contracts as c


def card_from_a_confirming_check(engine, record_outcome, res, now: datetime) -> dict | None:
    """`res`: the investigation's resource once it returned. Only a closed case with nothing waiting for a person, on
    the `model_confirmed` basis, yields a card; anything else returns None."""
    if res.state != "closed" or res.pending_approval_action_hashes:
        return None
    st = engine.snapshot(res.investigation_id) or {}
    weighed = (st.get("proposal") or {}).get("weighed")
    if weighed:                          # design 2026-11-28: closed on the weighed evidence (origin "weighed")
        evidence = list(st["proposal"].get("evidence_ids") or []) or sorted((st.get("evidence") or {}).keys())[:1]
        return record_outcome(res.investigation_id, c.ReviewedOutcome(
            outcome_id=f"O-{secrets.token_hex(4)}", incident_id=res.incident_id, incident_version=res.incident_version,
            verified_cause=weighed["cause"], evidence_ids=evidence, reviewer_id="agent", source="weighed",
            decided_at=now))
    suspect = st.get("model_suspect")
    if not st.get("model_confirmed") or not suspect or not st.get("proposal"):
        return None
    # "verified" only if the suspect still stands and is the one meter/data cause left (final review 2026-11-28)
    alive = {h["kind"] for h in st.get("hyps") or [] if h.get("status") != "eliminated"}
    rivals = {k for k in alive if k != suspect and c.HYPOTHESIS_FAMILY.get(k) == c.HYPOTHESIS_FAMILY.get(suspect)}
    if suspect not in alive or rivals:
        return None
    evidence = list(st["proposal"].get("evidence_ids") or []) or sorted((st.get("evidence") or {}).keys())[:1]
    out = c.ReviewedOutcome(outcome_id=f"O-{secrets.token_hex(4)}", incident_id=res.incident_id,
                            incident_version=res.incident_version, verified_cause=st["model_suspect"],
                            evidence_ids=evidence, reviewer_id="agent", source="check_confirmed", decided_at=now)
    return record_outcome(res.investigation_id, out)


__all__ = ["card_from_a_confirming_check"]
