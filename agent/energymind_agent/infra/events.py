"""Events of the agent layer (report Table 9), wrapped in the contract's EventEnvelope and committed with the change
they report (store outbox). Served at GET /v1/events?after=<cursor>; delivery is at-least-once, consumers deduplicate
on event_id and ignore an entity_version lower than the one they already processed (contract envelope rules).
"""
from __future__ import annotations

from datetime import datetime

import energymind_contracts as c

PRODUCER = "energymind-agent"


def envelope(event_type: str, payload, *, entity_id: str, entity_version: int, correlation_id: str,
             event_time: datetime, now: datetime, asset_id: str | None = None) -> dict:
    body = payload.model_dump(mode="json") if hasattr(payload, "model_dump") else payload
    event_id = "EV-" + c.sha256_of({"t": event_type, "e": entity_id, "v": entity_version, "p": body})[7:23]
    env = c.EventEnvelope.wrap(body, event_id=event_id, event_type=event_type, producer=PRODUCER,
                               asset_id=asset_id, correlation_id=correlation_id, event_time=event_time,
                               produced_at=now, entity_id=entity_id, entity_version=entity_version)
    return env.model_dump(mode="json")
