"""The effects of data actions, durable and reversible (report Table 15).

| action             | effect here                                                        | guard                     |
|--------------------|--------------------------------------------------------------------|---------------------------|
| flag_sample        | a quality flag on the readings of the window; raw value kept       | reversible                |
| quarantine_channel | the channel is excluded from downstream use until expiry or revert | reversible, expires       |
| advisory_estimate  | an estimate on `estimate:<channel>`, never over the raw value      | quality flag, expiry      |
| recalibrate_meter, isolate_load | sandbox record with a rollback description, no effect | human only (policy)     |
"""
from __future__ import annotations

import json
from datetime import datetime

from ..infra.store import Store

class QualityLedger:
    def __init__(self, store: Store):
        self.store = store             # table quality_effects lives in the store schema (moves with it to PostgreSQL)

    def record(self, effect_id: str, *, action_hash: str, action: str, node_id: str, channels: list[str],
               window_start: str | None, window_end: str | None, expires_at: datetime, detail: dict,
               now: datetime) -> bool:
        with self.store._tx() as db:
            cur = db.execute("INSERT OR IGNORE INTO quality_effects VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                             (effect_id, action_hash, action, node_id, json.dumps(channels), window_start, window_end,
                              "active", expires_at.isoformat(), json.dumps(detail, default=str), now.isoformat(), ""))
            return cur.rowcount == 1

    def _rows(self, where: str = "", args=()) -> list[dict]:
        cols = ["effect_id", "action_hash", "action", "node_id", "channels", "window_start", "window_end", "status",
                "expires_at", "detail", "created_at", "closed_reason"]
        out = []
        for r in self.store._all(f"SELECT * FROM quality_effects {where} ORDER BY created_at", args):
            d = dict(zip(cols, r))
            d["channels"], d["detail"] = json.loads(d["channels"]), json.loads(d["detail"])
            out.append(d)
        return out

    def effects(self, node_id: str | None = None, status: str | None = None) -> list[dict]:
        cond, args = [], []
        if node_id:
            cond.append("node_id=?")
            args.append(node_id)
        if status:
            cond.append("status=?")
            args.append(status)
        return self._rows(("WHERE " + " AND ".join(cond)) if cond else "", args)

    def revert(self, action_hash: str, reason: str) -> int:
        if not reason.strip():
            raise ValueError("a revert needs a reason")
        with self.store._tx() as db:
            return db.execute("UPDATE quality_effects SET status='reverted', closed_reason=? "
                              "WHERE action_hash=? AND status='active'", (reason, action_hash)).rowcount

    def expire(self, now: datetime) -> int:
        with self.store._tx() as db:
            return db.execute("UPDATE quality_effects SET status='expired', closed_reason='expiry' "
                              "WHERE status='active' AND expires_at<=?", (now.isoformat(),)).rowcount

    def effective(self, node_id: str, channel: str, at: datetime) -> dict:
        """What a downstream consumer must know about one reading: flagged? quarantined? estimate available?"""
        state = {"flagged": False, "quarantined": False, "estimate": None}
        for e in self.effects(node_id, "active"):
            if channel.split("_")[0] not in {c.split("_")[0] for c in e["channels"]} and e["channels"]:
                continue
            inside = (e["window_start"] is None or e["window_start"] <= at.isoformat() < (e["window_end"] or "~"))
            if e["action"] == "flag_sample" and inside:
                state["flagged"] = True
            elif e["action"] == "quarantine_channel":
                state["quarantined"] = True
            elif e["action"] == "advisory_estimate" and inside:
                state["estimate"] = e["detail"].get("estimate")
        return state
