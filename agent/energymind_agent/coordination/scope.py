"""Scope tokens: opaque to the agent, which can neither widen nor forge them (contract: `scope_token`)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json

from ..infra.clock import Clock
from ..infra.runtime_config import default_config


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class HmacScope:
    def __init__(self, secret: bytes, clock: Clock, *, default_ttl_s: int | None = None):
        self._secret, self._clock = secret, clock
        if default_ttl_s is None:
            cfg = default_config()
            default_ttl_s = cfg.investigation.deadline_s + cfg.coordination.scope_ttl_extra_s
        self._default_ttl_s = default_ttl_s

    def _sig(self, payload: str) -> str:
        return hmac.new(self._secret, payload.encode(), hashlib.sha256).hexdigest()

    def issue(self, incident_id: str, version: int, node_ids: list[str], feeder_id: str | None,
              ttl_s: int | None = None) -> str:
        ttl_s = self._default_ttl_s if ttl_s is None else ttl_s
        body = {"i": incident_id, "v": version, "n": sorted(node_ids), "f": feeder_id,
                "x": self._clock.now().timestamp() + ttl_s}
        payload = _b64(json.dumps(body, sort_keys=True).encode())
        return f"scope.{payload}.{self._sig(payload)}"

    def _parse(self, token: str) -> dict | None:
        try:
            head, payload, sig = token.split(".")
            if head != "scope" or not hmac.compare_digest(sig, self._sig(payload)):
                return None
            return json.loads(_unb64(payload))
        except (ValueError, TypeError, json.JSONDecodeError):
            return None

    def check(self, token: str, asset_id: str | None) -> bool:
        """True if the token is genuine, unexpired and (when given) covers the asset."""
        body = self._parse(token)
        if body is None or self._clock.now().timestamp() > body["x"]:
            return False
        return asset_id is None or asset_id in body["n"]
