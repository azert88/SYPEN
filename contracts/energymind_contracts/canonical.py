"""Canonical serialisation and hashes shared by the agent, the policy, approvals and the executor.

Every service MUST use these functions (or a byte-identical reimplementation) so that
an approval given for one action hash authorises exactly that action and nothing else.

Canonical JSON rules (v1):
- keys sorted, separators (",", ":"), UTF-8, no NaN/Infinity;
- floats rounded to 6 decimals before encoding;
- lists keep their order, EXCEPT `scope.channels`, which is sorted;
- None values are dropped.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from pydantic import BaseModel

FLOAT_DECIMALS = 6


def _normalise(value: Any) -> Any:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _normalise(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_normalise(v) for v in value]
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError("NaN/Infinity cannot be hashed canonically")
        rounded = round(value, FLOAT_DECIMALS)
        return int(rounded) if rounded.is_integer() else rounded
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(_normalise(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha256_of(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def action_hash(*, action: str, scope: dict | BaseModel, params: dict, incident_id: str,
                incident_version: int, evidence_version: str) -> str:
    """Hash that an approval is bound to. Change any input -> new hash -> new approval."""
    scope_dict = _normalise(scope)
    if isinstance(scope_dict.get("channels"), list):
        scope_dict["channels"] = sorted(scope_dict["channels"])
    return sha256_of({
        "action": action,
        "scope": scope_dict,
        "params": params,
        "incident_id": incident_id,
        "incident_version": incident_version,
        "evidence_version": evidence_version,
    })
