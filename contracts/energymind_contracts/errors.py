"""Uniform error body for every HTTP endpoint (OMEGA Part VIII)."""
from __future__ import annotations

from enum import Enum

from pydantic import Field

from .common import ContractModel


class ErrorCode(str, Enum):
    MALFORMED_INPUT = "MALFORMED_INPUT"          # 400
    UNAUTHORIZED_SCOPE = "UNAUTHORIZED_SCOPE"    # 403
    NOT_FOUND = "NOT_FOUND"                      # 404
    STALE_INCIDENT = "STALE_INCIDENT"            # 409
    IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT"  # 409
    PRECONDITION_FAILED = "PRECONDITION_FAILED"  # 409
    INCOMPATIBLE_INPUT = "INCOMPATIBLE_INPUT"    # 422
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"          # 429
    DEPENDENCY_UNAVAILABLE = "DEPENDENCY_UNAVAILABLE"  # 503
    UNSUPPORTED_CHECK = "UNSUPPORTED_CHECK"      # returned as a typed result, not an exception


HTTP_STATUS = {
    "MALFORMED_INPUT": 400, "UNAUTHORIZED_SCOPE": 403, "NOT_FOUND": 404,
    "STALE_INCIDENT": 409, "IDEMPOTENCY_CONFLICT": 409, "PRECONDITION_FAILED": 409,
    "INCOMPATIBLE_INPUT": 422, "BUDGET_EXCEEDED": 429, "DEPENDENCY_UNAVAILABLE": 503,
    "UNSUPPORTED_CHECK": 200,
}


class ErrorDetail(ContractModel):
    code: ErrorCode
    message: str
    retryable: bool
    expected_version: int | None = None
    current_version: int | None = None


class ErrorBody(ContractModel):
    request_id: str = Field(min_length=1)
    error: ErrorDetail
