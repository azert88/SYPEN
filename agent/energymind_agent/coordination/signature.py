"""Numerical signature of an incident, for case retrieval (report Table 17: "standardised, rounded"; time of day only).

Built from what the investigation measured: the checks' normalised residuals and outcomes, the detector's label and
confidence (bucketed), the affected channel family and the duration bucket. No asset id, no timestamp, no raw series.
"""
from __future__ import annotations

import energymind_contracts as c
from ..case.inquiry import Primary


def _bucket(x: float, edges: tuple[float, ...]) -> int:
    return sum(1 for e in edges if x >= e)


def build_signature(verdict: Primary | c.VerdictV1, results: list[c.CheckResult]) -> dict[str, float]:
    sig: dict[str, float] = {
        "label_measurement": 1.0 if verdict.label == "measurement_problem" else 0.0,
        "label_physical": 1.0 if verdict.label == "physical_event" else 0.0,
        # not scored (a physics-only case): -1, the same mark an unevaluated check gets below; never a bucket
        "confidence_bucket": float(_bucket(verdict.confidence, (0.55, 0.7, 0.9))) if verdict.confidence is not None else -1.0,
        "duration_bucket": float(_bucket((verdict.end - verdict.start).total_seconds() / 3600, (0.5, 1, 2, 4))),
        "channel_v": 1.0 if any(ch.startswith("v") for ch in verdict.channels) else 0.0,
        "channel_power": 1.0 if any(ch[0] in "piqs" for ch in verdict.channels) else 0.0,
    }
    for r in results:
        if r.check.supported and r.check.normalized_residual is not None:
            sig[f"res_{r.request_check_id}"] = round(max(-9.9, min(9.9, float(r.check.normalized_residual))), 1)
        sig[f"out_{r.request_check_id}"] = 1.0 if (r.check.passed is False) else 0.0 if r.check.supported else -1.0
    return sig
