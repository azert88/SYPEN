"""A lead: what makes an incident open on a house and a time window (contract 2.5.0).

Two kinds. A `model` lead is a detector verdict (it carries the calibrated confidence). A `physics` lead is a violated
physical law found by the physics watch: it carries no verdict and therefore no confidence. The coordinator treats both
the same way - one incident per feeder event, one episode per house - so a physics lead and a verdict on one house join
one case instead of opening two.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import energymind_contracts as c  # pyright: ignore[reportMissingImports]


@dataclass(frozen=True)
class Lead:
    node_id: str
    start: datetime
    end: datetime
    origin: Literal["physics", "model"]
    channels: list[str]
    feeder_id: str | None = None
    law_evidence_id: str | None = None                 # the law report that holds the violation (physics leads)
    violated_laws: list[str] = field(default_factory=list)
    verdict: c.VerdictV1 | None = None                 # model leads only

    def __post_init__(self) -> None:
        if self.origin == "model" and self.verdict is None:
            raise ValueError("a model lead carries its verdict")
        if self.origin == "physics" and self.verdict is not None:
            raise ValueError("a physics lead carries no verdict: confidence comes only from the detector")
        if self.end <= self.start:
            raise ValueError("lead time window: end must be after start")

    @classmethod
    def from_verdict(cls, v: c.VerdictV1, feeder_id: str | None = None) -> "Lead":
        return cls(node_id=v.node_id, start=v.start, end=v.end, origin="model", channels=list(v.channels),
                   feeder_id=feeder_id, verdict=v)

    def ref(self) -> c.LeadRef:
        return c.LeadRef(node_id=self.node_id, start=self.start, end=self.end, origin=self.origin,
                         law_evidence_id=self.law_evidence_id, violated_laws=list(self.violated_laws),
                         channels=list(self.channels))
