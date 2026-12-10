"""Replay timeline: the 2018 dataset replayed on today's clock (FINISH_PLAN finding 3).

Without it every piece of evidence would be eight years old and the policy (max_evidence_age_s) would deny every
action. The offset is explicit, recorded with each run, and applied in one place.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class ReplayTimeline:
    data_t0: datetime     # a dataset instant (timezone-aware)
    live_t0: datetime     # the live instant it is mapped to

    def __post_init__(self):
        if self.data_t0.tzinfo is None or self.live_t0.tzinfo is None:
            raise ValueError("both instants must be timezone-aware")

    @property
    def offset(self):
        return self.live_t0 - self.data_t0

    def to_live(self, data_dt: datetime) -> datetime:
        return data_dt + self.offset

    def to_data(self, live_dt: datetime) -> datetime:
        return live_dt - self.offset
