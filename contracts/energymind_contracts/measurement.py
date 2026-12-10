"""Measurement queries (contract 2.2.0, additive). Owner: backbone measurement store.

`POST /v1/measurements:query` with a `MeasurementQuery` returns a `MeasurementBatch`. Every value carries its quality:
an interpolated or estimated value is never independent evidence, and a missing one is `null`, never a zero.
"""
from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from .common import AwareDatetime, ContractModel, Identifier
from .context import ChannelKind, Phase, Unit


class MeasurementQuality(str, Enum):
    MEASURED = "measured"
    INTERPOLATED = "interpolated"
    ESTIMATED = "estimated"
    MISSING = "missing"
    LATE = "late"


class MeasurementQuery(ContractModel):
    meter_ids: list[Identifier] = Field(min_length=1, max_length=200)
    channels: list[str] = Field(default_factory=list, description="empty = every channel the meters declare")
    start: AwareDatetime
    end: AwareDatetime
    scope_token: str
    max_points: int = Field(default=20000, ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> "MeasurementQuery":
        if self.end <= self.start:
            raise ValueError("end must be after start")
        return self


class MeasurementSeries(ContractModel):
    meter_id: Identifier
    channel: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    phase: Phase
    unit: Unit
    kind: ChannelKind
    cadence_s: int | None = Field(default=None, gt=0)
    timestamps: list[AwareDatetime]
    values: list[float | None]
    quality: list[MeasurementQuality]

    @model_validator(mode="after")
    def _aligned(self) -> "MeasurementSeries":
        if not (len(self.timestamps) == len(self.values) == len(self.quality)):
            raise ValueError("timestamps, values and quality must have the same length")
        if any(b <= a for a, b in zip(self.timestamps, self.timestamps[1:])):
            raise ValueError("timestamps must be strictly increasing")
        return self


class MeasurementBatch(ContractModel):
    series: list[MeasurementSeries] = Field(default_factory=list)
    unavailable: list[str] = Field(default_factory=list,
                                   description="'<meter_id>/<channel>' that were asked for and do not exist")


__all__ = ["MeasurementBatch", "MeasurementQuality", "MeasurementQuery", "MeasurementSeries"]
