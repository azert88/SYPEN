"""Measured series indexed by (meter, channel, phase). Only MEASURED values are kept; interpolated, estimated, missing
or late values become NaN, so they never count as evidence (contract 2.2.0, MeasurementQuality)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import energymind_contracts as c

PHASES = ("L1", "L2", "L3")
_MEAN_CHANNELS = {"v", "f", "pf"}          # a three-phase "total" of these is a mean, of powers and currents a sum


class SeriesSet:
    def __init__(self, series: dict[tuple[str, str, str], pd.Series] | None = None, unavailable=()):
        self._s = dict(series or {})
        self.unavailable = list(unavailable)

    @classmethod
    def from_batch(cls, batch: c.MeasurementBatch) -> "SeriesSet":
        out = {}
        for ser in batch.series:
            vals = [v if (q == "measured" and v is not None) else np.nan for v, q in zip(ser.values, ser.quality)]
            out[(ser.meter_id, ser.channel, ser.phase)] = pd.Series(vals, index=pd.DatetimeIndex(ser.timestamps),
                                                                    dtype=float)
        return cls(out, batch.unavailable)

    def get(self, meter: str, channel: str, phase: str = "total") -> pd.Series | None:
        return self._s.get((meter, channel, phase))

    def total(self, meter: str, channel: str) -> pd.Series | None:
        s = self.get(meter, channel, "total")
        if s is not None:
            return s
        parts = [self.get(meter, channel, ph) for ph in PHASES]
        if any(p is None for p in parts):
            return None
        df = pd.concat(parts, axis=1)
        return df.mean(axis=1, skipna=False) if channel in _MEAN_CHANNELS else df.sum(axis=1, skipna=False)

    def meters(self) -> set[str]:
        return {k[0] for k in self._s}


def cut(s: pd.Series, start, end) -> pd.Series:
    """Rows with start <= t < end (sorted index: O(log n), the calibration slices thousands of windows)."""
    i, j = s.index.searchsorted(pd.Timestamp(start), "left"), s.index.searchsorted(pd.Timestamp(end), "left")
    return s.iloc[i:j]
