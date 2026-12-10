"""Measured series from the measurement store named in the contract (POST /v1/measurements:query, contract 2.2.0).

This is how the law engine, the checks and calibration read data on ANY topology: the backbone teammate's store, or our
stand-in serving the published dataset through the same endpoint. Only MEASURED values become evidence
(SeriesSet.from_batch); a store that refuses or fails is a visible error, never an empty series.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import httpx
import pandas as pd

import energymind_contracts as c

from .series import SeriesSet


class MeasurementStoreError(RuntimeError):
    pass


class HttpSeriesSource:
    def __init__(self, base_url: str, *, scope_token: str, client: httpx.Client | None = None,
                 timeout_s: float | None = None, max_splits: int = 12,
                 min_span: timedelta = timedelta(minutes=30)):
        self.base_url = base_url.rstrip("/")
        self.scope_token = scope_token
        if client is None and timeout_s is None:
            raise ValueError("a measurement store client needs a timeout (laws.yaml store_timeout_s)")
        self.client = client or httpx.Client(timeout=timeout_s)
        self.max_splits, self.min_span = max_splits, min_span   # paging bounds: never an endless split

    def _query(self, meters: list[str], start: datetime, end: datetime) -> c.MeasurementBatch:
        q = c.MeasurementQuery(meter_ids=meters, start=start, end=end, scope_token=self.scope_token)
        try:
            r = self.client.post(f"{self.base_url}/v1/measurements:query", json=q.model_dump(mode="json"))
        except httpx.HTTPError as exc:
            raise MeasurementStoreError(f"measurement store unreachable: {type(exc).__name__}") from exc
        if r.status_code >= 400:
            raise MeasurementStoreError(f"measurement store answered {r.status_code}: {r.text[:200]}")
        return c.MeasurementBatch.model_validate(r.json())

    def _fetch(self, meter: str, start: datetime, end: datetime, depth: int = 0) -> SeriesSet:
        """One meter over [start, end); halved while the store reports its point cap (contract: the store drops series
        past max_points and lists them as unavailable, so the client pages)."""
        part = SeriesSet.from_batch(self._query([meter], start, end))
        capped = [u for u in part.unavailable if "max_points" in u]
        if not capped:
            return part
        if depth >= self.max_splits or end - start <= self.min_span:
            raise MeasurementStoreError(f"{meter}: the store's point cap is reached even on {end - start}")
        mid = start + (end - start) / 2
        a, b = self._fetch(meter, start, mid, depth + 1), self._fetch(meter, mid, end, depth + 1)
        merged = {k: pd.concat([a._s[k], b._s[k]]).sort_index() if k in a._s and k in b._s else a._s.get(k, b._s.get(k))
                  for k in {*a._s, *b._s}}
        return SeriesSet(merged, [u for u in [*a.unavailable, *b.unavailable] if "max_points" not in u])

    def series(self, meter_ids, start, end) -> SeriesSet:
        series, unavailable = {}, []
        for meter in dict.fromkeys(meter_ids):
            part = self._fetch(meter, _aware(start), _aware(end))
            series.update(part._s)
            unavailable += part.unavailable
        return SeriesSet(series, unavailable)


def _aware(t) -> datetime:
    t = t.to_pydatetime() if hasattr(t, "to_pydatetime") else t
    if t.tzinfo is None:
        raise ValueError("measurement queries need timezone-aware times")
    return t


__all__ = ["HttpSeriesSource", "MeasurementStoreError"]
