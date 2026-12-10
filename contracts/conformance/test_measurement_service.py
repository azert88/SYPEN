"""Conformance suite for the MEASUREMENT store (contract 2.2.0). Run it against YOUR service.

    set EMC_MEASUREMENT_URL=http://host:port    (serves POST /v1/measurements:query)
    set EMC_SCOPE_TOKEN=<token>   set EMC_METER=<a meter id, e.g. meter:H12>
    set EMC_START=2026-07-14T17:00:00+00:00   set EMC_END=2026-07-14T18:00:00+00:00   (a window with data)
    python -m pytest conformance -q
"""
from __future__ import annotations

import os
from datetime import datetime

import httpx
import pytest

import energymind_contracts as c

URL, TOKEN, METER = (os.environ.get("EMC_MEASUREMENT_URL"), os.environ.get("EMC_SCOPE_TOKEN", ""),
                     os.environ.get("EMC_METER", ""))
START, END = os.environ.get("EMC_START"), os.environ.get("EMC_END")
pytestmark = pytest.mark.skipif(not (URL and TOKEN and METER and START and END),
                                reason="EMC_MEASUREMENT_URL / EMC_SCOPE_TOKEN / EMC_METER / EMC_START / EMC_END")


def _query(**kw) -> dict:
    q = c.MeasurementQuery(meter_ids=[METER], start=datetime.fromisoformat(START), end=datetime.fromisoformat(END),
                           scope_token=TOKEN)
    return {**q.model_dump(mode="json"), **kw}


@pytest.fixture(scope="module")
def http():
    return httpx.Client(timeout=60)


@pytest.fixture(scope="module")
def batch(http) -> c.MeasurementBatch:
    r = http.post(f"{URL}/v1/measurements:query", json=_query())
    assert r.status_code == 200, r.text[:300]
    return c.MeasurementBatch.model_validate(r.json())


def test_batch_is_valid_and_has_data(batch):
    assert batch.series, "no series for a window that should have data"


def test_series_stay_inside_the_window_and_the_query(batch):
    s, e = datetime.fromisoformat(START), datetime.fromisoformat(END)
    for ser in batch.series:
        assert ser.meter_id == METER
        assert all(s <= t < e for t in ser.timestamps)


def test_a_missing_value_is_null_never_a_number(batch):
    for ser in batch.series:
        for v, q in zip(ser.values, ser.quality):
            if q == "missing":
                assert v is None


def test_an_unknown_channel_is_reported_not_an_error(http):
    r = http.post(f"{URL}/v1/measurements:query", json=_query(channels=["no_such_channel"]))
    assert r.status_code == 200
    b = c.MeasurementBatch.model_validate(r.json())
    assert any("no_such_channel" in u for u in b.unavailable)


def test_refuses_a_bad_scope(http):
    r = http.post(f"{URL}/v1/measurements:query", json=_query(scope_token="scope.forged.0"))
    assert r.status_code == 403
