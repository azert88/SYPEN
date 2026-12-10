"""L4's scale when the boundary meter publishes no reactive power (v3: a transformer shared with other feeders, whose
reactive power is not published): the residual is relative to |P| and says so; L5 stays not evaluable."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from energymind_physics import load_law_params
from energymind_physics import laws as L

T = pd.date_range("2018-02-12", periods=8, freq="15min", tz="Africa/Tunis")
W = L.Window(T[0], T[-1] + pd.Timedelta(minutes=15), T[0])


class Series:
    def __init__(self, data):
        self.data = data

    def total(self, meter, ch):
        return self.data.get((meter, ch))


@pytest.fixture()
def zone(monkeypatch):
    ctx = SimpleNamespace(boundary=SimpleNamespace(meter_id="M-TRAFO", zone_members=["h1", "h2"]))
    monkeypatch.setattr(L, "meter_for", lambda ctx, m: SimpleNamespace(meter_id=f"M-{m}"))
    return ctx


def s(v):
    return pd.Series(float(v), index=T)


def test_without_boundary_q_l4_is_relative_to_real_power(zone):
    S = Series({("M-TRAFO", "p"): s(10000), ("M-h1", "p"): s(4000), ("M-h2", "p"): s(5000)})
    st = L.l4_zone_balance_p(zone, S, W, load_law_params())
    assert st.value == pytest.approx(0.1) and "|p|" in st.note


def test_with_boundary_q_l4_keeps_the_apparent_power_scale(zone):
    S = Series({("M-TRAFO", "p"): s(8000), ("M-TRAFO", "q"): s(6000), ("M-h1", "p"): s(4000), ("M-h2", "p"): s(3000)})
    assert L.l4_zone_balance_p(zone, S, W, load_law_params()).value == pytest.approx(0.1)


def test_without_boundary_q_l5_is_not_evaluable(zone):
    S = Series({("M-TRAFO", "p"): s(10000), ("M-h1", "q"): s(400), ("M-h2", "q"): s(500)})
    with pytest.raises(L.NotEvaluable):
        L.l5_zone_balance_q(zone, S, W, load_law_params())
