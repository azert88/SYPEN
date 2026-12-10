"""The 'Try it' injector (jury platform plan Task 2): the dataset's own measurement faults, applied to one house's raw
readings over one window."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energymind_services.detector.injector import FAULTS, METER_CH, inject

PH = "123"


def house_rows(n: int, start_p: float = 600.0) -> pd.DataFrame:
    t = pd.date_range("2018-02-12", periods=n, freq="15min")
    r = np.arange(n, dtype=float)
    d = {"timestamp": t}
    for k in PH:
        d[f"U_{k}"] = 230.0 + r % 3
        d[f"I_{k}"] = 2.0 + r / 10
        d[f"P_{k}"] = start_p / 3 + r
        d[f"Q_{k}"] = 50.0 + r
        d[f"S_{k}"] = np.hypot(d[f"P_{k}"], d[f"Q_{k}"])
        d[f"PF_{k}"] = d[f"P_{k}"] / d[f"S_{k}"]
    df = pd.DataFrame(d)
    df["P_TOT"] = df[[f"P_{k}" for k in PH]].sum(axis=1)
    df["Q_TOT"] = df[[f"Q_{k}" for k in PH]].sum(axis=1)
    df["S_TOT"] = df[[f"S_{k}" for k in PH]].sum(axis=1)
    df["PF_TOT"] = df["P_TOT"] / df["S_TOT"]
    df["grid_available"] = 1
    return df


RNG = lambda: np.random.default_rng(1)        # noqa: E731


def test_every_fault_is_described_and_injectable():
    assert set(FAULTS) == {"meter_frozen", "meter_dropout", "meter_noise", "voltage_sensor_fault",
                           "falsified_under_report", "falsified_replay"}
    raw = house_rows(200)
    for f in FAULTS:
        out, _ = inject(raw, f, 120, 130, RNG())
        assert len(out) == 10 and list(out["timestamp"]) == list(raw["timestamp"].iloc[120:130])


def test_frozen_meter_repeats_the_last_reading():
    raw = house_rows(200)
    out, params = inject(raw, "meter_frozen", 120, 126, RNG())
    assert params == {} and (out[METER_CH].nunique() == 1).all()
    assert out[METER_CH].iloc[0].equals(raw[METER_CH].iloc[119].rename(out.index[0]))


def test_dropout_blanks_the_meter_but_not_the_grid_flag():
    out, _ = inject(house_rows(200), "meter_dropout", 120, 126, RNG())
    assert out[METER_CH].isna().all().all() and (out["grid_available"] == 1).all()


def test_under_report_scales_power_and_keeps_pf():
    raw = house_rows(200)
    out, p = inject(raw, "falsified_under_report", 120, 126, RNG())
    assert 0.40 <= p["factor"] <= 0.70
    assert np.allclose(out["P_TOT"], raw["P_TOT"].iloc[120:126] * p["factor"])
    assert np.allclose(out["PF_TOT"], raw["PF_TOT"].iloc[120:126])
    assert np.allclose(out["U_1"], raw["U_1"].iloc[120:126])            # voltage is not a current channel


def test_voltage_sensor_fault_scales_only_its_phases():
    raw = house_rows(200)
    out, p = inject(raw, "voltage_sensor_fault", 120, 126, RNG())
    assert 0.90 <= p["factor"] <= 1.08 and p["phases"]
    for k in PH:
        exp = raw[f"U_{k}"].iloc[120:126] * (p["factor"] if k in p["phases"] else 1.0)
        assert np.allclose(out[f"U_{k}"], exp)


def test_replay_resends_yesterdays_readings():
    raw = house_rows(200)
    out, p = inject(raw, "falsified_replay", 120, 126, RNG())
    assert p == {"lag_steps": 96} and np.allclose(out["P_TOT"], raw["P_TOT"].iloc[24:30])


def test_noise_changes_power_within_its_sigma():
    raw = house_rows(200)
    out, p = inject(raw, "meter_noise", 120, 126, RNG())
    assert 0.08 <= p["sigma"] <= 0.25 and not np.allclose(out["P_1"], raw["P_1"].iloc[120:126])


def test_a_fault_needs_a_day_of_history_before_it():
    with pytest.raises(ValueError, match="96 steps"):
        inject(house_rows(200), "falsified_replay", 50, 60, RNG())


def test_unknown_fault_is_refused():
    with pytest.raises(ValueError, match="unknown fault"):
        inject(house_rows(200), "localized_grid_outage", 120, 126, RNG())


# ---------------------------------------------------------------- the Try it job (replay/tryit.py)
class _Source:
    def __init__(self, raw):
        self.raw = raw

    def _house(self, node):
        return self.raw


class _Driver:
    def __init__(self, raw, alarm: bool):
        self.source, self.alarm = _Source(raw), alarm

    def score_range(self, a, b, nodes):
        if not self.alarm:
            return [{"label": "normal", "node_id": nodes[0], "start": a.isoformat(), "end": b.isoformat()}]
        t = a.tz_localize("Africa/Tunis")
        return [{"label": "measurement_problem", "node_id": nodes[0], "start": t.isoformat(),
                 "end": (t + pd.Timedelta(minutes=15)).isoformat()}]


def _job(tmp_path, monkeypatch, alarm: bool):
    from energymind_services.replay.tryit import TryIt
    monkeypatch.setenv("EMS_OVERLAY_DIR", str(tmp_path / "overlays"))
    raw = house_rows(400)
    t = TryIt({"window_hours": 2}, tmp_path)
    row = t.request("house_02", "meter_frozen", running=True, position=str(raw.timestamp.iloc[200]),
                    data_end=str(raw.timestamp.iloc[-1]), houses=None)
    return t, row, t.take()(_Driver(raw, alarm))


def test_an_unflagged_injection_is_shown_not_dropped(tmp_path, monkeypatch):
    t, row, ev = _job(tmp_path, monkeypatch, alarm=False)
    rec = t.list()[0]
    assert ev is None and rec["flagged"] is False and rec["status"] == "not flagged by the detector"
    assert list((tmp_path / "overlays" / row["injection_id"]).glob("house_02.csv"))      # the readings were changed


def test_a_fault_can_have_its_own_window(tmp_path):
    from energymind_services.replay.tryit import TryIt
    t = TryIt({"window_hours": 6, "window_hours_by_fault": {"falsified_under_report": 24}}, None)
    row = t.request("house_02", "falsified_under_report", running=True, position="2018-02-14T09:00:00",
                    data_end="2018-12-31T23:45:00", houses=None)
    assert row["data_end"].startswith("2018-02-15T09:15")


def test_a_flagged_injection_becomes_the_next_event(tmp_path, monkeypatch):
    t, row, ev = _job(tmp_path, monkeypatch, alarm=True)
    assert ev.injected == row["injection_id"] and ev.nodes == ["house_02"]
    assert t.list()[0]["flagged"] is True and t.list()[0]["status"] == "investigating"
    assert (tmp_path / "injections.json").exists()


def test_the_investigation_is_linked_when_the_injected_event_is_posted(tmp_path, monkeypatch):
    t, row, ev = _job(tmp_path, monkeypatch, alarm=True)
    t.on_posted({"injected": row["injection_id"], "investigations": {"INV-9": "INC-9"}})
    rec = t.list()[0]
    assert rec["investigation_ids"] == ["INV-9"] and rec["status"] == "investigating"


# ---------------------------------------------------------------- Try it ahead of the clock (live clock plan Task 2)
def _clock_tryit(tmp_path, monkeypatch, position):
    from energymind_services.replay.tryit import TryIt
    monkeypatch.setenv("EMS_OVERLAY_DIR", str(tmp_path / "overlays"))
    t = TryIt({"window_hours": 6}, tmp_path)
    row = t.request("house_02", "meter_frozen", running=True, position=position, data_end="2018-12-31T23:45:00",
                    houses=None)
    return t, row


class _ClockSource:
    def __init__(self, raw):
        self.raw = raw

    def _house(self, node):
        return self.raw


def _rows_at(start, n=800):
    raw = house_rows(n)
    raw["timestamp"] = pd.date_range(start, periods=n, freq="15min")
    return raw


def test_an_injection_is_written_ahead_of_the_clock_and_tagged_when_reached(tmp_path, monkeypatch):
    t, row = _clock_tryit(tmp_path, monkeypatch, position="2018-02-14T09:00:00")
    t.prepare(_ClockSource(_rows_at("2018-02-10")))
    assert t.list()[0]["status"] == "waiting for the clock"
    assert list((tmp_path / "overlays" / row["injection_id"]).glob("house_02.csv"))
    assert t.tag("house_03", pd.Timestamp("2018-02-14T10:00")) is None
    assert t.tag("house_02", pd.Timestamp("2018-02-14T10:00")) == row["injection_id"]
    assert t.list()[0]["flagged"] is True and t.list()[0]["status"] == "investigating"


def test_an_injection_the_clock_passed_untagged_is_not_flagged(tmp_path, monkeypatch):
    t, row = _clock_tryit(tmp_path, monkeypatch, position="2018-02-14T09:00:00")
    t.prepare(_ClockSource(_rows_at("2018-02-10")))
    t.passed(pd.Timestamp("2018-02-14T12:00"))
    assert t.list()[0]["status"] == "waiting for the clock"                 # its window has not ended
    t.passed(pd.Timestamp("2018-02-14T16:00"))
    assert t.list()[0]["status"] == "not flagged by the detector" and t.list()[0]["flagged"] is False
