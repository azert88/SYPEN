"""The measurement faults of the dataset, applied to one house over one window ("Try it" on the platform).

A faithful port of the v3 injection engine's measurement-fault step (detector/training/scripts/inject_lib.py, lines
212-259, `apply_events` section 5) for ONE house and ONE window, with the parameter ranges the dataset was generated
with (detector/training/scripts/02_inject.py, lines 315-341). Measurement faults change only what the meter reports,
never the physical state, so no power flow is needed; physical faults (outage, undervoltage, overload, battery, PV)
are not offered here because they need the whole feeder's power flow.

The injector returns readings only: what was injected is kept by the caller (the replay service), never written where
a service could read it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PH = ("1", "2", "3")
METER_CH = ([f"U_{k}" for k in PH] + [f"I_{k}" for k in PH] + [f"P_{k}" for k in PH] + [f"Q_{k}" for k in PH]
            + [f"S_{k}" for k in PH] + [f"PF_{k}" for k in PH] + ["P_TOT", "Q_TOT", "S_TOT", "PF_TOT"])
CURRENT_CH = [f"{q}_{k}" for q in "IPQS" for k in PH]
HISTORY = 96                       # falsified_replay re-sends the same hour of the day before

# fault -> what a visitor reads on the platform (the dataset's own causes, 02_inject.py)
FAULTS = {
    "meter_frozen": "Frozen meter: it keeps sending its last reading (firmware hang, concentrator re-sending a frame).",
    "meter_dropout": "Meter dropout: no reading arrives (lost GPRS or PLC link).",
    "meter_noise": "Noisy meter: readings scatter around the truth (loose terminal, interference).",
    "voltage_sensor_fault": "Voltage sensor fault: one or more phases read a few percent off (drifted divider).",
    "falsified_under_report": "Tampering: power reads 40-70 % of the truth (CT bypass to cut the bill).",
    "falsified_replay": "Replayed readings: yesterday's curve is re-sent instead of today's.",
}


def _params(fault: str, rng: np.random.Generator) -> dict:
    """Parameter draws of 02_inject.py for this fault."""
    if fault in ("meter_frozen", "meter_dropout"):
        return {}
    if fault == "meter_noise":
        return {"sigma": float(rng.uniform(0.08, 0.25)), "seed": int(rng.integers(1e9))}
    if fault == "voltage_sensor_fault":
        k = int(rng.choice([1, 1, 1, 2, 3]))
        ph = sorted(rng.choice(list(PH), size=k, replace=False).tolist())
        low = rng.random() < 0.7
        return {"phases": ph, "factor": float(rng.uniform(0.90, 0.96) if low else rng.uniform(1.04, 1.08)),
                "direction": "low" if low else "high"}
    if fault == "falsified_under_report":
        f = float(rng.uniform(0.40, 0.70))
        return {"factor": f, "gain": f}
    if fault == "falsified_replay":
        return {"lag_steps": HISTORY}
    raise ValueError(f"unknown fault {fault!r}: one of {', '.join(FAULTS)}")


def _recompute_totals(df: pd.DataFrame) -> pd.DataFrame:
    """common.recompute_totals: P/Q/S totals from the phases, PF from them (as a real 3-phase meter does)."""
    df["P_TOT"] = df[["P_1", "P_2", "P_3"]].sum(axis=1, min_count=3)
    df["Q_TOT"] = df[["Q_1", "Q_2", "Q_3"]].sum(axis=1, min_count=3)
    df["S_TOT"] = df[["S_1", "S_2", "S_3"]].sum(axis=1, min_count=3)
    s, p = df["S_TOT"].to_numpy(float), df["P_TOT"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        pf = np.where(s > 1e-6, np.abs(p) / s, 1.0)
    df["PF_TOT"] = np.where(np.isnan(s), np.nan, np.clip(pf, 0, 1))
    return df


def inject(raw: pd.DataFrame, fault: str, start: int, end: int, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """The raw rows [start, end) of `raw` (positions; columns as the dataset's house files) with `fault` applied, and
    the fault's parameters. Needs one day of readings before `start`."""
    p = _params(fault, rng)
    if start < HISTORY:
        raise ValueError(f"a fault needs {HISTORY} steps (one day) of readings before it, got {start}")
    if not 0 < end - start <= len(raw) - start:
        raise ValueError("the fault window is empty or runs past the readings")
    m = raw.reset_index(drop=True).copy()
    rows = np.arange(start, end)
    n = end - start
    if fault == "falsified_under_report":
        for c in CURRENT_CH:
            m.loc[rows, c] = m.loc[rows, c].to_numpy(float) * p["gain"]
    elif fault == "meter_noise":
        r = np.random.default_rng(p["seed"])
        sg = p["sigma"]
        for c in CURRENT_CH:
            x = m.loc[rows, c].to_numpy(float)
            floor = 0.13 if c.startswith("I") else 30.0
            x = x + r.normal(0, sg, n) * np.abs(x) + r.normal(0, sg * floor, n)
            if c[0] in "IS":
                x = np.abs(x)
            m.loc[rows, c] = x
        for k in PH:
            pf = m.loc[rows, f"PF_{k}"].to_numpy(float)
            m.loc[rows, f"PF_{k}"] = np.clip(pf * (1 + r.normal(0, sg, n)) + r.normal(0, sg * .05, n), 0, 1)
    elif fault == "voltage_sensor_fault":
        for k in p["phases"]:
            u = m.loc[rows, f"U_{k}"].to_numpy(float)
            m.loc[rows, f"U_{k}"] = np.where(u > 1, u * p["factor"], u)
    elif fault == "falsified_replay":
        src = m[METER_CH].to_numpy(float)
        for i, t in enumerate(rows):
            src[t] = src[start - HISTORY + (i % HISTORY)]
        m.loc[rows, METER_CH] = src[rows]
    elif fault == "meter_frozen":
        m.loc[rows, METER_CH] = np.tile(m.loc[start - 1, METER_CH].to_numpy(float), (n, 1))
    elif fault == "meter_dropout":
        m.loc[rows, METER_CH] = np.nan
    if fault in ("falsified_under_report", "meter_noise"):
        sub = _recompute_totals(m.loc[rows, METER_CH].copy())
        if fault != "meter_noise":
            sub["PF_TOT"] = m.loc[rows, "PF_TOT"]             # gain faults scale P and S together
        m.loc[rows, ["P_TOT", "Q_TOT", "S_TOT", "PF_TOT"]] = sub[["P_TOT", "Q_TOT", "S_TOT", "PF_TOT"]].to_numpy()
    return m.iloc[start:end].reset_index(drop=True), p


__all__ = ["CURRENT_CH", "FAULTS", "HISTORY", "METER_CH", "inject"]
