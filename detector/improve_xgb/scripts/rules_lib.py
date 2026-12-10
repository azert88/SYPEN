"""EnergyMind v5 - shared hand rules (extracted from v4's triviality audit, scripts/23_injection_difficulty_audit.py).

Stage 1 of the v5 cascade. These are the SAME one-line-per-type rules used to measure triviality on v4: a
threshold or an equality on the raw meter / transformer / reference channels, no learning, no fitting. The cascade
accepts a rule's decision directly for the few types where it is near-perfect (see 01_cascade.py), instead of
spending the Qdrant query and the ML call on cases a threshold already settles.
"""
import numpy as np
import pandas as pd

from common import D_INJ, D_REF, HOUSES, METER_CH, TYPE_A  # noqa: F401 (TYPE_A used by rules())

DAY = 96


def load_raw():
    """house meter + transformer meter + references, per house, on the full year."""
    tm = pd.read_parquet(D_INJ / "transformer_meter.parquet")
    out = {}
    for h in HOUSES:
        m = pd.read_parquet(D_INJ / "measured" / f"{h}.parquet")
        r = pd.read_csv(D_REF / f"{h}.csv", parse_dates=["timestamp"])
        out[h] = m.merge(r, on="timestamp").merge(tm, on="timestamp")
    return out


def rules(d, h, kwp):
    """One hand-written rule per anomaly type, on the raw channels only. This is the Wu & Keogh triviality test:
    every rule below is a threshold or an equality on one or two channels, with no model and no fitting."""
    P = d.P_TOT.to_numpy(float)
    E = P * 0.25 / 1000.0                                      # kWh/step as the HOUSE meter reports it
    chk = d.check_meter_energy_kwh.to_numpy(float)
    U = d[["U_1", "U_2", "U_3"]].to_numpy(float)
    M = d[METER_CH].to_numpy(float)
    live = ~np.isnan(M).any(1) & (np.nanmax(np.abs(M), axis=1) > 1.0)
    R = {}

    # --- erasure / structural faults: equality and missingness
    R["meter_dropout"] = np.isnan(P)
    same = np.r_[False, (M[1:] == M[:-1]).all(1)] & live
    R["meter_frozen"] = same
    rep = np.zeros(len(P), bool)
    rep[DAY:] = (M[DAY:] == M[:-DAY]).all(1) & live[DAY:] & ~same[DAY:]
    R["falsified_replay"] = rep
    # A meter that reports nothing is a dropout, not an outage: without `~isnan(P)` this rule flags every missing
    # step and its precision collapses, which would understate how trivial an outage really is.
    R["localized_grid_outage"] = (~np.isnan(P)) & (P <= 1.0) & (np.nanmax(np.where(np.isnan(U), 0, U), axis=1) < 100)

    # --- network events: a threshold on one transformer channel
    R["sustained_undervoltage"] = d.transformer_U_pu.to_numpy(float) < 0.92
    R["transformer_overload"] = d.transformer_loading_percent.to_numpy(float) > 100.0

    # --- voltage sensor: the three phases disagree with each other
    with np.errstate(invalid="ignore"):
        Uz = np.where(np.isnan(U), np.nan, U)
        sp = np.nanmax(Uz, axis=1) / np.maximum(np.nanmin(Uz, axis=1), 1.0)
    R["voltage_sensor_fault"] = (sp > 1.03) & (np.nanmax(np.where(np.isnan(U), 0, U), axis=1) > 100)

    # --- gain faults: the house meter and the reference meter disagree over 24 h
    s = pd.Series(E)
    c = pd.Series(chk)
    a = s.rolling(DAY, min_periods=48).sum()
    b = c.rolling(DAY, min_periods=48).sum()
    ratio = (a / b.where(b > 0.2)).to_numpy()
    R["falsified_under_report"] = ratio < 0.80
    R["meter_bias_current"] = np.abs(ratio - 1) > 0.05
    R["meter_drift"] = np.abs(ratio - 1) > 0.05               # the same rule: one threshold cannot split the family
    R["meter_noise"] = (s / c.where(c > 0.02)).rolling(DAY, min_periods=48).std().to_numpy() > 0.08

    # --- equipment, PV houses only
    if h in TYPE_A:
        irr = d.irradiance_w_m2.to_numpy(float)
        tmod = d.module_temp_c.to_numpy(float)
        theory = irr / 1000.0 * (1 + -0.004 * (tmod - 25)) * 0.82 * kwp * 1000.0
        ok = theory > 300
        num = pd.Series(np.where(ok, d.P_PV_W.to_numpy(float), np.nan)).rolling(DAY, min_periods=8).sum()
        den = pd.Series(np.where(ok, theory, np.nan)).rolling(DAY, min_periods=8).sum()
        R["pv_partial_shading"] = (num / den.where(den > 500)).to_numpy() < 0.80
        soc = d.battery_soc_percent.to_numpy(float)
        R["battery_charge_failure"] = (theory > 800) & (d.battery_charge_power_w.to_numpy(float) < 50) & (soc < 95)
        R["battery_discharge_failure"] = ((d.backup_load_demand_w.to_numpy(float) > 100) & (soc > 20)
                                          & (d.battery_discharge_power_w.to_numpy(float) < 50) & (irr < 50))
    else:
        for l in ("pv_partial_shading", "battery_charge_failure", "battery_discharge_failure"):
            R[l] = np.zeros(len(P), bool)
    return {k: np.nan_to_num(v.astype(float)).astype(bool) for k, v in R.items()}