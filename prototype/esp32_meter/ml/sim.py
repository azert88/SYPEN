"""Physics-based simulator of the test bench: 5 V buck -> INA219 (0.1 ohm shunt) -> DC motor 130.

No public dataset matches this bench (INA219 + 5 V hobby motor, 10 Hz). So each session draws a
*different* motor and supply from realistic ranges, and the model has to learn the physics that
holds across all of them rather than one motor's numbers:

  * steady current  I = i0 * (1 + alpha (V_sup - 5)) * load(t) * thermal drift
  * inrush at power-on  (I_peak - I_ss) * exp(-t / tau)
  * voltage seen by the INA219  V = V_sup - R_src * I     (buck output, wires, shunt)
  * shaft-load events (finger on the shaft, friction): I x 1.1 .. 2.5, rare stalls up to x5
  * brush ripple + ADC noise, INA219 quantisation (0.1 mA, 4 mV), small offset
  * on/off periods (the +5 V -> VIN+ wire unplugged: V ~ 0, I ~ 0)

Real motor data comes from the public Zenodo recordings (zenodo_dc.py); recordings of the
physical bench are kept for the final test only (eval_bench.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import DT_S

I_LSB = 0.1    # mA
V_LSB = 0.004  # V


def _q(x, lsb):
    return np.round(x / lsb) * lsb


def simulate_session(rng: np.random.Generator, duration_s: float, sid: int) -> pd.DataFrame:
    n = int(duration_s / DT_S)
    t = np.arange(n) * DT_S

    # ---- one motor + supply, drawn per session --------------------------------------------
    i0 = rng.uniform(80, 300)            # no-load current at 5 V (mA)
    alpha = rng.uniform(0.05, 0.30)      # relative current change per volt
    peak = min(i0 * rng.uniform(4, 12), 2500.0)
    tau = rng.uniform(0.02, 0.15)        # inrush time constant (s)
    r_src = rng.uniform(0.15, 0.60)      # ohm between the buck regulation point and VIN-
    v_set = rng.uniform(4.85, 5.15)
    noise_rel = rng.uniform(0.01, 0.08)  # brush ripple seen by the ADC
    noise_abs = rng.uniform(0.3, 1.5)    # mA
    offset = rng.uniform(-1.0, 1.0)      # mA
    v_noise = rng.uniform(0.002, 0.008)  # V

    v_sup = (v_set + 0.015 * np.sin(2 * np.pi * t / rng.uniform(60, 300) + rng.uniform(0, 6.3))
             + np.cumsum(rng.normal(0, 0.0004, n)).clip(-0.03, 0.03))
    thermal = 1 + np.cumsum(rng.normal(0, 0.0008, n)).clip(-0.05, 0.05)

    # ---- on/off schedule: off 1-3 s, then a calm first run (used for calibration) ----------
    on = np.zeros(n, bool)
    phase = np.zeros(n)                  # time since power-on at each sample (s)
    calm_until = np.zeros(n, bool)       # no load event allowed (calibration window)
    k = int(rng.uniform(1, 3) / DT_S)
    first = True
    while k < n:
        dur = int((rng.uniform(8, 60) if first else rng.uniform(4, 120)) / DT_S)
        ph0 = rng.uniform(0, DT_S)
        end = min(k + dur, n)
        on[k:end] = True
        phase[k:end] = ph0 + np.arange(end - k) * DT_S
        if first:
            calm_until[k:min(k + int(5 / DT_S), n)] = True
            first = False
        k = end + int(rng.uniform(1, 30) / DT_S)

    # ---- shaft load events -------------------------------------------------------------------
    load = np.ones(n)
    for _ in range(rng.poisson(duration_s / 20)):
        s = rng.integers(0, n)
        d = int(rng.uniform(0.3, 6) / DT_S)
        m = rng.uniform(1.1, 2.5) if rng.random() > 0.05 else rng.uniform(3, 5)
        seg = slice(s, min(s + d, n))
        load[seg] = np.where(calm_until[seg], load[seg], m)
    load *= 1 + 0.03 * np.sin(2 * np.pi * t / rng.uniform(2, 10))

    i_ss = i0 * (1 + alpha * (v_sup - 5.0)) * load * thermal
    i_true = np.where(on, i_ss + np.maximum(peak - i_ss, 0) * np.exp(-phase / tau), 0.0)

    i_meas = i_true * (1 + noise_rel * rng.normal(0, 1, n)) + offset + noise_abs * rng.normal(0, 1, n)
    v_meas = np.where(on, v_sup - r_src * i_true / 1000.0 + v_noise * rng.normal(0, 1, n),
                      np.abs(rng.normal(0, 0.004, n)))

    return pd.DataFrame({
        "session": sid,
        "k": np.arange(n),
        "v": _q(v_meas, V_LSB),
        "i": _q(i_meas, I_LSB),
        "i_true": i_true,
        "load": np.where(on, load, 0.0),
        "source": "sim",
    })


def simulate(n_sessions: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.concat([simulate_session(rng, rng.uniform(180, 600), s) for s in range(n_sessions)],
                     ignore_index=True)
