"""Features shared by training (Python) and the ESP32 (firmware/sypen_meter/sypen_detector.h).

The model only sees the BUS VOLTAGE measured by the INA219 (plus the calibration constants).
The voltage is the physical quantity a fraudster cannot rewrite in the meter's register: the
current/energy the meter *reports* is never a model input, so a falsified reading cannot pull
the reference along with it.

Every definition here must stay identical to the C++ in sypen_detector.h. firmware/host_test
replays sessions through the C++ code and checks it gives the same numbers.
"""
from __future__ import annotations

import numpy as np

DT_S = 0.1            # one sample every 100 ms (10 Hz)
WIN = 10              # 1 s window
V_ON = 1.5            # bus voltage above this = motor powered (off reads ~0 V; real data runs at 3 V)
T_ON_CAP = 100        # t_on saturates at 10 s
CAL_START_TON = 5     # calibration starts 0.5 s after power-on (skip inrush)
CAL_SAMPLES = 30      # 3 s of honest readings

# Only voltages RELATIVE to the calibration are used: the absolute level differs from one
# buck/motor to another and made the model invent load that was not there.
# The four relative features are 0 while the motor is off (t_on == 0).
FEATURES = [
    "t_on",           # samples since the motor got power (0 = off, capped at 100)
    "dv1",            # v - v[k-1]
    "v_minus_vcal",   # v - v_cal: a voltage drop since calibration hints at extra current
    "vmean_minus_vcal",  # mean of the last 10 samples - v_cal
    "vmin_minus_vcal",   # min of the last 10 samples - v_cal
    "v_minus_vmean",  # v - mean of the last 10 samples
]


def t_on_series(v: np.ndarray) -> np.ndarray:
    """Samples since the bus voltage went above V_ON (1 on the first powered sample)."""
    out = np.zeros(len(v), dtype=np.int32)
    c = 0
    for k, x in enumerate(v):
        c = min(c + 1, T_ON_CAP) if x >= V_ON else 0
        out[k] = c
    return out


def compute_features(v: np.ndarray, v_cal: float) -> np.ndarray:
    """(n, 8) float32 matrix. History before the first sample is 0 V (board just booted)."""
    v = np.asarray(v, dtype=np.float64)
    n = len(v)
    vp = np.concatenate([np.zeros(WIN - 1), v])          # vp[k + WIN-1] == v[k]
    w = np.lib.stride_tricks.sliding_window_view(vp, WIN)  # row k = [v[k-9] .. v[k]]
    s = w[:, 0].copy()
    for j in range(1, WIN):                                # sequential sum, same order as C
        s = s + w[:, j]
    mean = s / WIN
    ton = t_on_series(v)
    on = ton > 0
    x = np.empty((n, len(FEATURES)), dtype=np.float64)
    x[:, 0] = ton
    x[:, 1] = v - w[:, WIN - 2]
    x[:, 2] = np.where(on, v - v_cal, 0.0)
    x[:, 3] = np.where(on, mean - v_cal, 0.0)
    x[:, 4] = np.where(on, w.min(axis=1) - v_cal, 0.0)
    x[:, 5] = np.where(on, v - mean, 0.0)
    return x.astype(np.float32)


def calibrate(v: np.ndarray, i: np.ndarray) -> tuple[float, float, int] | None:
    """Same rule as the firmware: the first 30 samples with t_on >= 5 in the first powered
    period. Returns (i_cal_mA, v_cal_V, index of the last calibration sample) or None."""
    ton = t_on_series(np.asarray(v, dtype=np.float64))
    si = sv = 0.0
    cnt = 0
    for k in range(len(v)):
        if ton[k] >= CAL_START_TON:
            si += float(i[k])
            sv += float(v[k])
            cnt += 1
            if cnt == CAL_SAMPLES:
                return si / CAL_SAMPLES, sv / CAL_SAMPLES, k
        elif cnt > 0:              # power lost during calibration: start again
            si = sv = 0.0
            cnt = 0
    return None
