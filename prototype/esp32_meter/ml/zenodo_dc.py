"""Real brushed-DC-motor recordings: F.A.I.R. open dataset of brushed DC motor faults (Zenodo 4314249,
CC BY 4.0). A new small DC motor in a stress test: 3 V, then 5 V (warm-up 26 -> 71 C), stopped,
restarted at 3 V, then 5 V again. 2 s snapshots of current + voltage at 51.2 kHz, about every 4.4 s.

Each snapshot is brought to what the ESP32 sees: every 100 ms, the mean of the last 68 ms
(INA219 averaging 128 conversions).

Sessions:  A = "01-Start 3V" + "02-Change 5V"     B = "03-Re_start 3V" + "04-Change 5V"
"""
from __future__ import annotations

import glob
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "public" / "zenodo_dc" / "x"
FS = 51200
TICK = int(0.1 * FS)      # 100 ms
AVG = int(0.068 * FS)     # INA219 averaging window
FOLDERS = {"01-Start 3V": "A", "02-Change 5V": "A", "03-Re_start 3V": "B", "04-Change 5V": "B"}


def load(cache: Path | None = ROOT / "data" / "public" / "zenodo_dc" / "zenodo_10hz.csv") -> pd.DataFrame:
    if cache is not None and cache.exists():
        return pd.read_csv(cache)
    rows = []
    for folder, sess in FOLDERS.items():
        for snap, f in enumerate(sorted(glob.glob(str(DIR / folder / "*.hdf5")))):
            with h5py.File(f, "r") as h:
                d = h["open_DC_motor"]
                chans = [c.decode() if isinstance(c, bytes) else str(c) for c in d.attrs["Channels"]]
                a = d[:]
            i_raw, v_raw = a[:, chans.index("Current")], a[:, chans.index("Voltage")]
            stamp = Path(f).stem.split("_")[1:7]           # 2020 12 02 17 25 04
            t0 = pd.Timestamp(f"{stamp[0]}-{stamp[1]}-{stamp[2]} {stamp[3]}:{stamp[4]}:{stamp[5]}")
            for k, end in enumerate(range(TICK, len(i_raw) + 1, TICK)):
                rows.append((sess, folder, snap, t0 + pd.Timedelta(seconds=0.1 * k), k,
                             float(v_raw[end - AVG:end].mean()), float(i_raw[end - AVG:end].mean())))
    df = pd.DataFrame(rows, columns=["session", "folder", "snapshot", "time", "k", "v", "i"])
    if cache is not None:
        df.to_csv(cache, index=False)
    return df


if __name__ == "__main__":
    d = load()
    print(d.groupby(["session", "folder"]).agg(snapshots=("snapshot", "nunique"), samples=("v", "size"),
                                               v_mean=("v", "mean"), i_mean=("i", "mean"), i_std=("i", "std")))


# ----------------------------------------------------------------------------------------------
# Rows for the ESP32 model. Snapshots are only 2 s long, so each one is treated on its own:
# its first 9 samples fill the 1 s window, the next 11 are scored (motor running: t_on = 100).
# Snapshots with the motor off, and the one right after (restart transient), are left out.
# The one right BEFORE a stop is kept but flagged near_stop: in this stress test the current
# collapses there while the voltage is still applied (a real motor fault, not normal operation).
# The current channel is read as amperes and converted to mA (only ratios matter to the model;
# the unit only affects the "motor running" test, ref >= 20 mA).
def feature_rows(df: pd.DataFrame, v_on: float, cal_samples: int) -> pd.DataFrame:
    from features import FEATURES, T_ON_CAP, WIN
    out = []
    for sess, g in df.groupby("session", sort=True):
        g = g.sort_values(["folder", "snapshot", "k"])
        snaps = [s.sort_values("k") for _, s in g.groupby(["folder", "snapshot"], sort=True)]
        on_snap = [bool((s["v"] >= v_on).all()) for s in snaps]
        # calibration: the first `cal_samples` samples of fully-running snapshots (honest)
        cal_v, cal_i, cal_snaps = [], [], set()
        for j, s in enumerate(snaps):
            if on_snap[j]:
                take = s.iloc[: cal_samples - len(cal_v)]
                cal_v += list(take["v"]); cal_i += list(take["i"] * 1000.0); cal_snaps.add(j)
            if len(cal_v) >= cal_samples:
                break
        si = sv = 0.0
        for a, b in zip(cal_i, cal_v):   # sequential sums, as on the ESP32
            si += a; sv += b
        i_cal, v_cal = si / cal_samples, sv / cal_samples
        order = 0
        for j, s in enumerate(snaps):
            if not on_snap[j] or (j > 0 and not on_snap[j - 1]):
                continue
            v = s["v"].to_numpy(np.float64); i = s["i"].to_numpy(np.float64) * 1000.0
            for k in range(WIN - 1, len(v)):
                w = v[k - WIN + 1:k + 1]
                tot = w[0]
                for x in w[1:]:
                    tot = tot + x
                mean = tot / WIN
                f = [T_ON_CAP, v[k] - v[k - 1], v[k] - v_cal, mean - v_cal, w.min() - v_cal, v[k] - mean]
                near_stop = j + 1 < len(snaps) and not on_snap[j + 1]
                out.append([sess, j, order, j in cal_snaps, near_stop, k, *np.float32(f), i[k], i_cal, v_cal, i[k] / i_cal])
            order += 1
    cols = ["session", "snapshot", "order", "is_cal", "near_stop", "k", *FEATURES, "i", "i_cal", "v_cal", "y"]
    return pd.DataFrame(out, columns=cols)
