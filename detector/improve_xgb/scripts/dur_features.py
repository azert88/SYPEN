"""improve_xgb step 1 - duration and dynamics features for out-of-norm signals. Causal: every value at step t uses
only steps <= t of the SAME house, computed on the house's continuous yearly series before any split.

The out-of-norm thresholds were fixed by looking at the TRAINING split only (00 run, see report):
  transformer loading: normal p99 = 52.6 %, overload median 103.6 %, busy-but-normal day 90.8-99.4 %   -> > 90, > 100
  transformer / house voltage: normal p1 = 1.012 pu, undervoltage median 0.910, legal shallow dip median 0.938,
  short sag 0.856-0.911                                                                            -> < 0.97, < 0.92
  meter data missing (P_TOT is NaN)
For each flag: the number of consecutive out-of-norm steps up to t (dur_run_*), and the age of the current episode
tolerating a one-step gap (dur_epi_*). For loading and voltage: the slope over 1 and 4 steps (dur_d1_*, dur_d4_*)
and the most extreme value reached since the episode began (dur_ext_*), which is what separates a deep sustained
undervoltage from a shallow legal dip - duration alone cannot, the two last equally long by construction.
"""
import numpy as np
import pandas as pd

CAP = 672                                   # 7 days: run lengths are capped so a week-long state is not "special"
FLAGS = {
    "load_gt100": ("transformer_loading_percent", ">", 100.0),
    "load_gt90": ("transformer_loading_percent", ">", 90.0),
    "tU_lt097": ("transformer_U_pu", "<", 0.97),
    "tU_lt092": ("transformer_U_pu", "<", 0.92),
    "hU_lt097": ("U_pu", "<", 0.97),
    "hU_lt092": ("U_pu", "<", 0.92),
    "p_nan": ("P_TOT", "nan", None),
}
EXTREMES = {"tU_lt097": ("transformer_U_pu", "min"), "hU_lt097": ("U_pu", "min"),
            "load_gt90": ("transformer_loading_percent", "max")}
SLOPES = ["transformer_loading_percent", "transformer_U_pu", "U_pu"]


def run_length(flag):
    """consecutive True values ending at each step (0 where flag is False)."""
    f = flag.astype(np.int64)
    c = np.cumsum(f)
    base = np.maximum.accumulate(np.where(f == 0, c, 0))
    return c - base


def episode_extreme(x, open_, how):
    start = open_ & ~np.r_[False, open_[:-1]]
    gid = np.cumsum(start)
    s = pd.Series(np.where(open_, x, np.nan))
    ext = s.groupby(gid).cummin() if how == "min" else s.groupby(gid).cummax()
    return np.where(open_, ext.to_numpy(), np.nan)


def _one_house(d):
    out = {}
    opened = {}
    for name, (col, op, thr) in FLAGS.items():
        x = d[col].to_numpy(np.float64)
        if op == "nan":
            flag = np.isnan(x)
        else:
            with np.errstate(invalid="ignore"):
                flag = (x > thr) if op == ">" else (x < thr)
            flag = flag & ~np.isnan(x)
        prev = np.r_[False, flag[:-1]]
        open_ = flag | prev                              # one-step gap tolerance, causal
        opened[name] = open_
        out[f"dur_run_{name}"] = np.minimum(run_length(flag), CAP)
        out[f"dur_epi_{name}"] = np.minimum(run_length(open_), CAP)
    for name, (col, how) in EXTREMES.items():
        out[f"dur_ext_{name}"] = episode_extreme(d[col].to_numpy(np.float64), opened[name], how)
    for col in SLOPES:
        x = d[col].to_numpy(np.float64)
        out[f"dur_d1_{col}"] = x - np.r_[np.nan, x[:-1]]
        out[f"dur_d4_{col}"] = x - np.r_[np.full(4, np.nan), x[:-4]]
    return pd.DataFrame(out, index=d.index)


def add_duration_features(X):
    """hook for harness.build_data(extra=...): X holds all 13 houses, each a continuous, time-ordered year."""
    parts = []
    for _, d in X.groupby("house_id", sort=False):
        assert d.timestamp.is_monotonic_increasing
        parts.append(_one_house(d))
    F = pd.concat(parts).loc[X.index]
    return pd.concat([X, F.astype(np.float32)], axis=1)


DUR_COLUMNS = ([f"dur_run_{n}" for n in FLAGS] + [f"dur_epi_{n}" for n in FLAGS]
               + [f"dur_ext_{n}" for n in EXTREMES] + [f"dur_d1_{c}" for c in SLOPES] + [f"dur_d4_{c}" for c in SLOPES])
