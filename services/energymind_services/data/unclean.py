"""The spans of a clean view that are not clean (layout.unclean_windows, v4): calibration never samples a window that
overlaps one. A source that declares none is clean everywhere."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class UncleanSpans:
    def __init__(self, starts: np.ndarray, ends: np.ndarray):
        order = np.argsort(starts)
        self.starts, self.ends = starts[order], ends[order]
        self.max_len = (self.ends - self.starts).max() if len(starts) else np.timedelta64(0, "ns")

    @classmethod
    def of(cls, cfg: dict) -> "UncleanSpans":
        rel = cfg["layout"].get("unclean_windows")
        if not rel:
            return cls(np.array([], "datetime64[ns]"), np.array([], "datetime64[ns]"))
        df = pd.read_csv(Path(cfg["layout"]["root_abs"]) / rel)
        tz = cfg["grid"]["timezone"]
        conv = lambda s: pd.DatetimeIndex(pd.to_datetime(s)).tz_localize(tz).tz_convert("UTC").tz_localize(None)  # noqa: E731
        return cls(conv(df["start"]).to_numpy("datetime64[ns]"), conv(df["end"]).to_numpy("datetime64[ns]"))

    def overlaps(self, a, b) -> bool:
        """True when [a, b) overlaps an unclean span (a, b: timestamps, tz-aware or UTC-naive)."""
        if not len(self.starts):
            return False
        a, b = (pd.Timestamp(x) for x in (a, b))
        a = (a.tz_convert("UTC").tz_localize(None) if a.tz is not None else a).to_datetime64()
        b = (b.tz_convert("UTC").tz_localize(None) if b.tz is not None else b).to_datetime64()
        hi = int(np.searchsorted(self.starts, b, "left"))           # spans starting before b
        lo = int(np.searchsorted(self.starts, a - self.max_len, "left"))
        return bool((self.ends[lo:hi] > a).any())

    def __len__(self) -> int:
        return len(self.starts)


__all__ = ["UncleanSpans"]
