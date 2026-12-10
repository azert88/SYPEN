"""Sun elevation (NOAA general solar position approximation, accuracy ~0.5 degree): enough to tell night from day."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd


def sun_elevation(lat_deg: float, lon_deg: float, times: pd.DatetimeIndex) -> np.ndarray:
    """Elevation in degrees for timezone-aware `times`."""
    t = times.tz_convert("UTC")
    doy = t.dayofyear.to_numpy(dtype=float)
    hour = (t.hour + t.minute / 60 + t.second / 3600).to_numpy(dtype=float)
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                       - 0.040849 * np.sin(2 * g))
    true_solar_min = hour * 60 + eqtime + 4 * lon_deg
    ha = np.radians(true_solar_min / 4 - 180)
    lat = np.radians(lat_deg)
    cos_zen = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    return 90 - np.degrees(np.arccos(np.clip(cos_zen, -1, 1)))


def sun_elevation_deg(lat_deg: float, lon_deg: float, when: datetime) -> float:
    if when.tzinfo is None:
        raise ValueError("timezone-aware time required")
    return float(sun_elevation(lat_deg, lon_deg, pd.DatetimeIndex([when.astimezone(timezone.utc)]))[0])
