"""The v4 detector's features for ONE house: the teammate's features_lib (v4's features, with the reference readings)
then their causal duration features (dur_features), exactly as improve_xgb's Detector.featurize does."""
from __future__ import annotations

import pandas as pd

from dur_features import add_duration_features
from features_lib import MIN_HISTORY_STEPS
from features_lib import build_single_house_features as _base

NEEDS_REFS = True


def build_single_house_features(m: pd.DataFrame, tm: pd.DataFrame, house_id: str = "house", pv_kwp: float | None = None,
                                refs: pd.DataFrame | None = None) -> pd.DataFrame:
    return add_duration_features(_base(m, tm, house_id, pv_kwp=pv_kwp, refs=refs))


__all__ = ["MIN_HISTORY_STEPS", "NEEDS_REFS", "build_single_house_features"]
