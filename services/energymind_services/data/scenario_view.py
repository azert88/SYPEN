"""The measured view of a scenario set (its measured/ tree ONLY): what a stand-in service may mount.
The labels/ tree is never opened here (tests/test_isolation.py)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .feeder_data import FeederData


def load_measured(data: FeederData, set_dir: Path) -> FeederData:
    mdir = Path(set_dir) / "measured"
    frames = {p.stem: pd.read_parquet(p) for p in mdir.glob("house_*.parquet")}
    up = pd.read_parquet(mdir / "upstream.parquet")
    view = data.with_frames(frames, {c: up[c] for c in up.columns})
    view.opened_files = [*data.opened_files, *sorted(mdir.glob("*.parquet"))]
    return view
