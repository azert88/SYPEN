"""Overlays of raw rows: a fault injected by a visitor ("Try it"), written once and read by every reader of the house's
raw readings (the feeder, whose data the agent's checks and laws use, and the detector runtime), so both see the same
readings. An overlay holds only readings, never what was injected: that truth is kept by the replay service.

    <EMS_OVERLAY_DIR>/<overlay_id>/<node>.csv      a `timestamp` column (dataset local time) + raw dataset columns

Overlay ids sort by creation time (`inj-YYYYmmddTHHMMSS-xxxx`): on rows two overlays both touch, the newest wins.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd


class OverlayStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _files(self, node: str | None = None) -> list[Path]:
        if not self.root.exists():
            return []
        return sorted(self.root.glob(f"*/{node or '*'}.csv"), key=lambda p: (p.parent.name, p.name))

    def version(self) -> str:
        """Changes whenever an overlay is written: readers drop what they cached under another version."""
        files = self._files()
        return f"{len(files)}:{files[-1].parent.name if files else ''}:{sum(p.stat().st_size for p in files)}"

    def write(self, node: str, rows: pd.DataFrame, overlay_id: str) -> Path:
        if "timestamp" not in rows.columns:
            raise ValueError("overlay rows need a timestamp column")
        d = self.root / overlay_id
        d.mkdir(parents=True, exist_ok=True)
        out = d / f"{node}.csv"
        tmp = out.with_suffix(".tmp")
        rows.to_csv(tmp, index=False)
        os.replace(tmp, out)                 # a reader never sees half a file
        return out

    def clear(self) -> None:
        """Every overlay leaves the readings (a new stream starts from clean data)."""
        if self.root.exists():
            for d in self.root.iterdir():
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True)

    def apply(self, node: str, raw: pd.DataFrame) -> pd.DataFrame:
        """`raw` indexed by tz-aware time: rows of every overlay of `node` replace the matching timestamps (columns both
        hold), oldest overlay first so the newest wins."""
        files = self._files(node)
        if not files:
            return raw
        out = raw.copy()
        for f in files:
            ov = pd.read_csv(f)
            t = pd.DatetimeIndex(pd.to_datetime(ov.pop("timestamp")))
            ov.index = t.tz_localize(raw.index.tz) if t.tz is None and raw.index.tz is not None else t
            ov = ov[ov.index.isin(out.index)]
            cols = [c for c in ov.columns if c in out.columns]
            if len(ov) and cols:
                out.loc[ov.index, cols] = ov[cols].to_numpy()
        return out


def overlay_store(cfg: dict | None = None) -> OverlayStore | None:
    """The overlay store of this process (EMS_OVERLAY_DIR), or None when no overlay is configured."""
    d = os.environ.get("EMS_OVERLAY_DIR")
    return OverlayStore(Path(d)) if d else None


__all__ = ["OverlayStore", "overlay_store"]
