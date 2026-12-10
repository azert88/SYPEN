"""The ML owner's hand-over folder as a plugin: which files and functions to call is declared in
configs/detector_runtime.yaml `plugin`, so a new delivery is a config change. Their code runs unchanged."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from ...settings import ROOT


class PluginError(ValueError):
    """The hand-over folder or the rows given to it do not match what the manifest declares."""


def _module(path: Path, name: str):
    if not path.exists():
        raise PluginError(f"the detector folder has no {path.name} ({path})")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class DetectorPlugin:
    def __init__(self, manifest: dict, tz: str, folder: Path):
        self.manifest, self.tz, self.folder = manifest, tz, folder
        missing = [f for f in (manifest["score"]["file"], manifest["feature_columns"]["file"]) if not (folder / f).exists()]
        if missing:
            raise PluginError(f"the detector folder {folder} has no {', '.join(missing)}")
        fc = manifest["feature_columns"]
        path = folder / fc["file"]
        if not path.exists():
            raise PluginError(f"the detector folder has no {fc['file']} ({path})")
        self.feature_columns: list[str] = list(json.loads(path.read_text(encoding="utf-8"))[fc["key"]])
        self.node_col, self.time_col = manifest["id_columns"]["node"], manifest["id_columns"]["time"]
        self.constant_run_id: str | None = manifest.get("constant_model_run_id")
        score = manifest["score"]
        self._score = getattr(_module(folder / score["file"], f"emd_plugin_{Path(score['file']).stem}"),
                              score["function"])
        self._explain = None

    @classmethod
    def load(cls, manifest: dict, tz: str, folder: Path | None = None) -> "DetectorPlugin":
        d = Path(folder or os.environ.get("EMS_DETECTOR_DIR") or manifest["dir"])
        return cls(manifest, tz, (d if d.is_absolute() else ROOT / d).resolve())

    def check(self, rows: pd.DataFrame) -> None:
        ids = [c for c in (self.node_col, self.time_col) if c not in rows.columns]
        if ids:
            raise PluginError(f"rows lack the id column(s) {', '.join(ids)}")
        missing = [c for c in self.feature_columns if c not in rows.columns]
        if missing:
            raise PluginError(f"rows lack {len(missing)} feature columns of the detector, e.g. {', '.join(missing[:5])}")

    def score(self, rows: pd.DataFrame) -> list[dict]:
        self.check(rows)
        return list(self._score(rows, ZoneInfo(self.tz))) if len(rows) else []

    def explain(self, rows: pd.DataFrame, methods: list[str]) -> list[dict]:
        if not methods or not len(rows):
            return []
        if self._explain is None:
            e = self.manifest["explain"]
            self._explain = getattr(_module(self.folder / e["file"], f"emd_plugin_{Path(e['file']).stem}"), e["function"])
        return list(self._explain(rows, tuple(methods)))


__all__ = ["DetectorPlugin", "PluginError"]
