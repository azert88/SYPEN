"""Configuration files of the services package (configs/*.yaml). Paths in them are relative to the package root."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
# this package's measured studies (never hard-code elsewhere); the image sets EMS_RESULTS_DIR=/data/results (the volume)
RESULTS_DIR = Path(os.environ.get("EMS_RESULTS_DIR") or ROOT.parent / "results" / "services")


def load_yaml(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


UNION_KEYS = {"never_read"}      # a child may add to these lists, never drop the base's entries (R10)


def _merge(base: dict, over: dict) -> dict:
    """Dicts merge key by key; anything else (lists, scalars) is replaced by the child's value, except UNION_KEYS."""
    out = dict(base)
    for k, v in over.items():
        if k in UNION_KEYS and isinstance(v, list) and isinstance(out.get(k), list):
            out[k] = [*out[k], *(x for x in v if x not in out[k])]
        else:
            out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = cfg.pop("extends", None)         # a source's config states only what differs from the one it extends
    return _merge(_read_config(path.parent / parent), cfg) if parent else cfg


@lru_cache(maxsize=4)
def load_dataset_config(path: str | None = None) -> dict:
    p = Path(path or os.environ.get("EMS_DATASET_CONFIG") or CONFIGS / "dataset.yaml")
    cfg = _read_config(p)
    root = Path(os.environ.get("EMS_DATA_ROOT") or cfg["layout"]["root"])
    cfg["layout"]["root_abs"] = str(root if root.is_absolute() else ROOT / root)
    return cfg


def calibration_dir(cfg: dict) -> Path:
    """Where the thresholds and tolerances learned on this source live: one directory per source, so a source never
    borrows another's."""
    d = Path((cfg.get("calibration") or {}).get("dir") or "data/work/calibration")
    return d if d.is_absolute() else ROOT / d


def measured_path(cfg: dict) -> Path:
    """The wide measurement table a source declares: EMS_MEASURED_PATH, else `measured.path` (relative to the package root)."""
    raw = os.environ.get("EMS_MEASURED_PATH") or (cfg.get("measured") or {}).get("path")
    if not raw:
        raise ValueError("measured.path is not set (and EMS_MEASURED_PATH is empty)")
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p
