"""Operator-facing text (explanation template, action rationale) per language, from configs/locales/<lang>.yaml.

No fact lives here: every number, identifier and cause in a text comes from the investigation's evidence.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "configs" / "locales"
REQUIRED = {"labels", "template", "rationale"}


def available() -> list[str]:
    d = Path(os.environ.get("EM_LOCALES_DIR") or DEFAULT_DIR)
    return sorted(p.stem for p in d.glob("*.yaml"))


@lru_cache(maxsize=8)
def load_locale(language: str) -> dict:
    d = Path(os.environ.get("EM_LOCALES_DIR") or DEFAULT_DIR)
    path = d / f"{language}.yaml"
    if not path.exists():
        raise ValueError(f"template language {language!r} not available (supported: {available()})")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = REQUIRED - set(data)
    if missing:
        raise ValueError(f"locale {language}: missing sections {sorted(missing)}")
    return data
