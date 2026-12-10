"""Physical-law engine (ours): checks the laws of physics_laws.md on any node context (contract 2.2.0).

Reads only a `NodeContext` and measured series. The published SimBench feeder and dataset enter only through
the services' `lawdata/adapters.py`, so any topology the graph service sends is handled by the same code.
This package needs nothing from `energymind_services`: its law configuration (`laws.yaml`) ships inside it.
"""
from __future__ import annotations

from pathlib import Path

import yaml

LAWS_YAML = Path(__file__).resolve().parent / "laws.yaml"


def load_law_params() -> dict:
    """The law engine's settings (how tolerances are learned, the declared bounds, the symptom screen)."""
    return yaml.safe_load(LAWS_YAML.read_text(encoding="utf-8"))
