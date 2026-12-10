"""Meter model from the published WPuQ calibration (meter_calibration.json): a static gain error plus noise.

Used for meters the dataset does not publish a measured view of (the transformer's upstream meter): a true value from
the power flow goes through the same error model as the houses' meters, seeded by the meter id.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def _seed(*parts: str) -> int:
    return int.from_bytes(hashlib.sha256("|".join(parts).encode()).digest()[:8], "little")


@dataclass(frozen=True)
class MeterModel:
    sigma_u: float      # relative voltage noise
    sigma_i: float      # relative current / power noise
    sigma_pf: float
    gain_sd: float      # static gain error, standard deviation

    @classmethod
    def from_calibration(cls, cfg: dict) -> "MeterModel":
        path = Path(cfg["layout"]["root_abs"]) / cfg["layout"]["meter_calibration"]
        g = json.loads(path.read_text(encoding="utf-8"))["global_model"]
        return cls(sigma_u=g["sigma_u"], sigma_i=g["sigma_i"], sigma_pf=g["sigma_pf"], gain_sd=g["gain_sd"])

    def apply(self, true: pd.Series, *, meter_id: str, quantity: str) -> pd.Series:
        """quantity: 'v' (voltage) or 'p' / 'q' / 'i' (power-like)."""
        sigma = self.sigma_u if quantity == "v" else self.sigma_i
        rng = np.random.default_rng(_seed(meter_id, quantity))
        gain = 1.0 + rng.normal(0.0, self.gain_sd)
        noise = rng.normal(0.0, sigma, size=len(true))
        return pd.Series(true.to_numpy(float) * gain * (1.0 + noise), index=true.index, name=true.name)
