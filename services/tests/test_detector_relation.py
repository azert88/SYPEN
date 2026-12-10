"""The detector's in-meter relation S = V·I (report 4.3). A violated relation rules real events out in the agent, so its
tolerance must be learned on clean data, never a constant (found in the shared-lesson demo, 2026-11-08)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from energymind_services.detector.infer import relation_checks
from energymind_services.detector.train import relation_tolerance


def _frame(n: int, noise: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = {}
    for ph in ("l1", "l2", "l3"):
        v = 230 + rng.normal(0, 2, n)
        i = np.abs(rng.normal(5, 1, n))
        out[f"v_{ph}"], out[f"i_{ph}"] = v, i
        out[f"s_{ph}"] = v * i * (1 + rng.normal(0, noise, n))
    return pd.DataFrame(out)


def test_tolerance_is_the_clean_training_maximum_times_the_margin():
    f = _frame(1000, noise=0.002)
    tol = relation_tolerance([f], train_fraction=0.6, window=3, margin=2.0)
    head = f.iloc[:600]
    worst = max(((head[f"s_{ph}"] - head[f"v_{ph}"] * head[f"i_{ph}"]).abs() / (head[f"s_{ph}"].abs() + 1))
                .rolling(3).median().max() for ph in ("l1", "l2", "l3"))
    assert tol == round(2.0 * worst, 6)


def test_the_test_part_of_the_data_never_moves_the_tolerance():
    f = _frame(1000, noise=0.002)
    g = f.copy()
    g.loc[700:, "s_l1"] *= 1.5                       # a fault after the training slice
    assert relation_tolerance([f], train_fraction=0.6, window=3, margin=2.0) == \
        relation_tolerance([g], train_fraction=0.6, window=3, margin=2.0)


def test_relation_uses_the_tolerance_it_is_given():
    w = _frame(3, noise=0.0)
    w["s_l1"] *= 1.03                                # 3 % off on phase 1
    loose = {ch.check_id: ch.passed for ch in relation_checks(w, tolerance=0.05)}
    tight = {ch.check_id: ch.passed for ch in relation_checks(w, tolerance=0.01)}
    assert loose["s_equals_vi_l1"] is True and tight["s_equals_vi_l1"] is False
    assert tight["s_equals_vi_l2"] is True


def test_missing_phase_is_unsupported_not_passed():
    w = _frame(3, noise=0.0)
    w["v_l3"] = np.nan
    ch = {x.check_id: x for x in relation_checks(w, tolerance=0.05)}["s_equals_vi_l3"]
    assert ch.supported is False and ch.passed is None
