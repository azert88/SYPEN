"""The channel map is data (configs/dataset.yaml `channels`), not code. The OLD_* values below are copied from the
hard-coded map this registry replaced, so the guard does not depend on the code under test."""
from __future__ import annotations

import pandas as pd
import pytest

from energymind_services.data.channels import ChannelRegistry
from energymind_services.data.feeder_data import FeederData
from energymind_services.settings import load_dataset_config

CFG = load_dataset_config()

OLD_CANONICAL = {
    "v_l1": "U_1", "v_l2": "U_2", "v_l3": "U_3",
    "i_l1": "I_1", "i_l2": "I_2", "i_l3": "I_3",
    "p_l1": "P_1", "p_l2": "P_2", "p_l3": "P_3",
    "q_l1": "Q_1", "q_l2": "Q_2", "q_l3": "Q_3",
    "s_l1": "S_1", "s_l2": "S_2", "s_l3": "S_3",
    "pf_l1": "PF_1", "pf_l2": "PF_2", "pf_l3": "PF_3",
    "p": "P_TOT", "q": "Q_TOT", "s": "S_TOT", "pf": "PF_TOT",
    "pv": "P_PV_W",
}
OLD_DERIVED = {"v": ("v_l1", "v_l2", "v_l3"), "i": ("i_l1", "i_l2", "i_l3")}


def old_canonical_frame(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=raw.index)
    for canon, col in OLD_CANONICAL.items():
        if col in raw.columns:
            out[canon] = raw[col].astype(float)
    out["v"] = out[list(OLD_DERIVED["v"])].mean(axis=1)
    out["i"] = out[list(OLD_DERIVED["i"])].sum(axis=1)
    return out


def test_default_registry_equals_the_old_map():
    reg = ChannelRegistry.from_config(CFG)
    assert {n: s.column for n, s in reg.specs.items()} == OLD_CANONICAL
    assert reg.derived == OLD_DERIVED


def test_frame_is_identical_to_the_old_canonical_frame():
    raw = pd.read_csv(FeederData.measured_path(CFG, "house_02"), nrows=500,
                      parse_dates=["timestamp"]).set_index("timestamp")
    pd.testing.assert_frame_equal(ChannelRegistry.from_config(CFG).frame(raw), old_canonical_frame(raw))


def test_unmapped_columns_are_dropped_and_listed_as_unused():
    reg = ChannelRegistry.from_config(CFG)
    out = reg.frame(pd.DataFrame({"U_1": [230.0], "app_fridge_W": [1.0], "engineered_x": [3.0]}))
    assert list(out.columns) == ["v_l1"]
    assert reg.is_unused("app_fridge_W") and reg.is_unused("P_load_W") and not reg.is_unused("U_1")


def test_scale_and_kind_are_applied():
    cfg = {"channels": {"map": {"soc": {"column": "battery_soc_percent", "channel": "soc", "phase": "total",
                                        "unit": "1", "kind": "instantaneous", "scale": 0.01}}, "derived": {}}}
    reg = ChannelRegistry.from_config(cfg)
    out = reg.frame(pd.DataFrame({"battery_soc_percent": [50.0, None]}))
    assert out["soc"].iloc[0] == 0.5 and pd.isna(out["soc"].iloc[1])
    assert reg.specs["soc"].kind == "instantaneous" and reg.specs["soc"].unit == "1"


def test_a_derived_column_needs_all_of_its_parts():
    reg = ChannelRegistry.from_config(CFG)
    out = reg.frame(pd.DataFrame({"U_1": [230.0], "U_2": [231.0]}))          # no U_3
    assert "v" not in out.columns


@pytest.mark.parametrize("field, value", [("unit", "bananas"), ("phase", "L9")])
def test_a_bad_unit_or_phase_is_refused_at_load(field, value):
    entry = {"column": "battery_soc_percent", "channel": "soc", "phase": "total", "unit": "1", field: value}
    with pytest.raises(ValueError, match="soc"):
        ChannelRegistry.from_config({"channels": {"map": {"soc": entry}, "derived": {}}})
