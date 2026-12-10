"""Contract 2.4.0 (additive, 2026-11-13): the detector's whole catalogue has causes. Transformer overload (grid), PV
underperformance and battery charge/discharge failures (new family `asset`: a real fault of the customer's own
equipment, the data are good), five laws that can speak to them, the battery's capacity on the asset, and the symptom
screen's findings on the law report."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

import energymind_contracts as c
from energymind_contracts.law_catalog import LAWS, law_requirements
from test_contracts_v2 import action, hyp, load, proposal_data

EX = Path(__file__).resolve().parents[1] / "examples"
NEW_LAWS = ("L14_battery_energy_balance", "L15_charge_availability", "L16_backup_supply", "L17_pv_neighbours",
            "L18_data_completeness")


def test_version_is_2_4():
    assert tuple(map(int, c.CONTRACT_VERSION.split("."))) >= (2, 4, 0)      # 2.5.0 is additive


def test_the_new_causes_and_their_families():
    fam = c.HYPOTHESIS_FAMILY
    assert fam["transformer_overload"] == "grid"
    assert {fam[k] for k in ("pv_underperformance", "battery_charge_failure", "battery_discharge_failure")} == {"asset"}
    assert {"transformer_overload", "pv_underperformance", "battery_charge_failure",
            "battery_discharge_failure"} <= {h.value for h in c.HypothesisKind}


@pytest.mark.parametrize("repair", ["quarantine_channel", "advisory_estimate"])
def test_no_data_repair_while_an_asset_cause_is_open(repair):
    base = c.Proposal.model_validate(load("20_proposal"))
    d = proposal_data(hypotheses=[hyp("battery_charge_failure"), hyp("sensor_bias", channel="v")],
                      proposed_actions=[action(base, repair)])
    with pytest.raises(ValidationError, match="asset"):
        c.Proposal.model_validate(d)


def _ctx(node_channels, boundary_channels=("v", "p", "q"), **asset) -> c.NodeContext:
    ch = lambda name, unit="W": c.MeasuredChannel(channel=name, phase="total", unit=unit)  # noqa: E731
    node = c.NodeMeter(meter_id="meter:h1", location=c.MeterLocation(asset_id="h1"),
                       channels=[ch(n) for n in node_channels])
    bm = c.NodeMeter(meter_id="meter:T", location=c.MeterLocation(bus_id="b0", branch_id="t0"),
                     channels=[ch(n, "1" if n == "loading" else "W") for n in boundary_channels])
    return c.NodeContext(asset=c.NodeAsset(asset_id="h1", asset_type="house", **asset), meters=[node, bm],
                         boundary=c.Boundary(meter_id="meter:T", zone_members=["h1"]))


def test_the_new_laws_are_in_the_catalogue_and_name_what_they_need():
    assert set(NEW_LAWS) <= set(LAWS)
    req = law_requirements(_ctx(["v", "p"]))
    for law in ("L14_battery_energy_balance", "L15_charge_availability", "L16_backup_supply"):
        assert any("soc" in m for m in req[law][0]), law
    assert any("battery_kwh" in m for m in req["L14_battery_energy_balance"][0])
    assert any("pv" in m for m in req["L17_pv_neighbours"][0])
    assert req["L18_data_completeness"][0] == []                       # any channel of the node's meter will do


def test_battery_laws_are_checkable_at_a_battery_house():
    req = law_requirements(_ctx(["v", "p", "pv", "soc", "p_charge", "p_discharge", "grid_available", "backup_demand",
                                 "backup_served"], battery_kwh=10.24))
    assert [req[k][0] for k in ("L14_battery_energy_balance", "L15_charge_availability", "L16_backup_supply")] == \
        [[], [], []]


def test_a_boundary_loading_channel_is_enough_for_thermal_loading():
    assert law_requirements(_ctx(["p"], boundary_channels=("loading",)))["L12_thermal_loading"][0] == []
    assert law_requirements(_ctx(["p"], boundary_channels=()))["L12_thermal_loading"][0]


def test_battery_capacity_must_be_positive():
    assert c.NodeAsset(asset_id="h", asset_type="house", battery_kwh=10.24).battery_kwh == 10.24
    with pytest.raises(ValidationError):
        c.NodeAsset(asset_id="h", asset_type="house", battery_kwh=0)


def test_a_law_report_carries_symptom_findings_and_old_reports_stay_valid():
    rep = json.loads((EX / "29_law_report.json").read_text(encoding="utf-8"))
    assert c.LawReport.model_validate(rep).symptoms == []
    f = {"channel": "v", "phase": "L1", "finding": "zero", "observed": 0.0, "baseline": 231.0, "score": 1.0}
    got = c.LawReport.model_validate({**rep, "symptoms": [f]})
    assert got.symptoms[0].finding == "zero"
    with pytest.raises(ValidationError):
        c.LawReport.model_validate({**rep, "symptoms": [{**f, "finding": "weird"}]})
