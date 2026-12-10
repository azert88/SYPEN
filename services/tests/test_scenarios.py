"""The fault generator is physically consistent (FINISH_PLAN Task 4). Real data, real power flow."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from energymind_services.benchmark.scenarios import Generator, Incident, load_measured, read_labels, write_set
from energymind_services.data.feeder_data import FeederData
from energymind_services.settings import load_dataset_config, load_yaml

CFG = load_dataset_config()
SCN = load_yaml("scenarios.yaml")
AT = "2018-07-14T18:00:00+01:00"          # a July evening, as in report 1.2


@pytest.fixture(scope="module")
def gen():
    return Generator(FeederData.load(CFG), SCN)


def run(gen, subtype, node="house_07", sev=1.0, minutes=60, **params):
    end = (pd.Timestamp(AT) + timedelta(minutes=minutes)).isoformat()
    inc = Incident(incident_id="T1", subtype=subtype, node=node, start=AT, end=end, severity=sev, seed=7,
                   params=dict(params))
    return inc, gen.apply(inc)


def window(frame, inc):
    return frame[(frame.index >= pd.Timestamp(inc.start)) & (frame.index < pd.Timestamp(inc.end))]


def neighbours_moved(gen, applied, inc, ch="v"):
    others = [n for n in gen.data.nodes if n != inc.node]
    moved = []
    for n in others:
        clean = window(gen.data.frame(n), inc)[ch]
        new = window(applied.frames.get(n, gen.data.frame(n)), inc)[ch]
        moved.append(float(((new - clean) / clean).abs().max()))
    return moved


def test_sag_moves_neighbours_and_upstream(gen):
    inc, ap = run(gen, "voltage_sag")
    assert inc.dropped is None
    assert min(neighbours_moved(gen, ap, inc)) > 0.02          # every neighbour's voltage fell by more than 2 %
    up_clean = window(gen.data.upstream("v").to_frame(), inc)["v"]
    up_new = window(ap.upstream["v"].to_frame(), inc)["v"]
    assert float(((up_new - up_clean) / up_clean).max()) < -0.02


def test_bias_moves_only_the_suspect(gen):
    inc, ap = run(gen, "bias", channel="v")
    assert list(ap.frames) == ["house_07"]
    assert max(neighbours_moved(gen, ap, inc)) == 0
    assert ap.upstream["v"].equals(gen.data.upstream("v"))
    sus = window(ap.frames["house_07"], inc)["v"]
    assert float((sus - window(gen.data.frame("house_07"), inc)["v"]).abs().min()) > 1.0


def test_falsified_breaks_the_feeder_balance_only(gen):
    inc, ap = run(gen, "falsified", minutes=120)
    f = window(ap.frames["house_07"], inc)
    assert np.allclose(f["s_l1"], f["v_l1"] * f["i_l1"], rtol=0.02)     # the suspect's own relations hold
    clean_sum = sum(window(gen.data.frame(n), inc)["p"] for n in gen.data.nodes)
    new_sum = clean_sum - window(gen.data.frame("house_07"), inc)["p"] + f["p"]
    up = window(ap.upstream["p"].to_frame(), inc)["p"]
    assert ap.upstream["p"].equals(gen.data.upstream("p"))              # the grid did not change
    assert float((new_sum - clean_sum).abs().iloc[-1]) > 0.1 * float(window(gen.data.frame("house_07"), inc)["p"].abs().iloc[-1])
    assert len(up) == len(f)


def test_demand_step_keeps_the_feeder_balance(gen):
    inc, ap = run(gen, "demand_step")
    delta_house = (window(ap.frames["house_07"], inc)["p"] - window(gen.data.frame("house_07"), inc)["p"])
    delta_up = window(ap.upstream["p"].to_frame(), inc)["p"] - window(gen.data.upstream("p").to_frame(), inc)["p"]
    assert float(delta_house.abs().min()) > 50
    # the transformer sees the extra load plus the extra losses: same sign, within 10 %
    assert np.allclose(delta_up.to_numpy(), delta_house.to_numpy(), rtol=0.10, atol=30)


def test_outage_cuts_the_houses_behind_the_open_line(gen):
    inc, ap = run(gen, "outage")
    assert inc.dropped is None and "house_07" in inc.affected_nodes
    v = window(ap.frames["house_07"], inc)["v"]
    assert float(v.max()) < 0.2 * 230


def test_service_fault_leaves_neighbours_flat(gen):
    inc, ap = run(gen, "service_connection_fault")
    assert list(ap.frames) == ["house_07"] and max(neighbours_moved(gen, ap, inc)) == 0


def test_pv_ramp_is_shared_by_the_pv_houses(gen):
    inc, ap = run(gen, "benign_pv_ramp", node="house_02", minutes=90)
    pv_houses = [n for n in gen.data.nodes if bool(gen.data.house(n)["has_pv"])]
    midday = "2018-07-14T12:00:00+01:00"
    inc.start, inc.end = midday, (pd.Timestamp(midday) + timedelta(minutes=90)).isoformat()
    ap = gen.apply(inc)
    for n in pv_houses:
        assert float(window(ap.frames[n], inc)["pv"].sum()) < float(window(gen.data.frame(n), inc)["pv"].sum())


def test_clean_input_is_never_modified(gen):
    before = gen.data.frame("house_07").copy()
    run(gen, "bias", channel="p")
    run(gen, "voltage_sag")
    assert gen.data.frame("house_07").equals(before)


def test_labels_are_outside_the_measured_tree_and_same_seed_same_bytes(gen, tmp_path):
    incs = gen.plan(3, start=pd.Timestamp("2018-07-01T00:00:00+01:00"), end=pd.Timestamp("2018-07-12T00:00:00+01:00"), n=3)
    applied, kept = gen.generate(incs)
    m1 = write_set(tmp_path / "a", applied, kept, {"seed": 3})
    incs2 = gen.plan(3, start=pd.Timestamp("2018-07-01T00:00:00+01:00"), end=pd.Timestamp("2018-07-12T00:00:00+01:00"), n=3)
    applied2, kept2 = gen.generate(incs2)
    m2 = write_set(tmp_path / "b", applied2, kept2, {"seed": 3})
    assert m1["measured_sha256"] == m2["measured_sha256"]
    assert not list((tmp_path / "a" / "measured").glob("*label*"))
    assert len(read_labels(tmp_path / "a")) == 3
    view = load_measured(gen.data, tmp_path / "a")
    assert all(p.parent.name != "labels" for p in view.opened_files)
