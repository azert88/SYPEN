"""Contract 2.2.0 (additive): node context from Neo4j, measurement queries, physical-law results.

The context contract is the BEST case: only the node's identity is required, every other part is optional, so a graph
service that knows little still produces a valid message and the agent plans with what it receives.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

import energymind_contracts as c

T0 = datetime(2026, 7, 14, 17, 0, tzinfo=timezone.utc)


def test_version_is_at_least_2_2():
    assert tuple(map(int, c.CONTRACT_VERSION.split("."))) >= (2, 2, 0)


# ---------------------------------------------------------------- NodeContext
def test_identity_alone_is_a_valid_context():
    ctx = c.NodeContext(asset=c.NodeAsset(asset_id="H12", asset_type="house"))
    assert ctx.meters == [] and ctx.neighbours == [] and ctx.boundary is None and ctx.topology_snapshot_id is None


def _meter(mid, *, asset=None, bus=None, channels=("v",)):
    return c.NodeMeter(meter_id=mid, location=c.MeterLocation(asset_id=asset, bus_id=bus),
                       channels=[c.MeasuredChannel(channel=ch, phase="total", unit="V" if ch == "v" else "W")
                                 for ch in channels])


def test_boundary_meter_must_be_listed_among_the_meters():
    with pytest.raises(ValidationError, match="boundary"):
        c.NodeContext(asset=c.NodeAsset(asset_id="H12", asset_type="house"),
                      meters=[_meter("meter:H12", asset="H12")],
                      boundary=c.Boundary(meter_id="meter:J1", zone_members=["H12"]))


def test_meter_ids_are_unique():
    with pytest.raises(ValidationError, match="duplicate"):
        c.NodeContext(asset=c.NodeAsset(asset_id="H12", asset_type="house"),
                      meters=[_meter("meter:H12", asset="H12"), _meter("meter:H12", asset="H12")])


def test_a_node_is_never_its_own_neighbour():
    with pytest.raises(ValidationError, match="itself"):
        c.NodeContext(asset=c.NodeAsset(asset_id="H12", asset_type="house"),
                      neighbours=[c.NodeNeighbour(asset_id="H12", relation="SAME_FEEDER")])


def test_meter_location_is_an_asset_or_a_bus_not_both():
    with pytest.raises(ValidationError, match="exactly one"):
        c.MeterLocation(asset_id="H12", bus_id="bus-9")
    with pytest.raises(ValidationError, match="exactly one"):
        c.MeterLocation()


def test_supply_path_must_be_connected():
    good = [c.Branch(branch_id="L1", type="line", from_bus="b9", to_bus="b4", r_ohm=0.02, x_ohm=0.008),
            c.Branch(branch_id="L2", type="line", from_bus="b4", to_bus="b1", r_ohm=0.03, x_ohm=0.01)]
    c.NodeContext(asset=c.NodeAsset(asset_id="H12", asset_type="house", bus_id="b9"), supply_path=good)
    broken = [good[0], c.Branch(branch_id="L3", type="line", from_bus="b7", to_bus="b1")]
    with pytest.raises(ValidationError, match="connected"):
        c.NodeContext(asset=c.NodeAsset(asset_id="H12", asset_type="house"), supply_path=broken)


def test_an_inferred_element_says_so_in_its_source():
    with pytest.raises(ValidationError, match="inferred"):
        c.Provenance(source="survey", inferred=True)
    assert c.Provenance(source="inferred", inferred=True).inferred


def test_zip_load_model_sums_to_100():
    c.LoadModel(z_percent=30, i_percent=20, p_percent=50)
    with pytest.raises(ValidationError, match="100"):
        c.LoadModel(z_percent=30, i_percent=20, p_percent=40)


def test_negative_impedance_is_refused():
    with pytest.raises(ValidationError):
        c.Branch(branch_id="L1", type="line", from_bus="a", to_bus="b", r_ohm=-0.1)


# ---------------------------------------------------------------- measurements
def test_measurement_series_is_aligned_and_ordered():
    ts = [T0 + timedelta(minutes=15 * k) for k in range(3)]
    s = c.MeasurementSeries(meter_id="meter:H12", channel="v", phase="L1", unit="V", kind="mean", cadence_s=900,
                            timestamps=ts, values=[230.1, None, 229.8], quality=["measured", "missing", "interpolated"])
    assert s.values[1] is None
    with pytest.raises(ValidationError, match="same length"):
        c.MeasurementSeries(meter_id="meter:H12", channel="v", phase="L1", unit="V", kind="mean",
                            timestamps=ts, values=[1.0, 2.0], quality=["measured"] * 3)
    with pytest.raises(ValidationError, match="increasing"):
        c.MeasurementSeries(meter_id="meter:H12", channel="v", phase="L1", unit="V", kind="mean",
                            timestamps=list(reversed(ts)), values=[1.0, 2.0, 3.0], quality=["measured"] * 3)


def test_measurement_query_window_is_ordered():
    with pytest.raises(ValidationError, match="after"):
        c.MeasurementQuery(meter_ids=["meter:H12"], start=T0, end=T0, scope_token="t")


# ---------------------------------------------------------------- laws
def test_not_applicable_law_names_what_is_missing_and_was_not_evaluated():
    na = c.LawResult(law_id="L6_branch_kvl", status="not_applicable", missing=["supply_path.r_ohm"],
                     check=c.PhysicsCheckV1(check_id="L6_branch_kvl", supported=False))
    assert na.missing
    with pytest.raises(ValidationError, match="missing"):
        c.LawResult(law_id="L6_branch_kvl", status="not_applicable",
                    check=c.PhysicsCheckV1(check_id="L6_branch_kvl", supported=False))
    with pytest.raises(ValidationError, match="not evaluated"):
        c.LawResult(law_id="L6_branch_kvl", status="not_applicable", missing=["x"],
                    check=c.PhysicsCheckV1(check_id="L6_branch_kvl", supported=True, passed=True))


def test_verified_and_violated_match_the_check():
    ok = c.PhysicsCheckV1(check_id="L1_meter_consistency", supported=True, passed=True, observed=0.004,
                          expected_lo=0.0, expected_hi=0.0198, unit="1")
    assert c.LawResult(law_id="L1_meter_consistency", status="verified", check=ok, meters=["meter:H12"]).check.unit == "1"
    with pytest.raises(ValidationError, match="violated"):
        c.LawResult(law_id="L1_meter_consistency", status="violated", check=ok)


def test_law_request_carries_a_partial_context():
    req = c.LawRequest(asset_id="H12", window_id="W44", start=T0, end=T0 + timedelta(minutes=15),
                       context=c.NodeContext(asset=c.NodeAsset(asset_id="H12", asset_type="house")),
                       scope_token="t", idempotency_key="I17:laws")
    assert req.laws == []


def test_evaluate_laws_is_a_tool():
    assert c.ToolName.EVALUATE_LAWS.value == "evaluate_laws"


# ---------------------------------------------------------------- shared path impedance (LinDistFlow R_common)
def _zone(r_missing=False, open_switch=False):
    br = lambda i, a, b, r, x, t="line": c.Branch(branch_id=i, type=t, from_bus=a, to_bus=b, r_ohm=r, x_ohm=x)  # noqa: E731
    branches = [br("TR", "b0", "b1", 0.005, 0.02, "trafo"), br("L1", "b1", "b4", None if r_missing else 0.04, 0.016),
                br("L2", "b4", "b6", 0.03, 0.012), br("L3", "b6", "b9", 0.02, 0.008), br("L4", "b4", "b5", 0.01, 0.004)]
    if open_switch:
        branches.append(c.Branch(branch_id="S1", type="switch", from_bus="b5", to_bus="b7", closed=False))
    return c.ZoneSubgraph(buses=[c.BusRef(bus_id=f"b{k}") for k in (0, 1, 4, 5, 6, 7, 9)], branches=branches,
                          ext_grids=[c.ExternalGrid(bus_id="b0")],
                          asset_buses={"H12": "b9", "H11": "b6", "H13": "b5", "H20": "b7"})


def _ctx(zone):
    return c.NodeContext(asset=c.NodeAsset(asset_id="H12", asset_type="house"), zone=zone)


def test_shared_path_is_the_common_part_back_to_the_source():
    ctx = _ctx(_zone())
    assert c.shared_path_impedance(ctx, "H11") == (0.075, 0.048)      # TR + L1 + L2
    assert c.shared_path_impedance(ctx, "H13") == (0.045, 0.036)      # TR + L1


def test_shared_path_is_never_guessed():
    assert c.shared_path_impedance(_ctx(_zone(r_missing=True)), "H11") is None   # an impedance is unknown
    assert c.shared_path_impedance(_ctx(_zone(open_switch=True)), "H20") is None  # behind an open switch
    assert c.shared_path_impedance(_ctx(None), "H11") is None                     # no zone at all
    assert c.shared_path_impedance(_ctx(_zone()), "nobody") is None


def test_path_to_a_chosen_bus_stops_there():
    z = _zone()
    assert [b.branch_id for b in c.path_to_source(z, "b9", {"b4"})] == ["L3", "L2"]
    assert c.path_to_source(z, "b4", {"b4"}) == []
    assert c.path_to_source(z, "b7", {"b0"}) is None
