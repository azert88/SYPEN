"""What running the agent costs (jury platform plan Task 6): tokens per investigation measured from the audit trail."""
from __future__ import annotations

from energymind_services.benchmark.running_cost import cost_per_investigation, running_cost


def test_cost_counts_tokens_per_investigation():
    rows = [{"type": "agent_turn", "incident_id": "I1", "tokens": 3000}, {"type": "agent_turn", "incident_id": "I1", "tokens": 1000},
            {"type": "agent_turn", "incident_id": "I2", "tokens": 2000}, {"type": "proposal", "incident_id": "I2"}]
    c = cost_per_investigation(rows)
    assert c["investigations"] == 2 and c["tokens_p50"] == 3000 and c["calls_p50"] == 1.5


def test_free_tier_capacity_and_prices_only_when_declared():
    c = {"investigations": 2, "tokens_p50": 40000, "tokens_p95": 60000, "calls_p50": 8, "tokens_total": 80000}
    out = running_cost(c, {"limits": {"tokens_per_day": 200000}, "price_per_mtok_in": None, "price_per_mtok_out": None,
                           "volumes_per_day": [10, 50]})
    assert out["free_tier_investigations_per_day"] == 5 and out["per_month"] is None
    priced = running_cost(c, {"limits": {"tokens_per_day": 200000}, "price_per_mtok_in": 0.15, "price_per_mtok_out": 0.75,
                              "volumes_per_day": [10]})
    row = priced["per_month"][0]
    assert row["investigations_per_day"] == 10
    assert row["usd_low"] == round(10 * 30 * 40000 / 1e6 * 0.15, 2) and row["usd_high"] == round(10 * 30 * 40000 / 1e6 * 0.75, 2)
