"""One case end to end through the engine (case layer, 2026-11-13): a battery charge failure at a PV house, as the ML
owner's detector reports it (no channel, no hypothesis) and the law engine screens it (L15 violated, the house alone in
its zone). The case must keep the battery cause, support it, never repair data, ask a person, and say why."""
from __future__ import annotations

import energymind_contracts as c

from env import Env
from helpers import verdict
from test_asset_causes import with_battery
from test_law_screen import FULL, Ctx, Laws, _law


def test_a_battery_charge_failure_reported_without_channels_ends_in_an_inspection_that_names_the_law(tmp_path):
    v = verdict("H12", label="physical_event", conf=0.92, channels=(), hypotheses=(), missing=())
    env = Env(tmp_path, verdicts=[v])
    laws = Laws([_law("L15_charge_availability", "violated", observed=2.0, lo=0, hi=1, unit="1"),
                 _law("L16_backup_supply", "not_applicable"), _law("L18_data_completeness", "verified", unit="1")])
    eng = env.engine(node_context=Ctx(with_battery(FULL)), laws=laws)
    res = eng.investigate(env.request)
    st = eng.snapshot(res.investigation_id)
    p = res.proposal
    assert p is not None and c.proposal_violations(p, env.request) == []
    charge = next(h for h in st["hyps"] if h["kind"] == "battery_charge_failure")
    assert charge["status"] == "supported"
    assert st["footprint"] == "footprint_single"
    actions = {a.action for a in p.proposed_actions}
    assert "request_inspection" in actions and not actions & {"quarantine_channel", "advisory_estimate"}
    assert "L15_charge_availability" in p.explanation.text
