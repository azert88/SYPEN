"""The engine keeps the weighed evidence (design 2026-11-28, 5.3): the detector's start, every check and law answer,
audited; the case file shows it with the check expected to tell the most."""
from __future__ import annotations

import json
import math

from energymind_agent.case.belief import NO_FAULT
from energymind_agent.harness.case_file import CaseFile

from env import Env
from test_law_screen import Laws, _law
from test_physics_lead_engine import _physics_env, _run


def _frozen(tmp_path):
    env = Env(tmp_path, truth="frozen_or_dropout", label="measurement_problem", conf=0.99,
              hypotheses=("frozen_or_dropout:p",), channels=("p",))
    v = env.request.incident.verdicts[0]
    v2 = v.model_copy(update={"window": {**v.window, "cause_probs": {"frozen_or_dropout": 0.7, "normal": 0.3}}})
    inc = env.request.incident.model_copy(update={"verdicts": [v2]})
    env.request = env.request.model_copy(update={"incident": inc})
    return env


def test_a_frozen_meter_case_is_weighed_and_audited(tmp_path):
    env = _frozen(tmp_path)
    held = [_law("L4_zone_balance_p", "verified", observed=0.002, lo=-0.02, hi=0.02, unit="1")]
    eng, res, st = _run(env, Laws(held))
    b = st["belief"]
    assert math.isclose(sum(b.values()), 1) and max(b, key=b.get) == "frozen_or_dropout"
    ups = [e for e in env.audit.read() if e["type"] == "belief_updated"]
    assert ups and ups[0]["source"] == "detector" and all(len(e["top"]) <= 4 for e in ups)
    assert json.loads(json.dumps(b)) == b                    # plain JSON: it survives the checkpoint


def test_a_physics_only_case_starts_uniform(tmp_path):
    env = _physics_env(tmp_path)
    eng, res, st = _run(env)
    assert st["belief"] and math.isclose(sum(st["belief"].values()), 1) and NO_FAULT in st["belief"]


def test_the_case_file_shows_the_weighing_and_the_best_check():
    case = CaseFile(incident_id="I-1", brief={"node_id": "house_07"})
    text = case.render({"belief": {"frozen_or_dropout": 0.6, NO_FAULT: 0.4}, "supported_checks": ["frozen_run",
                        "phase_balance"], "used_checks": [], "case_channel": "p"}, 3000)
    assert "## The evidence weighs" in text and "frozen or dropout 60" in text
    assert "expected to tell you most: frozen_run" in text


# ---------------------------------------------------------------- will a check answer here? (plan 2026-12-09, Task 5)
CHANCE_TABLES = {"neighbour_voltage_consistency": {
    "neighbours_normal": {"sensor_bias:v": 9, "none:v": 73},
    "unsupported": {"sensor_bias:v": 1, "none:v": 927}}}


def test_a_check_that_rarely_answers_for_the_likely_cause_shows_a_low_chance():
    from energymind_agent.case.belief import answer_chance
    low = answer_chance({NO_FAULT: 0.9, "sensor_bias": 0.1}, "neighbour_voltage_consistency", "v",
                        alpha=1.0, tables=CHANCE_TABLES)
    high = answer_chance({NO_FAULT: 0.1, "sensor_bias": 0.9}, "neighbour_voltage_consistency", "v",
                         alpha=1.0, tables=CHANCE_TABLES)
    assert low < 0.2 < 0.7 < high


def test_a_check_without_a_measured_table_has_no_chance_shown():
    from energymind_agent.case.belief import answer_chance
    assert answer_chance({NO_FAULT: 1.0}, "phase_balance", "p", alpha=1.0, tables=CHANCE_TABLES) is None
    text = CaseFile(incident_id="I-1", brief={}).render(
        {"belief": {NO_FAULT: 1.0}, "supported_checks": ["no_such_table_check"], "checks_used": 0, "max_checks": 3},
        2500)
    assert "no_such_table_check" in text and "no_such_table_check (" not in text


def test_the_budget_shows_the_chance_of_a_measured_check():
    text = CaseFile(incident_id="I-1", brief={}).render(
        {"belief": {NO_FAULT: 0.5, "sensor_bias": 0.5}, "supported_checks": ["neighbour_voltage_consistency"],
         "checks_used": 0, "max_checks": 3, "case_channel": "v"}, 2500)
    assert "neighbour_voltage_consistency (~" in text
    # review 2026-12-09: a study rate, not evidence - quoted in an explanation it would fail the claim check
    assert "planning estimate from the study, not evidence: do not cite" in text
