"""Found on the live walk (2026-11-28): 157 of 165 checks answered "could not be evaluated". The engine asked for each
check over the alarm's single 15-minute step, while the checks need at least 3 samples (noise 6) and were calibrated
on windows of 3 to 12 steps (services/configs/checks_calibration.yaml). A check now spans at least
investigation.check_window_steps steps, ending where the alarm ends."""
from __future__ import annotations

import pandas as pd

from energymind_agent.infra.runtime_config import default_config

from env import Env


def test_a_check_spans_at_least_the_configured_steps_ending_at_the_alarm(tmp_path):
    env = Env(tmp_path, truth="frozen_or_dropout", label="measurement_problem", conf=0.99,
              hypotheses=("frozen_or_dropout:p",), channels=("p",))
    seen = []
    orig = env.world.run_check

    def spy(req):
        seen.append(req)
        return orig(req)

    env.world.run_check = spy
    eng = env.engine()
    eng.investigate(env.request)
    assert seen, "no check ran"
    v = env.request.incident.verdicts[0]
    step = pd.Timedelta(minutes=default_config().investigation.data_step_minutes)
    need = default_config().investigation.check_window_steps
    for req in seen:
        a, b = pd.Timestamp(req.parameters["start"]), pd.Timestamp(req.parameters["end"])
        assert b == pd.Timestamp(v.end) and (b - a) >= need * step, req.check_id


def test_the_window_stays_inside_what_the_checks_were_calibrated_on():
    assert 3 <= default_config().investigation.check_window_steps <= 12


def _spy_checks(env):
    seen = []
    orig = env.world.run_check

    def spy(req):
        seen.append(req)
        return orig(req)

    env.world.run_check = spy
    return seen


def test_a_physics_only_case_keeps_its_own_window(tmp_path):
    # final review: the "step" was the primary window's length, so a long physics window reached back 6 times itself
    from test_physics_lead_engine import _physics_env, _run
    env = _physics_env(tmp_path)
    seen = _spy_checks(env)
    _run(env)
    lead = env.request.incident.leads[0]
    cfg = default_config().investigation
    longest = max(pd.Timestamp(lead.end) - pd.Timestamp(lead.start),
                  pd.Timedelta(minutes=cfg.check_window_steps * cfg.data_step_minutes))
    for req in seen:     # its own span, or 6 data steps when shorter: never 6 times a long window
        a, b = pd.Timestamp(req.parameters["start"]), pd.Timestamp(req.parameters["end"])
        assert b == pd.Timestamp(lead.end) and b - a == longest, req.check_id


def test_the_step_is_one_verdict_not_a_long_window(tmp_path):
    from datetime import timedelta
    env = Env(tmp_path, truth="frozen_or_dropout", label="measurement_problem", conf=0.99,
              hypotheses=("frozen_or_dropout:p",), channels=("p",))
    inc = env.request.incident
    v = inc.verdicts[0]
    long_one = v.model_copy(update={"start": v.end - timedelta(hours=6)})     # a 6-hour window as the primary
    env.request = env.request.model_copy(update={"incident": inc.model_copy(update={"verdicts": [long_one]})})
    seen = _spy_checks(env)
    env.engine().investigate(env.request)
    for req in seen:     # the window holds the flagged span itself, never 6 x 6 h
        assert pd.Timestamp(req.parameters["start"]) == pd.Timestamp(long_one.start), req.check_id
