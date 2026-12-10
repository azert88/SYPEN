"""Found on the live walk (2026-11-28): every v3 case ended "tool failure". The coordinator mints an evidence id for
the detector's own run when a verdict carries none; the engine asked the feeder for it, the feeder answered 404, and
the case was marked degraded. The detector's own evidence is declared by the engine itself: its absence at the
feeder is not a failure. Evidence the feeder should hold, or the service down, still degrades the case."""
from __future__ import annotations

from energymind_agent.adapters.http import PortError

from doubles import FakeGrid
from env import Env


def _missing(req):
    raise PortError(404, "NOT_FOUND", f"unknown evidence {req.evidence_ids[0]}")


def _down(req):
    raise ConnectionError("evidence service down")


def _run(path, get_evidence=None):
    path.mkdir(parents=True, exist_ok=True)
    env = Env(path, label="measurement_problem", conf=0.95)
    if get_evidence:
        env.world.get_evidence = get_evidence
    eng = env.engine(grid=FakeGrid())
    res = eng.investigate(env.request)
    return eng.snapshot(env.thread)["degraded"], res.proposal.escalation_reason


def test_the_detectors_own_evidence_unknown_to_the_feeder_is_not_a_failure(tmp_path):
    # the same case as when the feeder knows the evidence: same degraded flag, same escalation
    assert _run(tmp_path / "missing", _missing) == _run(tmp_path / "known")


def test_an_evidence_service_down_still_degrades_the_case(tmp_path):
    assert _run(tmp_path, _down)[0] is True
