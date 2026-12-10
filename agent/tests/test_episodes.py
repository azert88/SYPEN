"""Episodes (reasoning of the case layer, 2026-11-13): a detector posts one verdict per house and 15-minute window, and a
drift lasts days. A case grows with its event instead of restarting: a verdict that changes nothing material extends
its house's episode and starts no new investigation version."""
from __future__ import annotations

from energymind_agent.infra.runtime_config import default_config

from test_coordinator import ingest, make, phase1_dict

CFG = default_config().coordination.episode


def window(k: int, **over) -> dict:
    """The k-th 15-minute window from 17:00."""
    def t(m):
        return f"2026-07-14 {17 + m // 60:02d}:{m % 60:02d}:00"
    return phase1_dict(start=t(15 * k), end=t(15 * k + 15), **over)


def test_the_next_windows_of_a_house_are_absorbed_into_its_episode(tmp_path):
    coord, store, *_ = make(tmp_path)
    r1 = ingest(coord, window(0))
    assert ingest(coord, window(1)) is None                   # 30 min since the start, < growth_factor x 15 min
    inc = store.incident_get(r1.incident.incident_id)
    assert inc["version"] == 1 and inc["episodes"]["H12"]["windows"] == 2
    assert inc["episodes"]["H12"]["last_end"].startswith("2026-07-14T17:30")


def test_a_window_that_grows_the_episode_past_the_factor_is_a_new_version(tmp_path):
    coord, store, *_ = make(tmp_path)
    r1 = ingest(coord, window(0))
    k = 1
    while (got := ingest(coord, window(k))) is None:
        k += 1
    assert got.incident.incident_id == r1.incident.incident_id and got.incident.incident_version == 2
    assert (k + 1) * 15 >= CFG.growth_factor * 15             # bumped once the window reached the factor
    assert ingest(coord, window(k + 1)) is None               # and the next one is absorbed again


def test_a_label_change_is_material(tmp_path):
    coord, *_ = make(tmp_path)
    ingest(coord, window(0))
    got = ingest(coord, window(1, label="physical_event"))
    assert got is not None and got.incident.incident_version == 2


def test_a_confidence_move_past_the_step_is_material(tmp_path):
    coord, *_ = make(tmp_path)
    ingest(coord, window(0, conf=0.5))                     # below every policy line (0.55, 0.70, 0.90): only the step matters
    assert ingest(coord, window(1, conf=0.5 - CFG.confidence_step / 2)) is None
    assert ingest(coord, window(1, conf=0.5 - CFG.confidence_step - 0.01)) is not None  # same span: confidence alone


def test_houses_joining_one_event_each_bump_once_and_then_are_absorbed(tmp_path):
    coord, *_ = make(tmp_path)
    houses = [f"H{i:02d}" for i in range(1, 14)]
    reqs = [ingest(coord, window(0, node=h)) for h in houses]
    assert {r.incident.incident_id for r in reqs} == {reqs[0].incident.incident_id}
    assert reqs[-1].incident.incident_version == 13
    assert all(ingest(coord, window(1, node=h)) is None for h in houses)


def test_after_a_quiet_gap_the_house_opens_a_new_incident(tmp_path):
    coord, *_ = make(tmp_path)
    a = ingest(coord, window(0))
    b = ingest(coord, phase1_dict(start="2026-07-14 21:00:00", end="2026-07-14 21:15:00"))
    assert b is not None and b.incident.incident_id != a.incident.incident_id


# ---------------------------------------------------------------- review fixes (2026-11-14)
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import energymind_contracts as c  # noqa: E402

from test_coordinator import normalise_verdict  # noqa: E402

ART = json.loads((Path(__file__).resolve().parents[2] / "contracts" / "examples" /
                  "60_explanation_artifact.json").read_text(encoding="utf-8"))


def _hashed(k, h, **over):
    return window(k, content_hash="sha256:" + h * 64, model_run_id="R-1", **over)


def test_an_absorbed_newest_verdict_keeps_its_late_explanation_matchable(tmp_path):
    coord, store, *_ = make(tmp_path)
    r1 = ingest(coord, _hashed(0, "a"))
    assert ingest(coord, _hashed(1, "b")) is None                       # absorbed
    art = c.ExplanationArtifact.model_validate({**ART, "incident_id": r1.incident.incident_id, "node_id": "H12",
                                                "model_run_id": "R-1", "input_hash": "sha256:" + "b" * 64})
    assert coord.attach_attribution(art) == r1.incident.incident_id
    inc = store.incident_get(r1.incident.incident_id)
    assert inc["episodes"]["H12"]["latest"]["content_hash"] == "sha256:" + "b" * 64


def test_an_absorbed_verdict_answers_with_the_investigation_that_holds_it(tmp_path):
    coord, *_ = make(tmp_path)
    r1 = ingest(coord, window(0))
    req, info = coord.ingest_detail(normalise_verdict(window(1), source_tz="Africa/Tunis"), feeder_id="F1")
    assert req is None and info["absorbed"] and info["investigation_id"] == f"INV-{r1.incident.incident_id}-1"


def test_crossing_a_policy_threshold_is_material(tmp_path):
    from energymind_agent.coordination.policy import load_policy
    from helpers import POLICY_PATH
    th = load_policy(POLICY_PATH)["thresholds"]["auto_quarantine_min"]
    coord, *_ = make(tmp_path)
    ingest(coord, window(0, conf=min(0.99, th + 0.05)))
    got = ingest(coord, window(1, conf=th - 0.05))                      # a 0.1 move, below the step, across the line
    assert got is not None and got.incident.incident_version == 2
