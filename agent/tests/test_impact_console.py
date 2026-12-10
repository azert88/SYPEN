"""The impact console (/impact) reads the impact study and replays each case as the agent saw it."""
from __future__ import annotations

import json
import re
from pathlib import Path

from energymind_testbench.impact import SHOWN_TRACE, load_case, load_impact

ROOT = Path(__file__).resolve().parents[1]
JS = (ROOT / "energymind_testbench" / "static" / "impact.js").read_text(encoding="utf-8")


def study(tmp_path) -> Path:
    rows = {"phase1": [{"event": 0, "node": "house_01", "truth": "localized_grid_outage", "family": "grid",
                        "false_alarm": False, "labels": ["measurement_problem"], "wrong_repair": True,
                        "correct_repair": False, "human": False},
                       {"event": 0, "node": "house_02", "truth": None, "family": None, "false_alarm": True,
                        "labels": ["physical_event"], "wrong_repair": False, "correct_repair": False, "human": True}],
            "agent": [{"event": 0, "node": "house_01", "nodes": ["house_01", "house_02"], "truth": "localized_grid_outage", "family": "grid",
                       "false_alarm": False, "labels": ["measurement_problem"], "wrong_repair": False,
                       "correct_repair": False, "human": True, "family_kept": True, "cause_supported": True,
                       "cause_ruled_out": False, "status": "unresolved", "seconds": 9.0}]}
    p = tmp_path / "ml_impact.json"
    p.write_text(json.dumps({"note": "n", "dataset": "d", "from": "a", "to": "b", "summary": {"agent": {}},
                             "rows": rows}), encoding="utf-8")
    trace = [{"type": "law_screen", "incident_id": "INC-1"}, {"type": "lease_renewed", "incident_id": "INC-1"}]
    p.with_suffix(".runs.json").write_text(json.dumps({"thresholds": {"auto_quarantine_min": 0.9}, "events": [
        {"event": 0, "nodes": ["house_01"], "data_start": "s", "data_end": "e", "verdicts": [{"node": "house_01"}],
         "applied": [], "case": {"detail": {"resource": {}}, "trace": trace}}]}), encoding="utf-8")
    return p


def test_the_study_merges_into_light_case_rows(tmp_path):
    got = load_impact(study(tmp_path))
    assert got["available"] and got["cases"][0]["phase1"]["wrong_repair"] and not got["cases"][0]["agent"]["wrong_repair"]
    assert got["cases"][0]["has_case"] and "detail" not in got["cases"][0]


def test_a_case_file_keeps_only_the_steps_the_page_tells(tmp_path):
    case = load_case(0, study(tmp_path))
    assert [t["type"] for t in case["trace"]] == ["law_screen"] and case["detail"] == {"resource": {}}
    assert load_case(7, study(tmp_path)) is None


def test_without_a_study_the_page_says_how_to_make_one(tmp_path):
    got = load_impact(tmp_path / "none.json")
    assert not got["available"] and "ml_impact_e2e" in got["why"]


def test_every_reasoning_step_shown_has_a_sentence_in_the_page():
    told = set(re.findall(r'case "(\w+)":', JS))
    assert SHOWN_TRACE <= told, sorted(SHOWN_TRACE - told)


def test_the_phase1_rule_is_shown_house_by_house(tmp_path):
    got = load_impact(study(tmp_path))["cases"][0]
    assert got["phase1"] == {"wrong_repair": True, "correct_repair": False, "human": True, "houses": 2}
    case = load_case(0, study(tmp_path))
    assert [r["node"] for r in case["phase1"]] == ["house_01", "house_02"] and case["agent"]["node"] == "house_01"


def test_a_case_replays_only_the_investigation_of_the_final_version():
    from energymind_testbench.impact import last_version
    trace = [{"type": "tool_call", "n": 1}, {"type": "hypotheses_initial", "source": "verdict", "n": 2},
             {"type": "proposal", "n": 3}, {"type": "tool_call", "n": 4}, {"type": "tool_call", "n": 5},
             {"type": "hypotheses_initial", "source": "verdict", "n": 6},
             {"type": "hypotheses_initial", "source": "equipment", "n": 7}, {"type": "proposal", "n": 8}]
    assert [t["n"] for t in last_version(trace)] == [4, 5, 6, 7, 8]
    assert last_version([{"type": "proposal", "n": 1}]) == [{"type": "proposal", "n": 1}]


def test_a_timing_line_of_another_version_is_not_replayed(tmp_path):
    p = study(tmp_path)
    runs = json.loads(p.with_suffix(".runs.json").read_text(encoding="utf-8"))
    runs["events"][0]["investigation_id"] = "INV-INC-1-2"
    runs["events"][0]["case"]["trace"] = [
        {"type": "hypotheses_initial", "source": "verdict"},
        {"type": "investigation_timing", "thread": "INV-INC-1-1", "seconds": 0.2, "state": "superseded"},
        {"type": "investigation_timing", "thread": "INV-INC-1-2", "seconds": 4.0, "state": "unresolved"}]
    p.with_suffix(".runs.json").write_text(json.dumps(runs), encoding="utf-8")
    assert [t.get("thread") for t in load_case(0, p)["trace"] if t["type"] == "investigation_timing"] == ["INV-INC-1-2"]
