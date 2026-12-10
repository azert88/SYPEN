"""The impact study (the platform's Evidence view, and the test bench's /impact): the impact study of the ML owner's detector output
(results/services/ml_impact.json and its .runs.json), merged per event into what the page shows. The study
is produced by energymind_services.benchmark.ml_impact; this module only reads it. EM_IMPACT_RESULTS points elsewhere.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from ..infra.paths import SERVICES_RESULTS_DIR

DEFAULT = SERVICES_RESULTS_DIR / "ml_impact.json"
SHOWN_TRACE = {"hypotheses_initial", "context", "inventory", "law_screen", "hypotheses_updated", "plan", "tool_call",
               "proposal", "policy_decision", "input_salvaged", "investigation_timing"}


def results_path() -> Path:
    return Path(os.environ.get("EM_IMPACT_RESULTS") or DEFAULT)


def _read(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_impact(path: Path | None = None) -> dict:
    """{available, summary, cases: [...light rows...]} or {available: False, why}."""
    path = path or results_path()
    rep, runs = _read(path), _read(path.with_suffix(".runs.json"))
    if rep is None:
        return {"available": False, "why": f"no impact study at {path}: run scripts/ml_impact_e2e.py"}
    by_event = {e["event"]: e for e in (runs or {}).get("events", [])}
    cases = []
    for ag in rep["rows"]["agent"]:
        ev = by_event.get(ag["event"], {})
        p1 = [r for r in rep["rows"]["phase1"] if r["event"] == ag["event"]]      # one row per house verdict
        cases.append({"event": ag["event"], "node": ag.get("node"), "nodes": ag["nodes"], "truth": ag["truth"],
                      "family": ag["family"], "false_alarm": ag["false_alarm"], "labels": ag.get("labels", []),
                      "data_start": ev.get("data_start"), "data_end": ev.get("data_end"),
                      "phase1": {"wrong_repair": any(r["wrong_repair"] for r in p1),
                                 "correct_repair": any(r["correct_repair"] for r in p1),
                                 "human": any(r["human"] for r in p1), "houses": len(p1)},
                      "agent": {k: ag.get(k) for k in ("wrong_repair", "correct_repair", "human", "family_kept",
                                                        "cause_supported", "cause_ruled_out", "status", "seconds")},
                      "has_case": bool((ev.get("case") or {}).get("detail"))})
    return {"available": True, "note": rep.get("note"), "dataset": rep.get("dataset"), "from": rep.get("from"),
            "to": rep.get("to"), "summary": rep["summary"], "cases": cases}


def last_version(trace: list[dict]) -> list[dict]:
    """The steps of the investigation that wrote the final proposal: an incident that grew (a house joined, a label
    changed) was investigated once per version, and its trace holds them all. A version starts at its first reading
    of the verdict; the tool calls just before it (context, evidence) are its own."""
    starts = [i for i, t in enumerate(trace) if t.get("type") == "hypotheses_initial" and t.get("source") == "verdict"]
    if not starts:
        return trace
    i = starts[-1]
    while i > 0 and trace[i - 1].get("type") == "tool_call":
        i -= 1
    return trace[i:]


def load_case(event: int, path: Path | None = None) -> dict | None:
    """One case file: the detector's verdicts, what the Phase 1 rule would do, the agent's detail and its reasoning
    trace (only the steps the page tells), and the truth (from the labels, after the run)."""
    path = path or results_path()
    runs, rep = _read(path.with_suffix(".runs.json")), _read(path)
    if runs is None or rep is None:
        return None
    ev = next((e for e in runs["events"] if e["event"] == event), None)
    if ev is None:
        return None
    row = next((r for r in rep["rows"]["agent"] if r["event"] == event), {})
    p1 = [r for r in rep["rows"]["phase1"] if r["event"] == event]
    case = ev.get("case") or {}
    return {"event": event, "nodes": ev["nodes"], "data_start": ev["data_start"], "data_end": ev["data_end"],
            "verdicts": ev.get("verdicts", []), "thresholds": runs.get("thresholds"), "phase1": p1, "agent": row,
            "applied": ev.get("applied", []), "detail": case.get("detail"),
            "trace": [t for t in last_version(case.get("trace", [])) if t.get("type") in SHOWN_TRACE
                      and not (t.get("thread") and ev.get("investigation_id") and t["thread"] != ev["investigation_id"])]}


__all__ = ["last_version", "load_case", "load_impact", "results_path"]
