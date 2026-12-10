"""The test-bench console draws the agent's real workflow and has a sentence for every trace event the engine writes
(user report 2026-11-12: the graph showed an old workflow and new reasoning steps rendered as bare names)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from energymind_agent.engine import GRAPH_NODES

JS = (Path(__file__).resolve().parents[1] / "energymind_testbench" / "static" / "console.js").read_text(encoding="utf-8")
ENGINE = "\n".join(p.read_text(encoding="utf-8")                      # the engine package (split 2026-11-13)
                   for p in sorted((Path(__file__).resolve().parents[1] / "energymind_agent" / "engine").glob("*.py")))


def test_the_console_graph_is_the_engine_graph():
    steps = json.loads(re.search(r"const STEPS = (\[.*?\]);", JS).group(1))
    assert steps == GRAPH_NODES


def test_every_reasoning_event_has_a_sentence():
    traced = set(re.findall(r'self\._trace\(\{"type": "(\w+)"', ENGINE))
    described = set(re.findall(r'case "(\w+)":', JS))
    assert traced and traced <= described, f"console shows these as bare names: {sorted(traced - described)}"
