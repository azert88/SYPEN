"""The files the packages read at run time are reachable as package resources (not only as source-tree paths): the
prompts, the operator page, the platform page and the test-bench pages. Guards the pyproject package-data globs
across folder moves."""
from __future__ import annotations

from importlib.resources import files


def test_packaged_files_resolve():
    agent = files("energymind_agent")
    prompts = sorted(p.name for p in agent.joinpath("llm", "prompts").iterdir() if p.name.endswith(".md"))
    assert {"planner_v1.md", "explain_v1.md"} <= set(prompts)
    assert agent.joinpath("service", "static", "operator.html").is_file()
    assert agent.joinpath("service", "static", "platform-classic", "index.html").is_file()
    bench = files("energymind_testbench")
    assert bench.joinpath("static", "console.html").is_file()
    assert bench.joinpath("static", "impact.html").is_file()
