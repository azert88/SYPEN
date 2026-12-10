"""Versioned prompts. The hash of each prompt is written to the audit log with every LLM call."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import energymind_contracts as c

_DIR = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str      # planner_v1 -> planner-v1
    text: str
    hash: str


def load_prompt(name: str) -> Prompt:
    text = (_DIR / f"{name}.md").read_text(encoding="utf-8")
    return Prompt(name=name, version=name.replace("_v", "-v"), text=text, hash=c.sha256_of(text))
