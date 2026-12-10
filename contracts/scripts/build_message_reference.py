"""Rewrite docs/MESSAGES.md from the contract models. Run after build_examples.py and export_schemas.py."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from energymind_contracts.reference import render_reference  # noqa: E402

out = ROOT / "docs" / "MESSAGES.md"
out.write_text(render_reference(), encoding="utf-8")
print(f"{out} written ({len(out.read_text(encoding='utf-8').splitlines())} lines)")
