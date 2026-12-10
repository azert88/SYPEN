"""The leakage gate on a detector bundle (v3 spec 5.5, G5). The audit itself needs labels, so it runs once per bundle
(`python -m energymind_services.benchmark.leakage_gate`) and leaves `leakage_audit.json` in the bundle, tied to the
model by hash. The runtime reads only that file: it refuses a bundle never audited, audited before its model changed
(stale), or with a SUSPECT feature, unless the runtime config says `leakage_gate: warn`."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .plugin import PluginError

log = logging.getLogger(__name__)
AUDIT_FILE = "leakage_audit.json"
HASHED = ("model/model.json", "model/model_config.json")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bundle_hashes(folder: Path) -> dict[str, str]:
    return {name: _sha(Path(folder) / name) for name in HASHED}


def audit_record(folder: Path, table: pd.DataFrame, *, n_rows: int, note: str = "") -> dict:
    pairs = table.to_dict("records")
    return {"hashes": bundle_hashes(folder), "rows": int(n_rows), "pairs": pairs,
            "suspect": sum(1 for p in pairs if p["verdict"] == "SUSPECT"),
            "expected": sum(1 for p in pairs if p["verdict"] == "expected"),
            "low_coverage": sum(1 for p in pairs if p["verdict"] == "low coverage"),
            "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "note": note}


def write_audit_file(folder: Path, record: dict) -> Path:
    out = Path(folder) / AUDIT_FILE
    out.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    return out


def gate_status(folder: Path) -> dict:
    """What the audit file says about this bundle now (no decision): suspect/expected counts, stale, ran_at."""
    p = Path(folder) / AUDIT_FILE
    if not p.exists():
        return {"audited": False}
    rec = json.loads(p.read_text(encoding="utf-8"))
    return {"audited": True, "suspect": rec["suspect"], "expected": rec["expected"],
            "low_coverage": rec.get("low_coverage", 0), "rows": rec["rows"], "ran_at": rec["ran_at"],
            "stale": rec["hashes"] != bundle_hashes(folder)}


def check_gate(folder: Path, mode: str) -> dict:
    if mode not in ("refuse", "warn"):
        raise PluginError(f"leakage_gate must be refuse or warn, not {mode!r}")
    st = gate_status(folder)
    problem = None
    if not st["audited"]:
        problem = f"the detector bundle {folder} has no leakage audit ({AUDIT_FILE}): run " \
                  "python -m energymind_services.benchmark.leakage_gate"
    elif st["stale"]:
        problem = f"the leakage audit of {folder} is stale: the model changed after it ran ({st['ran_at']}); run it again"
    elif st["suspect"]:
        problem = f"the leakage audit of {folder} found {st['suspect']} SUSPECT feature(s): the bundle is refused"
    if problem and mode == "refuse":
        raise PluginError(problem)
    if problem:
        log.warning("leakage gate (warn): %s", problem)
    return st


__all__ = ["AUDIT_FILE", "audit_record", "bundle_hashes", "check_gate", "gate_status", "write_audit_file"]
