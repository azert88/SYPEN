"""Conformance check for teammates: validate a JSON message against a contract model.

    python -m energymind_contracts.check Proposal my_message.json
    python -m energymind_contracts.check CheckResult - < message.json
    python -m energymind_contracts.check --list

Exit codes: 0 conforms, 1 does not conform (the reasons are printed), 2 usage error (unknown model, unreadable file).
Run it in your CI on a sample of what your service produces.
"""
from __future__ import annotations

import json
import sys

from pydantic import ValidationError

import energymind_contracts as c
from energymind_contracts.common import ContractModel


def models() -> dict[str, type]:
    return {name: obj for name, obj in vars(c).items()
            if isinstance(obj, type) and issubclass(obj, ContractModel) and obj is not ContractModel}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    table = models()
    if argv == ["--list"]:
        print("\n".join(sorted(table)))
        return 0
    if len(argv) != 2:
        print(__doc__)
        return 2
    name, path = argv
    if name not in table:
        print(f"unknown model {name!r}; run with --list")
        return 2
    try:
        raw = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
        data = json.loads(raw)
    except (OSError, ValueError) as exc:
        print(f"cannot read {path}: {exc}")
        return 2
    try:
        table[name].model_validate(data)
    except ValidationError as exc:
        print(f"{name}: NOT conforming ({exc.error_count()} problem(s))")
        for err in exc.errors():
            print(f"  - {'.'.join(str(p) for p in err['loc']) or '(root)'}: {err['msg']}")
        return 1
    print(f"{name}: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
