"""Only used by the opt-in PostgreSQL run (EM_TEST_PG_DSN, see env.py): release the last test's checkpoint
connections and databases, so a full suite never exhausts the server's connections."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# the knowledge package (sealed cards) and the contracts from THIS checkout, whatever an editable install points at
for _pkg in ("contracts", "knowledge"):
    _p = str(Path(__file__).resolve().parents[2] / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)


@pytest.fixture(autouse=True)
def _approval_machinery_policy(request, monkeypatch):
    """policy-1.6 lets the agent send a technician alone (auto_dispatch). Most tests exercise the approval machinery
    (resume, tampering, versions, crashes) on request_inspection, so they run with that list empty: the policy as it
    is without it. Tests marked `autonomy` run with the shipped list."""
    if request.node.get_closest_marker("autonomy"):
        return
    import yaml
    from energymind_agent.coordination import policy as mod

    class _Yaml:
        @staticmethod
        def safe_load(f):
            d = yaml.safe_load(f)
            if isinstance(d, dict):
                d.pop("auto_dispatch", None)
            return d
    monkeypatch.setattr(mod, "yaml", _Yaml)


@pytest.fixture(autouse=True)
def _postgres_cleanup():
    yield
    if os.environ.get("EM_TEST_PG_DSN"):
        import env
        env.release_pg()
