"""The leakage gate (v3 plan Task 5): a bundle serves only with a fresh audit and no SUSPECT feature."""
from __future__ import annotations

import pandas as pd
import pytest

from energymind_services.detector.runtime.gate import audit_record, check_gate, write_audit_file
from energymind_services.detector.runtime.plugin import PluginError


@pytest.fixture()
def tmp_bundle(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "model.json").write_text('{"trees": 1}')
    (tmp_path / "model" / "model_config.json").write_text('{"features": ["U_pu"]}')
    return tmp_path


def write_audit(folder, suspect: int, expected: int = 3):
    rows = [{"label": "meter_frozen", "feature": "P_TOT_repeat_run", "auc": 0.999, "positives_covered": 1.0,
             "verdict": "expected"}] * expected + \
           [{"label": "meter_noise", "feature": "P_ref_W", "auc": 0.995, "positives_covered": 0.9,
             "verdict": "SUSPECT"}] * suspect
    write_audit_file(folder, audit_record(folder, pd.DataFrame(rows), n_rows=1000))


def test_gate_passes_a_fresh_clean_audit(tmp_bundle):
    write_audit(tmp_bundle, suspect=0)
    g = check_gate(tmp_bundle, "refuse")
    assert g["suspect"] == 0 and g["expected"] == 3 and g["stale"] is False


def test_gate_refuses_a_suspect_bundle(tmp_bundle):
    write_audit(tmp_bundle, suspect=1)
    with pytest.raises(PluginError, match="SUSPECT"):
        check_gate(tmp_bundle, "refuse")


def test_gate_refuses_a_stale_audit(tmp_bundle):
    write_audit(tmp_bundle, suspect=0)
    (tmp_bundle / "model" / "model.json").write_text('{"trees": 2}')
    with pytest.raises(PluginError, match="stale"):
        check_gate(tmp_bundle, "refuse")


def test_gate_refuses_a_bundle_never_audited(tmp_bundle):
    with pytest.raises(PluginError, match="no leakage audit"):
        check_gate(tmp_bundle, "refuse")


def test_gate_warns_when_configured(tmp_bundle):
    write_audit(tmp_bundle, suspect=2)
    assert check_gate(tmp_bundle, "warn")["suspect"] == 2
