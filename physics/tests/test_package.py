"""The physics package is self-contained: it ships its own law configuration and needs no stand-in service."""
import subprocess
import sys

from energymind_physics import load_law_params

# the key set and a few values of configs/laws.yaml as it was at baseline 172cfd9, before it moved into the package
BASELINE_KEYS = {
    "name", "target_fpr", "margin", "train_fraction", "windows_per_node", "window_steps", "baseline_steps",
    "min_coverage", "balance_floor_w", "night_elevation_deg", "min_neighbours", "seed", "store_timeout_s",
    "relearn_max_ratio", "charge_min_pv_w", "charge_max_soc", "charge_zero_w", "charge_idle_share_max",
    "grid_off_below", "backup_min_soc", "backup_unmet_max", "missing_share_max", "min_half_width", "symptoms",
}


def test_law_params_packaged():
    p = load_law_params()
    assert set(p) == BASELINE_KEYS
    assert p["window_steps"] == 3
    assert p["name"] == "laws-1" and p["target_fpr"] == 0.01 and p["relearn_max_ratio"] == 1.25
    assert p["min_half_width"] == {"L14_battery_energy_balance": 0.01}
    assert p["symptoms"]["full_screen_channels"] == ["v"]


def test_core_needs_no_stand_ins():
    code = ("import sys, energymind_physics.engine, energymind_physics.http_source\n"
            "assert 'energymind_services' not in sys.modules, 'the engine pulled in a stand-in service'\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
