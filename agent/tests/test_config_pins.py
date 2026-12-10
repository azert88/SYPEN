"""The version pins are content hashes of two config files. Editing one byte of them (a comment included) changes the
pin, and a case paused for approval before the edit is then superseded on resume. The values below are the ones the
files had before the folder reorganisation (2efd2f9): a move must not change them. sypen 2026-11-20: agent.yaml
gained the `llm` block of the agent loop; 2026-11-22 deadline_s 600 for the free Groq tier (behaviour changes, new pins)."""
from energymind_agent.case.catalog import REASONING
from energymind_agent.infra.runtime_config import RuntimeConfig


def test_reasoning_version_is_the_pre_reorganisation_pin():
    # 2026-11-25: eliminations the v3 studies do not back moved to `except` (supports only, ADR-6)
    # 2026-11-27: model_leads (the model's suspect and the check that tests it, design 5.3)
    # 2026-11-30: v4 - check_meter_agreement; eliminations the v4 study no longer backs moved out (not_frozen,
    # neighbours_moved on frozen_or_dropout; 12-01: upstream_moved too); meters_disagree rules out an outage (ADR-6)
    # 2026-12-09: maintenance_window (the planned-work calendar) added; then measured on v4: planned_maintenance
    # supports no fault, `source: calendar` (never a meter source), `when_open: [frozen_or_dropout]`
    assert REASONING.version == "sha256:771ce91ef07a95a8e7e48a8a3f0f3a3e54ce514e7dff695c7322f773db4080e5"


def test_runtime_config_version_is_the_sypen_llm_pin():
    # 2026-11-27: llm.min_rest_s (a 429 rests a key at least 2 s), investigation.unfinished_nudges (design 5.3)
    # 2026-11-28: investigation.check_window_steps (checks span >= 6 data steps)
    # 2026-11-28 (final review): investigation.data_step_minutes
    # 2026-11-28: investigation.belief_alpha, belief_prior_floor (weighing the evidence)
    assert RuntimeConfig.load().version == "sha256:4f5f2cd201955dee51a184309874bc42fca5e779cea8942315ca59cf0c8ac336"
