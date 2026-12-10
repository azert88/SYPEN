"""ADR-6 applied to checks (found 2026-11-10 by the stripped-context benchmark): a check outcome may rule a cause out only
if the check-power study observed that cause at least `elimination_min_observations` times under the check and NEVER saw
that outcome under it. The study's observations are generated into configs/check_power.yaml by
scripts/import_check_power.py; the rule itself lives in configs/reasoning.yaml. Before this test, `feeder_power_balance:
balance_broken` ruled out demand changes although the study had seen a broken balance under real demand steps.
"""
from __future__ import annotations

from energymind_agent.case.catalog import CHECKS, REASONING, load_check_study


def _applies(key: str, channels) -> bool:
    """A study cell 'kind:ch' counts for an effect limited to `channels` only if its channel is one of them."""
    _, _, ch = key.partition(":")
    return not ch or channels is None or ch in channels


def test_every_check_elimination_is_backed_by_the_study_and_never_contradicted():
    study = load_check_study()
    assert study["observations"], "configs/check_power.yaml has no study observations: rerun scripts/import_check_power.py"
    need = REASONING.elimination_min_observations
    problems = []
    for cid, spec in CHECKS.items():
        cells = study["observations"].get(cid, {})
        for outcome, eff in spec.effects.items():
            seen = study["observed"].get(cid, {}).get(outcome, {})
            for kind in sorted(eff.eliminates):
                n = sum(v for k, v in cells.items() if k.split(":")[0] == kind and _applies(k, eff.channels))
                contra = sum(v for k, v in seen.items() if k.split(":")[0] == kind and _applies(k, eff.channels))
                if contra:
                    problems.append(f"{cid}:{outcome} eliminates {kind} but the study saw it {contra}x under {kind}")
                elif n < need:
                    problems.append(f"{cid}:{outcome} eliminates {kind} on {n} observations (< {need})")
    assert not problems, "\n".join(problems)


def test_planned_maintenance_never_eliminates_a_meter_fault():
    """The calendar is an operational record: planned work makes a quiet house likelier, it never rules a fault out
    (a meter can fail during planned work). Its effects are measured supports only (the v4 study, 2026-12-09)."""
    effects = CHECKS["maintenance_window"].effects
    assert effects, "maintenance_window has no measured effects in reasoning.yaml"
    assert all(not e.eliminates for e in effects.values())
    assert effects["planned_maintenance"].supports <= REASONING.clean_data_is


def test_the_planner_rates_still_come_from_the_cells_where_each_check_is_meaningful():
    study = load_check_study()
    assert set(study["definite_rate"]) == set(study["observations"])
    assert all(0.0 <= r <= 1.0 for r in study["definite_rate"].values())


def test_an_outcome_seen_on_clean_data_never_rules_out_normal_behaviour():
    """Found by the reasoning-5 benchmark (2026-11-10): `frozen_run` answered frozen_confirmed on CLEAN data (a flat
    house), the load causes were ruled out, and three false alarms got an automatic estimate. A window with no fault is
    explained by the causes listed in reasoning.yaml `clean_data_is`; an outcome the study saw on clean windows may
    never rule them out."""
    study = load_check_study()
    clean_cells = {cid: {k: v for k, v in cells.items() if k.split(":")[0] == "none"}
                   for cid, cells in study["observations"].items()}
    assert all(sum(c.values()) >= REASONING.elimination_min_observations for c in clean_cells.values()), clean_cells
    problems = []
    for cid, spec in CHECKS.items():
        for outcome, eff in spec.effects.items():
            on_clean = sum(v for k, v in study["observed"].get(cid, {}).get(outcome, {}).items()
                           if k.split(":")[0] == "none" and _applies(k, eff.channels))
            hit = eff.eliminates & REASONING.clean_data_is
            if on_clean and hit:
                problems.append(f"{cid}:{outcome} seen {on_clean}x on clean data but eliminates {sorted(hit)}")
    assert not problems, "\n".join(problems)


# ---------------------------------------------------------------- the same audit for the physical laws (plan item 4)
def _audit(rules: dict, study: dict) -> list[str]:
    need, problems = REASONING.elimination_min_observations, []
    for rid, spec in rules.items():
        cells = study["observations"].get(rid, {})
        for outcome, eff in spec.effects.items():
            seen = study["observed"].get(rid, {}).get(outcome, {})
            on_clean = sum(v for k, v in seen.items() if k.split(":")[0] == "none" and _applies(k, eff.channels))
            for kind in sorted(eff.eliminates):
                n = sum(v for k, v in cells.items() if k.split(":")[0] == kind and _applies(k, eff.channels))
                contra = sum(v for k, v in seen.items() if k.split(":")[0] == kind and _applies(k, eff.channels))
                if contra:
                    problems.append(f"{rid}:{outcome} eliminates {kind} but the study saw it {contra}x under {kind}")
                elif n < need:
                    problems.append(f"{rid}:{outcome} eliminates {kind} on {n} observations (< {need})")
                if on_clean and kind in REASONING.clean_data_is:
                    problems.append(f"{rid}:{outcome} seen {on_clean}x on clean data but eliminates {kind}")
    return problems


def test_every_law_elimination_is_backed_by_the_law_study_and_never_contradicted():
    from energymind_agent.case.catalog import LAWS, load_law_study
    study = load_law_study()
    assert study["observations"], "configs/law_power.yaml has no study: rerun scripts/import_law_power.py"
    problems = _audit(LAWS, study)
    assert not problems, "\n".join(problems)
