"""The value of a proposed action, computed from evidence the case already holds. Pure and deterministic.

No function here reads a label of the truth, calls a service, or lets text decide a number: each takes the FACTS of a case
(its time window, the check and law answers, the feeder footprint record, the causes and the evidence that supports
them) and the parameters of configs/value.yaml, and returns either a figure with the numbers it rests on or
`computable: false` with the reason. A number that is not in the evidence and not in value.yaml is never produced.

Units stay apart: customer_minutes, kWh, TND, truck_rolls_avoided, peak_loading_pct. `tnd_equivalent` exists only to rank
actions against each other and always lists the assumptions it rests on. See docs/report/actions-and-value.md.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import yaml

import energymind_contracts as c

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "value.yaml"

# the zone balance law's note ends with the two medians it compared (physics laws.py `_zone_balance`):
# "..., p: <boundary W> vs <sum of the zone's meters W>"
_BALANCE_NOTE = re.compile(r":\s*(-?\d+(?:\.\d+)?)\s+vs\s+(-?\d+(?:\.\d+)?)\s*$")


@dataclass(frozen=True)
class Param:
    value: float
    unit: str
    assumption: bool
    source: str


@dataclass(frozen=True)
class ValueConfig:
    version: str
    params: dict[str, Param]
    minutes_per_hour: float
    w_per_kw: float
    percent: float
    digits: int

    def p(self, key: str) -> float:
        return self.params[key].value

    def assumptions(self, *keys: str) -> list[str]:
        return [k for k in keys if self.params[k].assumption]


def load_value_config(path: str | Path | None = None) -> ValueConfig:
    text = Path(path or DEFAULT_PATH).read_text(encoding="utf-8")
    d = yaml.safe_load(text)
    params = {k: Param(float(v["value"]), str(v["unit"]), bool(v["assumption"]), str(v["source"]).strip())
              for k, v in d["parameters"].items()}
    conv = d["conversions"]
    return ValueConfig(version=c.sha256_of(text), params=params, minutes_per_hour=float(conv["minutes_per_hour"]),
                       w_per_kw=float(conv["w_per_kw"]), percent=float(conv["percent"]), digits=int(conv["digits"]))


@dataclass(frozen=True)
class Facts:
    """What the case knows. Built from the investigation's own record (case/field_actions.facts_of)."""
    node_id: str
    window_start: datetime               # the incident's observed span: earliest alarm start ...
    window_end: datetime                 # ... to latest alarm end
    step_minutes: int                    # one data step of the served readings (agent.yaml investigation.data_step_minutes)
    results: tuple = ()                  # c.CheckResult: the checks run
    laws: tuple = ()                     # c.LawResult: the law screen
    law_evidence_id: str | None = None
    notes: dict = field(default_factory=dict)         # evidence id -> {"kind", "produced_by", "summary"}
    live_causes: frozenset = frozenset()              # causes not ruled out
    supported_causes: frozenset = frozenset()
    cause_evidence: dict = field(default_factory=dict)    # cause -> evidence ids that support it
    label: str | None = None             # the detector's label for the case (an input of the case, never a truth)


# ---------------------------------------------------------------- building blocks
def steps_observed(f: Facts) -> int:
    """Data steps the incident spans (at least one): the time the case has actually been observed, never extrapolated."""
    return max(1, math.ceil((f.window_end - f.window_start) / timedelta(minutes=f.step_minutes)))


def _r(x: float, cfg: ValueConfig) -> float:
    return round(float(x), cfg.digits)


def _no(model: str, code: str, **args) -> dict:
    """Not computable: the reason code (localised by the caller) and what it needs. No number."""
    return {"value_model": model, "computable": False, "reason": code, "reason_args": args}


def _driver(name: str, value: float, source: str, evidence_id: str | None = None) -> dict:
    return {"name": name, "value": float(value), "evidence_id": evidence_id, "source": source}


def _cfg_driver(cfg: ValueConfig, key: str) -> dict:
    return _driver(key, cfg.p(key), "config")


def _window_drivers(f: Facts, steps: int) -> list[dict]:
    return [_driver("steps_observed", steps, "window"), _driver("step_minutes", f.step_minutes, "window")]


def _hours(f: Facts, steps: int, cfg: ValueConfig) -> float:
    return steps * f.step_minutes / cfg.minutes_per_hour


def find_law(f: Facts, law_id: str, status: str | None = None):
    return next((x for x in f.laws if x.law_id == law_id and x.status != "not_applicable"
                 and (status is None or x.status == status)), None)


def find_check(f: Facts, check_id: str, outcome: str | None = None):
    return next((r for r in f.results if r.request_check_id == check_id and r.check.supported
                 and (outcome is None or r.outcome == outcome)), None)


def find_footprint(f: Facts, outcomes=None) -> tuple[str, dict] | None:
    """The feeder footprint record (which houses of the zone alarm in this incident), optionally of given outcomes."""
    for eid, rec in sorted(f.notes.items()):
        s = rec.get("summary") or {}
        if rec.get("produced_by") == "footprint" and isinstance(s.get("alarming"), (int, float))                 and (outcomes is None or s.get("outcome") in outcomes):
            return eid, s
    return None


# ---------------------------------------------------------------- the value models
def outage_customer_minutes(f: Facts, cfg: ValueConfig) -> dict:
    """Customers without supply x the time observed. The customers are the houses of the node's zone that alarm in this
    incident (the feeder footprint record): a lower bound, since a house that never alarmed is not counted."""
    model = "outage_customer_minutes"
    if "outage" not in f.supported_causes:
        return _no(model, "outage_not_supported")
    fp = find_footprint(f)
    if fp is None:
        return _no(model, "no_footprint", needs="the feeder footprint (which houses of the zone alarm)")
    eid, summary = fp
    customers = max(1, int(summary["alarming"]))
    steps = steps_observed(f)
    minutes = steps * f.step_minutes
    amount = customers * minutes
    weight = cfg.p("customer_minute_weight_tnd")
    return {"value_model": model, "computable": True, "unit": "customer_minutes", "amount": _r(amount, cfg),
            "tnd_equivalent": _r(amount * weight, cfg),
            "figures": {"affected_customers": float(customers), "duration_minutes": float(minutes),
                        "steps_observed": float(steps)},
            "drivers": [_driver("alarming_houses", customers, "evidence", eid), *_window_drivers(f, steps),
                        _cfg_driver(cfg, "customer_minute_weight_tnd")],
            "evidence_ids": list(dict.fromkeys([eid, *f.cause_evidence.get("outage", [])])),
            "assumptions": cfg.assumptions("customer_minute_weight_tnd"),
            "notes": ["restoration_not_estimated", "customers_lower_bound"]}


def _gap_from_balance(f: Facts, cfg: ValueConfig) -> dict | None:
    """The zone balance law (Kirchhoff, L4) when violated: the boundary meter against the sum of the zone's meters."""
    law = find_law(f, "L4_zone_balance_p", "violated")
    m = _BALANCE_NOTE.search(law.check.note) if law else None
    if law is None or m is None or f.law_evidence_id is None:
        return None
    boundary_w, zone_w = float(m.group(1)), float(m.group(2))
    return {"gap_w": abs(boundary_w - zone_w), "evidence_ids": [f.law_evidence_id],
            "drivers": [_driver("boundary_w", boundary_w, "evidence", f.law_evidence_id),
                        _driver("zone_meters_w", zone_w, "evidence", f.law_evidence_id)]}


def _gap_from_second_meter(f: Facts, cfg: ValueConfig) -> dict | None:
    """The second meter of the house disagreeing with the main one: the relative gap of the check times the load level
    the load-context check observed. Needs both answers; an estimate, labelled as such."""
    agree, level = find_check(f, "check_meter_agreement", "meters_disagree"), find_check(f, "load_context")
    if agree is None or level is None or agree.check.observed is None or level.check.observed is None:
        return None
    gap_w = abs(agree.check.observed) * abs(level.check.observed)
    return {"gap_w": gap_w, "evidence_ids": [agree.evidence_id, level.evidence_id],
            "drivers": [_driver("meter_gap_fraction", agree.check.observed, "evidence", agree.evidence_id),
                        _driver("load_level_w", level.check.observed, "evidence", level.evidence_id)]}


def _energy_gap(f: Facts, cfg: ValueConfig) -> tuple[dict, int, float] | None:
    gap = _gap_from_balance(f, cfg) or _gap_from_second_meter(f, cfg)
    if gap is None:
        return None
    steps = steps_observed(f)
    kwh = gap["gap_w"] * _hours(f, steps, cfg) / cfg.w_per_kw
    return gap, steps, kwh


def billing_gap_tnd(f: Facts, cfg: ValueConfig) -> dict:
    """Energy that is metered differently in two places, over the time observed, at the tariff: dinars at stake.
    Source: the zone balance residual (L4) when violated, else the second-meter disagreement with the load level."""
    model = "billing_gap_tnd"
    got = _energy_gap(f, cfg)
    if got is None:
        return _no(model, "no_energy_gap",
                   needs="the zone balance law (L4) violated, or the second-meter check with the load context")
    gap, steps, kwh = got
    tariff = cfg.p("tariff_tnd_per_kwh")
    return {"value_model": model, "computable": True, "unit": "TND", "amount": _r(kwh * tariff, cfg),
            "tnd_equivalent": _r(kwh * tariff, cfg),
            "figures": {"kwh_gap": _r(kwh, cfg), "gap_w": _r(gap["gap_w"], cfg), "steps_observed": float(steps),
                        "window_hours": _r(_hours(f, steps, cfg), cfg)},
            "drivers": [*gap["drivers"], *_window_drivers(f, steps), _cfg_driver(cfg, "tariff_tnd_per_kwh")],
            "evidence_ids": gap["evidence_ids"], "assumptions": cfg.assumptions("tariff_tnd_per_kwh"),
            "notes": ["estimate_not_bill", "no_cause_asserted"]}


def meter_misbilling_kwh(f: Facts, cfg: ValueConfig) -> dict:
    """kWh mis-billed if a meter fault is left uncorrected: the gap the evidence shows times the time observed."""
    model = "meter_misbilling_kwh"
    got = _energy_gap(f, cfg)
    if got is None:
        return _no(model, "no_energy_gap",
                   needs="the zone balance law (L4) violated, or the second-meter check with the load context")
    gap, steps, kwh = got
    tariff = cfg.p("tariff_tnd_per_kwh")
    return {"value_model": model, "computable": True, "unit": "kWh", "amount": _r(kwh, cfg),
            "tnd_equivalent": _r(kwh * tariff, cfg),
            "figures": {"gap_w": _r(gap["gap_w"], cfg), "steps_observed": float(steps),
                        "window_hours": _r(_hours(f, steps, cfg), cfg)},
            "drivers": [*gap["drivers"], *_window_drivers(f, steps), _cfg_driver(cfg, "tariff_tnd_per_kwh")],
            "evidence_ids": gap["evidence_ids"], "assumptions": cfg.assumptions("tariff_tnd_per_kwh"),
            "notes": ["not_extrapolated"]}


def overload_exposure(f: Facts, cfg: ValueConfig) -> dict:
    """The transformer's peak loading in the window, from the thermal law (L12). The hours above the rating and an ageing
    estimate are NOT computed: the law reports the peak, not the loading series, and no measured ageing rule exists."""
    model = "overload_exposure"
    law = find_law(f, "L12_thermal_loading", "violated")
    if law is None or law.check.observed is None or f.law_evidence_id is None:
        return _no(model, "no_overload", needs="the thermal loading law (L12) evaluated and violated")
    steps = steps_observed(f)
    peak = law.check.observed * cfg.percent
    return {"value_model": model, "computable": True, "unit": "peak_loading_pct", "amount": _r(peak, cfg),
            "figures": {"window_hours": _r(_hours(f, steps, cfg), cfg), "steps_observed": float(steps)},
            "drivers": [_driver("peak_loading_ratio", law.check.observed, "evidence", f.law_evidence_id),
                        *_window_drivers(f, steps)],
            "evidence_ids": [f.law_evidence_id], "assumptions": [],
            "notes": ["hours_not_computed", "no_ageing_estimate"]}


def avoided_truck_roll(f: Facts, cfg: ValueConfig) -> dict:
    """A benign event told apart from a fault: the dispatch it would have triggered is avoided. A cost assumption."""
    model = "avoided_truck_roll"
    family = c.HYPOTHESIS_FAMILY.get
    benign = sorted(k for k in f.supported_causes if family(k) == "benign")
    if not benign or any(family(k) != "benign" for k in f.live_causes):
        return _no(model, "not_benign")
    if f.label not in ("measurement_problem", "physical_event"):
        return _no(model, "no_alarm")
    cost = cfg.p("truck_roll_cost_tnd") + cfg.p("crew_hours_per_truck_roll") * cfg.p("crew_hour_cost_tnd")
    keys = ("truck_roll_cost_tnd", "crew_hours_per_truck_roll", "crew_hour_cost_tnd")
    ids = [e for k in benign for e in f.cause_evidence.get(k, [])]
    if not ids:
        return _no(model, "not_benign")
    return {"value_model": model, "computable": True, "unit": "truck_rolls_avoided", "amount": 1.0,
            "tnd_equivalent": _r(cost, cfg), "label": "avoided cost (assumption)",
            "figures": {"avoided_cost_tnd": _r(cost, cfg)},
            "drivers": [_cfg_driver(cfg, k) for k in keys], "evidence_ids": list(dict.fromkeys(ids)),
            "assumptions": cfg.assumptions(*keys),
            "notes": ["avoided_cost_assumption"]}


MODELS = {f.__name__: f for f in (outage_customer_minutes, billing_gap_tnd, meter_misbilling_kwh, overload_exposure,
                                  avoided_truck_roll)}


def compute(model: str, f: Facts, cfg: ValueConfig) -> dict:
    """The value of one model for these facts; an unknown model is reported as not computable, never guessed."""
    fn = MODELS.get(model)
    return fn(f, cfg) if fn else _no(model, "unknown_model")


__all__ = ["Facts", "MODELS", "Param", "ValueConfig", "avoided_truck_roll", "billing_gap_tnd", "compute",
           "find_check", "find_footprint", "find_law", "load_value_config", "meter_misbilling_kwh", "outage_customer_minutes", "overload_exposure",
           "steps_observed"]
