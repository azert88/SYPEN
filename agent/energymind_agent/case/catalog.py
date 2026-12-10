"""Check catalogue: what each check outcome says about which hypotheses. Loaded from configs/reasoning.yaml.

The knowledge is data, versioned by the file's content hash (`REASONING.version`), pinned in every investigation.
Rules encoded by the data and enforced in hypotheses.update_hypotheses:
- only evidence from an INDEPENDENT meter may eliminate a hypothesis of another family;
- a local check may only separate hypotheses of its own `home_family`, except effects flagged `exception`;
- an effect may require a previous outcome (`requires`) and apply only to some channels (`channels`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

import energymind_contracts as c
from energymind_contracts import HYPOTHESIS_FAMILY

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "reasoning.yaml"


def base_channel(channel: str) -> str:
    """'p_l1' -> 'p'. Only a phase suffix is stripped: 'p_charge' and 'pv_energy' are channels of their own."""
    head, _, tail = channel.rpartition("_")
    return head if head and tail in ("l1", "l2", "l3") else channel


@dataclass(frozen=True)
class Effect:
    supports: frozenset[str] = frozenset()
    eliminates: frozenset[str] = frozenset()
    requires: str | None = None            # an earlier outcome that must have been observed
    channels: frozenset[str] | None = None  # suspect channels (base letters) the effect applies to
    exception: bool = False                # allowed to cross families with local evidence only


@dataclass(frozen=True)
class CheckSpec:
    check_id: str
    lineage: str                            # "independent" (other meters) | "local"
    effects: dict[str, Effect]
    channels: frozenset[str] | None = None  # channels the check is meaningful for
    home_family: str | None = None          # family a local check may separate
    requires: str | None = None             # outcome that must already be known to run it
    corroborates: bool = False              # laws: a VIOLATED outcome counts the other meters as sources (ADR-9)
    cost: int = 1
    source: str = "meter"                   # what its answers read: "meter" or "calendar" (never a meter source)
    when_open: frozenset[str] = frozenset()  # if set: worth running only while one of these causes is open

    def touched(self) -> frozenset[str]:
        out: set[str] = set()
        for e in self.effects.values():
            out |= e.supports | e.eliminates
        return frozenset(out)


@dataclass(frozen=True)
class Recommendation:
    when_open: frozenset[str]
    check: str
    inspection_reason: str


@dataclass(frozen=True)
class ModelLead:
    """The check that tests the model's suspected fault, and its confirming / contradicting outcomes (design 5.3)."""
    check: str
    confirms: str
    contradicts: str


@dataclass(frozen=True)
class Reasoning:
    name: str
    version: str
    checks: dict[str, CheckSpec]
    channel_sets: dict[str, frozenset[str]]
    groups: dict[str, frozenset[str]]
    default_hypotheses: dict[str, tuple[str, ...]]
    calibration_kinds: frozenset[str]
    recommendations: tuple[Recommendation, ...] = field(default_factory=tuple)
    simulation: dict = field(default_factory=dict)
    laws: dict[str, CheckSpec] = field(default_factory=dict)   # physical laws (law screen), same effect rules
    verdict_relations: dict[str, frozenset[str]] = field(default_factory=dict)  # verdict check -> its channels
    elimination_min_observations: int = 0   # ADR-6: study observations needed before an outcome may rule a cause out
    clean_data_is: frozenset[str] = frozenset()   # causes that explain a window with no fault (a false alarm)
    investigate_when_unnamed: tuple[str, ...] = ()   # channel families investigated when the verdict names none
    equipment: dict[str, frozenset[str]] = field(default_factory=dict)   # node channel -> causes of that equipment
    symptoms: dict[str, frozenset[str]] = field(default_factory=dict)    # "<finding>:<channel|*>" -> causes supported
    footprint: dict[str, frozenset[str]] = field(default_factory=dict)   # footprint outcome -> causes supported
    model_leads: dict[str, ModelLead] = field(default_factory=dict)       # model suspect -> the check that tests it


def _kinds(items, groups: dict[str, frozenset[str]], where: str) -> frozenset[str]:
    out: set[str] = set()
    for it in items or []:
        if it.startswith("group:"):
            out |= groups[it[6:]]
        elif it.startswith("family:"):
            fam = it[7:]
            if fam not in set(HYPOTHESIS_FAMILY.values()):
                raise ValueError(f"{where}: unknown family {fam!r}")
            out |= {k for k, f in HYPOTHESIS_FAMILY.items() if f == fam}
        else:
            out.add(it)
    unknown = out - set(HYPOTHESIS_FAMILY)
    if unknown:
        raise ValueError(f"{where}: unknown cause kind(s) {sorted(unknown)} (not in the contract vocabulary)")
    return frozenset(out)


def _leads(section: dict, checks: dict[str, CheckSpec], groups) -> dict[str, ModelLead]:
    out = {}
    for kind, e in section.items():
        _kinds([kind], groups, f"model_leads.{kind}")
        spec = checks.get(e["check"])
        if spec is None or e["confirms"] not in spec.effects or e["contradicts"] not in spec.effects:
            raise ValueError(f"model_leads.{kind}: {e['check']} has no outcomes {e['confirms']!r} / {e['contradicts']!r}")
        out[kind] = ModelLead(e["check"], e["confirms"], e["contradicts"])
    return out


def load_reasoning(path: str | Path | None = None) -> Reasoning:
    path = Path(path or os.environ.get("EM_REASONING_CONFIG") or DEFAULT_PATH)
    text = path.read_text(encoding="utf-8")
    d = yaml.safe_load(text)
    sets = {k: frozenset(v) for k, v in d["channel_sets"].items()}
    groups = {k: _kinds(v, {}, f"group {k}") for k, v in d["groups"].items()}

    def chans(name):
        return None if name is None else sets[name]

    def parse(section: dict) -> dict[str, CheckSpec]:
        out = {}
        for cid, spec in section.items():
            effects = {}
            for outcome, e in spec["effects"].items():
                where = f"{cid}.{outcome}"
                elim = _kinds(e.get("eliminates"), groups, where) - _kinds(e.get("except"), groups, where)
                effects[outcome] = Effect(supports=_kinds(e.get("supports"), groups, where), eliminates=elim,
                                          requires=e.get("requires"), channels=chans(e.get("channels")),
                                          exception=bool(e.get("exception", False)))
            if spec["lineage"] not in ("independent", "local"):
                raise ValueError(f"{cid}: lineage must be independent or local")
            out[cid] = CheckSpec(cid, spec["lineage"], effects, channels=chans(spec.get("channels")),
                                 home_family=spec.get("home_family"), requires=spec.get("requires"),
                                 corroborates=bool(spec.get("corroborates", False)))
        return out

    laws = parse(d.get("laws") or {})
    checks = {}
    for cid, spec in d["checks"].items():
        effects = {}
        for outcome, e in spec["effects"].items():
            where = f"{cid}.{outcome}"
            elim = _kinds(e.get("eliminates"), groups, where) - _kinds(e.get("except"), groups, where)
            effects[outcome] = Effect(supports=_kinds(e.get("supports"), groups, where), eliminates=elim,
                                      requires=e.get("requires"), channels=chans(e.get("channels")),
                                      exception=bool(e.get("exception", False)))
        if spec["lineage"] not in ("independent", "local"):
            raise ValueError(f"{cid}: lineage must be independent or local")
        if spec.get("source", "meter") not in ("meter", "calendar"):
            raise ValueError(f"{cid}: source must be meter or calendar")
        checks[cid] = CheckSpec(cid, spec["lineage"], effects, channels=chans(spec.get("channels")),
                                home_family=spec.get("home_family"), requires=spec.get("requires"),
                                source=spec.get("source", "meter"),
                                when_open=_kinds(spec.get("when_open"), groups, f"{cid}.when_open"))
    defaults = {k: tuple(v) for k, v in d["default_hypotheses"].items()}
    for k, v in defaults.items():
        _kinds(v, groups, f"default_hypotheses.{k}")
    recs = tuple(Recommendation(frozenset(_kinds(r["when_open"], groups, "recommended_checks")), r["check"],
                                r["inspection_reason"]) for r in d.get("recommended_checks", []))
    return Reasoning(name=d["name"], version=c.sha256_of(text), checks=checks, channel_sets=sets, groups=groups,
                     default_hypotheses=defaults, calibration_kinds=_kinds(d["calibration_kinds"], groups, "calibration"),
                     recommendations=recs, simulation=d.get("simulation", {}), laws=laws,
                     verdict_relations={k: frozenset(v) for k, v in (d.get("verdict_relations") or {}).items()},
                     elimination_min_observations=int(d["elimination_min_observations"]),
                     clean_data_is=_kinds(d["clean_data_is"], groups, "clean_data_is"),
                     investigate_when_unnamed=tuple(d.get("investigate_when_unnamed") or sets),
                     equipment={ch: _kinds(v, groups, f"equipment.{ch}") for ch, v in (d.get("equipment") or {}).items()},
                     symptoms={k: _kinds(v, groups, f"symptoms.{k}") for k, v in (d.get("symptoms") or {}).items()},
                     footprint={k: _kinds(v, groups, f"footprint.{k}") for k, v in (d.get("footprint") or {}).items()},
                     model_leads=_leads(d.get("model_leads") or {}, checks, groups))


REASONING = load_reasoning()
CHECKS: dict[str, CheckSpec] = REASONING.checks
LAWS: dict[str, CheckSpec] = REASONING.laws


def load_check_study(path: str | Path | None = None) -> dict:
    """The check-power study as generated into configs/check_power.yaml: `definite_rate` per check (planner ranking),
    `observations` per check and study cell ("kind" or "kind:channel"), and `observed`: per check and outcome, how often
    each cell produced it (the evidence an elimination must never contradict, ADR-6). Missing file = nothing measured."""
    path = Path(path or os.environ.get("EM_CHECK_POWER_CONFIG") or DEFAULT_PATH.with_name("check_power.yaml"))
    d = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}
    return {"definite_rate": {k: float(v) for k, v in (d.get("definite_rate") or {}).items()},
            "observations": d.get("observations") or {}, "observed": d.get("observed") or {}}


def load_law_study(path: str | Path | None = None) -> dict:
    """The law-power study as generated into configs/law_power.yaml (scripts/import_law_power.py): evaluated runs per
    law and study cell, and per outcome. Used to audit law eliminations (ADR-6). Missing file = nothing measured."""
    path = Path(path or os.environ.get("EM_LAW_POWER_CONFIG") or DEFAULT_PATH.with_name("law_power.yaml"))
    d = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}
    return {"observations": d.get("observations") or {}, "observed": d.get("observed") or {}}


def load_check_power(path: str | Path | None = None) -> dict[str, float]:
    """Measured share of definite answers per check. A check absent from the file has not been measured: the planner
    then ranks it on separation alone."""
    return load_check_study(path)["definite_rate"]


CHECK_POWER: dict[str, float] = load_check_power()
V_CHANNELS = REASONING.channel_sets["v"]
POWER_CHANNELS = REASONING.channel_sets["power"]
BENIGN = REASONING.groups["benign"]
VOLTAGE_SENSOR_CAUSES = REASONING.groups["voltage_sensor_causes"]
MEASUREMENT = frozenset(k for k, f in HYPOTHESIS_FAMILY.items() if f == "measurement")
