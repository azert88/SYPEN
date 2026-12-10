"""Report four of the detector's types as one: `sensor_fault` (the ML teammate's request, 2026-12).

The teammate's sensor_degradation (meter_drift + meter_noise) and sensor_gain_bias (meter_bias_current +
voltage_sensor_fault) are told apart by the model only weakly, and an operator acts on them the same way: the sensor is
faulty, recalibrate or replace it. So the platform calls them one thing. The MODEL is untouched (its weights, thresholds
and probabilities are byte-identical); the merge happens on the model's OUTPUT, where per-type probabilities and flags
become a verdict. meter_frozen and meter_dropout stay separate (a stale channel is a different action).

What merges is a config decision (`merge:` in configs/detector_runtime.yaml); a config without the key merges nothing.
`MERGE` below is the contract the functions default to, so a caller and a test can use them without a config.
"""
from __future__ import annotations

from typing import Iterable, Mapping

MERGE: dict[str, tuple[str, ...]] = {
    "sensor_fault": ("meter_drift", "meter_noise", "meter_bias_current", "voltage_sensor_fault"),
}


def configured_merge(runtime_cfg: Mapping | None = None) -> dict[str, tuple[str, ...]]:
    """The merge map a runtime config declares (`merge: {merged_type: [model types]}`); no key = no merge. Without a
    config given, the one the platform runs (configs/detector_runtime.yaml, or what EMS_DETECTOR_RUNTIME names)."""
    if runtime_cfg is None:
        from .runtime.open import runtime_config
        runtime_cfg = runtime_config()
    raw = (runtime_cfg or {}).get("merge") or {}
    out = {str(k): tuple(str(t) for t in v) for k, v in raw.items()}
    seen: dict[str, str] = {}
    for k, members in out.items():
        for t in members:
            if t in seen:
                raise ValueError(f"detector_runtime merge: {t} is in both {seen[t]} and {k}")
            seen[t] = k
    return out


def _inverse(merge: Mapping[str, Iterable[str]]) -> dict[str, str]:
    return {t: k for k, members in merge.items() for t in members}


def merge_label(t: str, merge: Mapping[str, Iterable[str]] | None = None) -> str:
    """The name a type is reported under: its merged name, or itself."""
    return _inverse(MERGE if merge is None else merge).get(t, t)


def merge_active(types: list[str], merge: Mapping[str, Iterable[str]] | None = None) -> list[str]:
    """The active types after the merge: any member active makes the merged type active; each name once, in the order of
    its first appearance."""
    inv = _inverse(MERGE if merge is None else merge)
    out: list[str] = []
    for t in types:
        name = inv.get(t, t)
        if name not in out:
            out.append(name)
    return out


def merge_probs(per_type_probs: dict[str, float], merge: Mapping[str, Iterable[str]] | None = None) -> dict[str, float]:
    """Per-type probabilities with each merged type's members summed into it; every other type unchanged. The model's
    classes are exclusive (one softmax), so the sum is the probability that the step is any of the members, and the
    total is preserved."""
    inv = _inverse(MERGE if merge is None else merge)
    out: dict[str, float] = {}
    for t, p in per_type_probs.items():
        name = inv.get(t, t)
        out[name] = out.get(name, 0.0) + float(p)
    return out


def merge_row(row, info: Mapping[str, Mapping], merge: Mapping[str, Iterable[str]]):
    """One detector output row (a pandas Series of the teammate's `combine`) with its active types merged. `info` is
    the bundle's labels.json (the texts of each type). The model's probability columns, `primary_anomaly` (which
    SHAP/LIME explain) and `confidence` are left as the model gave them; the active types and the texts that follow
    from them (category, suggested action, who decides) are those of the merged types. A row the merge does not
    change is returned as it is."""
    raw = [t for t in str(row["anomalies"]).split("|") if t and t != "normal"]
    names = merge_active(raw, merge)
    if names == raw:
        return row
    out = row.copy()
    out["anomalies"] = "|".join(names)
    out["anomalies_raw"] = "|".join(raw)
    out["category"] = " + ".join(sorted({info[n]["category_text"] for n in names}))
    # the teammate's rule (v4_predict.combine): two anomalies or a confidence under 0.7 is an unclear case
    conf = float(row.get("confidence") or 0.0)
    out["agent_action"] = (
        "UNCLEAR CASE (two anomalies or low confidence): flag, log, notify -> human decides. "
        + " / ".join(f"{n}: {info[n]['agent_action']}" for n in names)
        if len(names) == 2 or conf < 0.7 else info[names[0]]["agent_action"])
    out["needs_human"] = " / ".join(info[n]["human_decision"] for n in names)
    return out


__all__ = ["MERGE", "configured_merge", "merge_active", "merge_label", "merge_probs", "merge_row"]
