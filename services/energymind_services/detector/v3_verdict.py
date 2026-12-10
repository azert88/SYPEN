"""The ML teammate's v3 detector output -> VerdictV1 (v3 spec 5.3). One output row = one house, one 15-min step.

- probs: the model's own class probabilities folded into the contract's three classes, [normal, measurement_problem,
  physical_event], by the teammate's categories (labels.json): real grid / equipment events are physical; sensor
  problems and data manipulation are measurement problems. Not rescaled: the policy sees the model's probability.
- label: the detector's own decision (its per-type thresholds, the `anomalies` column), as the family of the active
  types; `unresolved` when the active types span both families, or when both families' probabilities are close
  (the smaller at least (1 - margin) of the larger).
- the detector's suggested action and "needs human" go to `window.detector` for display; `proposed_action` stays
  empty, so nothing the detector suggests can reach the policy.
"""
from __future__ import annotations

import hashlib
from datetime import timedelta
from zoneinfo import ZoneInfo

import pandas as pd

PHYSICAL, MEASUREMENT = "physical_event", "measurement_problem"
# v3 type -> (family, hypotheses, channels); channels marked * exist only on a PV/battery house
TYPES: dict[str, tuple[str, list[str], list[str]]] = {
    "localized_grid_outage": (PHYSICAL, ["outage"], ["v"]),
    "sustained_undervoltage": (PHYSICAL, ["grid_voltage_event"], ["v"]),
    "transformer_overload": (PHYSICAL, ["transformer_overload"], ["p"]),
    "battery_charge_failure": (PHYSICAL, ["battery_charge_failure"], ["soc*"]),
    "battery_discharge_failure": (PHYSICAL, ["battery_discharge_failure"], ["soc*"]),
    "pv_partial_shading": (PHYSICAL, ["pv_underperformance"], ["pv*"]),
    "meter_frozen": (MEASUREMENT, ["frozen_or_dropout"], ["p"]),
    "meter_dropout": (MEASUREMENT, ["frozen_or_dropout"], ["p"]),
    "meter_drift": (MEASUREMENT, ["sensor_drift:p"], ["p"]),
    "meter_noise": (MEASUREMENT, ["sensor_noise:p"], ["p"]),
    "meter_bias_current": (MEASUREMENT, ["sensor_bias:i"], ["i"]),
    "voltage_sensor_fault": (MEASUREMENT, ["sensor_bias:v", "sensor_scale:v"], ["v"]),
    "falsified_under_report": (MEASUREMENT, ["falsified_reporting"], ["p"]),
    "falsified_replay": (MEASUREMENT, ["delay_or_replay"], ["p"]),
    # the four sensor types reported as one (merge.py, configs/detector_runtime.yaml `merge`): the causes and channels of
    # the four together. The four entries above stay, so old data and the model's own columns still load.
    "sensor_fault": (MEASUREMENT, ["sensor_drift:p", "sensor_noise:p", "sensor_bias:i", "sensor_bias:v",
                                   "sensor_scale:v"], ["p", "i", "v"]),
}
# types derived from the model's output by the merge: the model has no p_<type> column for them, and their probability
# is already in the members' columns (counting it again would change the family folding)
DERIVED = frozenset({"sensor_fault"})
STEP = timedelta(minutes=15)


def cause_probs(row: pd.Series) -> dict[str, float]:
    """The model's class probabilities folded into the agent's causes (each class to the first cause TYPES maps it
    to, channel dropped), plus "normal": the agent's starting point when it weighs the evidence (design 2026-11-28)."""
    out: dict[str, float] = {}
    for t, (_, hyps, _) in TYPES.items():
        if t in DERIVED:
            continue
        kind = hyps[0].split(":")[0]
        out[kind] = out.get(kind, 0.0) + float(row[f"p_{t}"])
    out["normal"] = max(0.0, 1.0 - sum(out.values()))
    s = sum(out.values())
    return {k: round(v / s, 6) for k, v in out.items()} if s > 0 else out


def folded_probs(row: pd.Series) -> list[float]:
    meas = sum(float(row[f"p_{t}"]) for t, (fam, _, _) in TYPES.items() if fam == MEASUREMENT and t not in DERIVED)
    phys = sum(float(row[f"p_{t}"]) for t, (fam, _, _) in TYPES.items() if fam == PHYSICAL and t not in DERIVED)
    p = [max(0.0, 1.0 - meas - phys), meas, phys]
    s = sum(p)
    p = [round(x / s, 6) for x in p]
    p[0] = round(1.0 - p[1] - p[2], 6)            # sums to 1 exactly after rounding
    return p


def _label(active: list[str], probs: list[float], margin: float) -> str:
    families = {TYPES[t][0] for t in active}
    if len(families) > 1:
        return "unresolved"
    lo, hi = sorted(probs[1:])
    if lo > 0 and lo >= (1 - margin) * hi:
        return "unresolved"
    return families.pop()


def to_verdict(row: pd.Series, *, tz: ZoneInfo, model_version: str, run_id: str, shap: list[dict], margin: float,
               pv_houses: set[str]) -> dict:
    active = [t for t in str(row["anomalies"]).split("|") if t and t != "normal"]
    unknown = [t for t in active if t not in TYPES]
    if unknown:
        raise ValueError(f"v3 type(s) with no mapping: {', '.join(unknown)}")
    if not active:
        raise ValueError("a normal step is not posted as a verdict")
    house = str(row["house_id"])
    probs = folded_probs(row)
    label = _label(active, probs, margin)
    confidence = max(probs) if label == "unresolved" else probs[(None, MEASUREMENT, PHYSICAL).index(label)]
    hyps, chans = [], []
    for t in active:
        hyps += [h for h in TYPES[t][1] if h not in hyps]
        for ch in TYPES[t][2]:
            name = ch.rstrip("*")
            if (not ch.endswith("*") or house in pv_houses) and name not in chans:
                chans.append(name)
    start = pd.Timestamp(row["timestamp"]).to_pydatetime()
    start = start.replace(tzinfo=tz) if start.tzinfo is None else start
    p_cols = sorted(c for c in row.index if str(c).startswith("p_"))
    digest = hashlib.sha256(";".join(f"{c}={float(row[c]):.6f}" for c in p_cols).encode()).hexdigest()
    return {
        "incident_id": f"I-{house}-{start:%Y%m%dT%H%M}", "node_id": house,
        "start": start.isoformat(), "end": (start + STEP).isoformat(),
        "probs": probs, "label": label, "confidence": float(confidence),
        "channels": chans, "hypotheses": hyps,
        "top_features": [{"feature": s["feature"], "contribution": float(s["shap"])} for s in shap],
        "explanation": str(row.get("shap_top") or ""),
        "physics_checks": [], "missing": [], "proposed_action": "",
        "window": {"detector": {"types": active, **({"merged_from": str(row["anomalies_raw"]).split("|")}
                                                      if row.get("anomalies_raw") else {}),
                                "category": str(row.get("category") or ""),
                                "suggests": str(row.get("agent_action") or ""),
                                "human": str(row.get("needs_human") or ""),
                                "teammate_confidence": float(row.get("confidence") or 0.0),
                                # v4's review band: the strongest type is close to its threshold (a human check advised)
                                "review": bool(int(row.get("review") or 0))},
                   "cause_probs": cause_probs(row)},
        "window_id": f"W-{house}-{start:%Y%m%dT%H%M}", "content_hash": "sha256:" + digest,
        "model_run_id": run_id, "model_version": model_version, "topology_snapshot_id": "",
        "evidence_ids": [], "contradiction_ids": [], "novel_regime": None,
    }


__all__ = ["DERIVED", "MEASUREMENT", "PHYSICAL", "TYPES", "folded_probs", "to_verdict"]
