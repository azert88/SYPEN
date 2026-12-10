"""The scorecard (design 2026-11-27, 5.6): how the model, the agent and the escalations did, measured from the audit
trail in the open, plus the inspection service's after-the-fact evaluation of the agent's own closures (counts only,
never a per-case answer). A later version of a case replaces the earlier one."""
from __future__ import annotations

from statistics import median

# units a value is summed in: each stays apart (a customer-minute is never added to a dinar). Any other unit (a peak
# loading is a maximum, not a quantity) is counted, never summed.
SUMMED_UNITS = ("customer_minutes", "kWh", "TND", "truck_rolls_avoided")


def decisions_of(rows: list[dict]) -> dict[str, dict[str, dict]]:
    """The human decisions on actions, by action hash, from the audit alone: approved / rejected / overridden. An
    approval written before `action_approved` existed is read from its execution intent (a human approval id)."""
    out: dict[str, dict[str, dict]] = {"approved": {}, "rejected": {}, "overridden": {}}
    for e in rows:
        t, h = e.get("type"), e.get("action_hash")
        if t == "action_approved":
            out["approved"][h] = e
        elif t == "action_overridden":
            out["overridden"][h] = e
        elif t == "action_rejected":
            out["rejected"][h] = e
    seen = {h for d in out.values() for h in d} | {e.get("executed_hash") for e in out["overridden"].values()}
    for e in rows:
        if e.get("type") == "execution_intent" and e.get("approval_id") and e.get("action_hash") not in seen:
            out["approved"][e["action_hash"]] = e
    return out


def value_delivered(rows: list[dict]) -> dict:
    """What the approved actions addressed, summed per unit from the value entries the agent wrote when it proposed
    (`value_computed`) and the decisions people took. A value that could not be computed is counted as such, never
    replaced by a number; an overridden or rejected action delivers nothing; a case that told a benign event from a
    fault with nobody asked to decide counts its avoided dispatch. These are the values at stake in what was approved,
    under value.yaml's assumptions, not savings measured on a bill. Two approved actions that price the same quantity of
    the same case (value_key in configs/actions.yaml: the crew and the customer notice of one outage; a billing review and
    a security check of one billing gap) deliver it once, as do approvals of the same case in later incident versions:
    each (case, value_key) counts once, the latest version's, a computable one before one that is not."""
    valued: dict[str, dict] = {}
    case_vals: dict[str, dict] = {}
    open_reviews: dict[str, bool] = {}
    for e in rows:
        t, inc = e.get("type"), e.get("incident_id")
        if t == "proposal":
            case_vals.pop(inc, None)
            open_reviews[inc] = False
        elif t == "policy_decision" and e.get("outcome") == "review":
            open_reviews[inc] = True
        elif t == "value_computed":
            if e.get("action") == "case":
                case_vals[inc] = e
            elif e.get("action_hash"):
                valued[e["action_hash"]] = e
    decided = decisions_of(rows)
    units = {u: 0.0 for u in SUMMED_UNITS}
    other: dict[str, int] = {}
    computed = not_computable = 0

    def add(v: dict | None) -> None:
        nonlocal computed, not_computable
        if v is None or not v.get("computable"):
            not_computable += 1
        elif v.get("unit") in units:
            units[v["unit"]] += float(v["amount"])
            computed += 1
        else:
            other[v.get("unit")] = other.get(v.get("unit"), 0) + 1
            computed += 1

    once: dict[tuple, dict] = {}
    folded = 0
    for h in decided["approved"]:
        v = valued.get(h)
        if v is None or not v.get("value_key"):          # an older audit row (no key): counted as it always was
            add(v)
            continue
        key = (v.get("incident_id"), v["value_key"])
        if key in once:
            folded += 1
        if key not in once or (bool(v.get("computable")), v.get("incident_version") or 0) > (
                bool(once[key].get("computable")), once[key].get("incident_version") or 0):
            once[key] = v
    for v in once.values():
        add(v)
    cases = [v for inc, v in case_vals.items() if not open_reviews.get(inc)]
    for v in cases:
        add(v)
    return {"units": {u: round(x, 3) for u, x in units.items()}, "other_units_counted": other, "computed": computed,
            "not_computable": not_computable, "same_value_folded": folded, "cases_valued": len(cases),
            "actions": {k: len(v) for k, v in decided.items()},
            "note": "values at stake in what was approved, under the assumptions of configs/value.yaml; not savings "
                    "measured on a bill"}


def scorecard(rows: list[dict], evaluation: dict | None) -> dict:
    cases: dict[str, dict] = {}
    seconds: dict[str, float] = {}
    inspected: dict[str, bool] = {}
    tickets: set[str] = set()
    model = {"tested": 0, "confirmed": 0, "contradicted": 0}
    weighed = 0
    for e in rows:
        t, inc = e.get("type"), e.get("incident_id")
        if t == "proposal":
            cases[inc] = {"reason": e.get("escalation_reason") or "none", "decisions": []}
        elif t == "policy_decision" and inc in cases:
            cases[inc]["decisions"].append(e.get("outcome"))
        elif t == "investigation_timing" and e.get("seconds") is not None:
            seconds[inc] = float(e["seconds"])
        elif t == "execution_result" and e.get("action") == "request_inspection" and e.get("state") == "succeeded":
            tickets.add(inc)
        elif t == "inspection_reported":
            inspected[inc] = bool(e.get("confirmed"))
        elif t == "outcome_reviewed" and e.get("source") == "weighed":
            weighed += 1
        elif t == "model_lead_tested":
            model["tested"] += 1
            model["confirmed" if e.get("result") == "confirmed" else "contradicted"] += 1
    to_person: dict[str, int] = {}
    closed = not_acted = 0
    for c in cases.values():
        if "review" in c["decisions"]:
            reason = c["reason"] if c["reason"] != "none" else "policy"
            to_person[reason] = to_person.get(reason, 0) + 1
        elif "allow" in c["decisions"]:
            closed += 1                      # something ran, nothing waits for a person
        else:
            not_acted += 1                   # every action refused (e.g. evidence too old after a restart)
    times = list(seconds.values())
    return {"cases": len(cases), "closed_by_agent": closed, "not_acted": not_acted, "closed_by_weighing": weighed,
            "to_a_person": {"total": sum(to_person.values()), "by_reason": to_person},
            "inspections": {"confirmed": sum(inspected.values()),
                            "contradicted": sum(1 for v in inspected.values() if not v),
                            "pending": len(tickets - set(inspected))},
            "model": model, "value_delivered": value_delivered(rows),
            "seconds_to_decision": {"median": round(median(times), 1) if times else None, "n": len(times)},
            "evaluation": evaluation}


__all__ = ["SUMMED_UNITS", "decisions_of", "scorecard", "value_delivered"]
