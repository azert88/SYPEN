"""The field actions, what each is worth, and the ranked list that goes with a proposal.

configs/actions.yaml says which action answers which cause, what evidence must be on file before it is proposed, which
value model prices it and what work order it opens; configs/value.yaml holds the parameters. This module reads them,
picks the actions the evidence supports (deterministically, never from text), computes each value with
coordination/value.py, claim-checks the wording of every value, and ranks: value first (the computable dinar equivalent,
largest first), then reversibility (automatic and reversible before human, before asset-changing), then the name.

The agent's model never writes any of this: it names a cause and a recommendation; the figures come from evidence.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import yaml

import energymind_contracts as c

from ..coordination import value as V
from .belief import NO_FAULT
from .catalog import CHECKS, LAWS, REASONING
from .claim_checker import check_value, extract_numbers
from .inquiry import Inquiry
from .locales import load_locale

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "actions.yaml"
_STATUSES = {"supported", "live"}
_LAW_STATUSES = {"violated", "verified"}


@dataclass(frozen=True)
class CauseRule:
    requires_any: tuple = ()
    requires_all: tuple = ()


@dataclass(frozen=True)
class Select:
    status: str
    exclusive: bool
    causes: dict


@dataclass(frozen=True)
class WorkOrderSpec:
    who: str
    due_minutes: int
    checklist: tuple


@dataclass(frozen=True)
class Entry:
    name: str
    select: Select | None
    value: dict
    work_order: WorkOrderSpec | None


@dataclass(frozen=True)
class ActionBook:
    name: str
    version: str                   # hash of actions.yaml AND value.yaml: pinned in every investigation
    max_actions: int
    entries: dict
    case_value: dict
    value: V.ValueConfig
    value_keys: dict = field(default_factory=dict)       # value model -> the quantity it measures (counted once per case)

    def value_key(self, model: str) -> str:
        return self.value_keys.get(model, model)


def _observation(obs: dict, where: str) -> dict:
    keys = [k for k in ("law", "check", "footprint") if k in obs]
    if len(keys) != 1:
        raise ValueError(f"{where}: an observation names exactly one of law, check, footprint")
    if "law" in obs:
        if obs["law"] not in LAWS or obs.get("status") not in _LAW_STATUSES:
            raise ValueError(f"{where}: law {obs['law']!r} (known: {sorted(LAWS)}) with status violated|verified")
    elif "check" in obs:
        spec = CHECKS.get(obs["check"])
        if spec is None or obs.get("outcome") not in spec.effects:
            raise ValueError(f"{where}: check {obs['check']!r} has no outcome {obs.get('outcome')!r}")
    elif not obs["footprint"]:
        raise ValueError(f"{where}: footprint needs a list of outcomes")
    return dict(obs)


def _select(name: str, raw: dict) -> Select:
    if raw["status"] not in _STATUSES:
        raise ValueError(f"{name}: select.status is supported or live")
    causes = {}
    for cause, rule in raw["causes"].items():
        if cause not in c.HYPOTHESIS_FAMILY:
            raise ValueError(f"{name}: unknown cause {cause!r} (not in the contract vocabulary)")
        causes[cause] = CauseRule(
            tuple(_observation(o, f"{name}.{cause}") for o in rule.get("requires_any") or []),
            tuple(_observation(o, f"{name}.{cause}") for o in rule.get("requires_all") or []))
        if not (causes[cause].requires_any or causes[cause].requires_all):
            raise ValueError(f"{name}.{cause}: an action is never proposed on a cause alone: name the evidence it needs")
    return Select(raw["status"], bool(raw.get("exclusive", False)), causes)


def load_book(actions_path: str | Path | None = None, value_path: str | Path | None = None) -> ActionBook:
    apath = Path(actions_path or os.environ.get("EM_ACTIONS_CONFIG") or DEFAULT_PATH)
    vpath = Path(value_path or os.environ.get("EM_VALUE_CONFIG") or V.DEFAULT_PATH)
    atext, vtext = apath.read_text(encoding="utf-8"), vpath.read_text(encoding="utf-8")
    d = yaml.safe_load(atext)
    cfg = V.load_value_config(vpath)
    known_actions = {a.value for a in c.ActionType}
    entries = {}
    for name, e in d["actions"].items():
        if name not in known_actions:
            raise ValueError(f"actions.yaml: {name!r} is not in the contract's action vocabulary")
        for cause, model in (e.get("value") or {}).items():
            if cause not in c.HYPOTHESIS_FAMILY or model not in V.MODELS:
                raise ValueError(f"{name}.value: {cause!r} -> {model!r} (unknown cause or value model)")
        wo = e.get("work_order")
        entries[name] = Entry(
            name, _select(name, e["select"]) if e.get("select") else None, dict(e.get("value") or {}),
            WorkOrderSpec(wo["who"], int(wo["due_minutes"]), tuple(wo["checklist"])) if wo else None)
    for model in (d.get("case_value") or {}).values():
        if model not in V.MODELS:
            raise ValueError(f"case_value: unknown value model {model!r}")
    for model in (d.get("value_keys") or {}):
        if model not in V.MODELS:
            raise ValueError(f"value_keys: unknown value model {model!r}")
    contract_max = next(m.le for m in c.RankedAction.model_fields["rank"].metadata if hasattr(m, "le"))
    top = int(d["ranking"]["max_actions"])
    if top < 1 or top > contract_max:
        raise ValueError(f"ranking.max_actions is between 1 and the contract's {contract_max}")
    return ActionBook(name=d["name"], version=c.sha256_of({"actions": atext, "value": vtext}), max_actions=top,
                      entries=entries, case_value=dict(d.get("case_value") or {}), value=cfg,
                      value_keys=dict(d.get("value_keys") or {}))


ACTIONS = load_book()


# ---------------------------------------------------------------- facts of a case
def facts_of(inq: Inquiry, step_minutes: int) -> V.Facts:
    """What the value models may read, taken from the investigation's own record (never from a label of the truth)."""
    inc = inq.request.incident
    spans = [(x.start, x.end) for x in [*inc.verdicts, *inc.leads]]
    live = [h for h in inq.hyps if h.status != "eliminated"]
    evidence: dict[str, list[str]] = {}
    for h in live:
        evidence.setdefault(h.kind, [])
        evidence[h.kind] += [e for e in h.supporting_evidence_ids if e not in evidence[h.kind]]
    return V.Facts(
        node_id=inq.primary.node_id, window_start=min(s for s, _ in spans), window_end=max(e for _, e in spans),
        step_minutes=step_minutes, results=tuple(inq.results), laws=tuple(inq.law_results),
        law_evidence_id=inq.law_evidence_id, notes=dict(inq.evidence_notes),
        live_causes=frozenset(h.kind for h in live),
        supported_causes=frozenset(h.kind for h in live if h.status == "supported"), cause_evidence=evidence,
        label=inq.primary.label)


def evidence_numbers(inq: Inquiry) -> dict[str, list[float]]:
    """The numbers each evidence record of the case holds: what a value driver read from evidence must match."""
    out: dict[str, list[float]] = {}
    for r in inq.results:
        if r.check.supported:
            nums = [x for x in (r.check.observed, r.check.expected_lo, r.check.expected_hi,
                                r.check.normalized_residual) if x is not None]
            out.setdefault(r.evidence_id, []).extend([*nums, *extract_numbers(r.check.note)])
    for x in inq.law_results:
        if x.status != "not_applicable" and inq.law_evidence_id:
            ch = x.check
            nums = [n for n in (ch.observed, ch.expected_lo, ch.expected_hi) if n is not None]
            out.setdefault(inq.law_evidence_id, []).extend([*nums, *extract_numbers(ch.note)])
    for eid, rec in inq.evidence_notes.items():
        out.setdefault(eid, []).extend(float(v) for v in (rec.get("summary") or {}).values()
                                       if isinstance(v, (int, float)) and not isinstance(v, bool))
    return out


# ---------------------------------------------------------------- which actions the evidence supports
@dataclass(frozen=True)
class Pick:
    action: str
    cause: str
    evidence_ids: tuple
    others: tuple = ()             # other causes this action also answers, with their evidence on file


def _observe(obs: dict, f: V.Facts) -> list[str] | None:
    """The evidence id(s) of an observation if it is on file, else None."""
    if "law" in obs:
        hit = V.find_law(f, obs["law"], obs["status"])
        return [f.law_evidence_id] if hit is not None and f.law_evidence_id else None
    if "check" in obs:
        r = V.find_check(f, obs["check"], obs["outcome"])
        return [r.evidence_id] if r is not None else None
    fp = V.find_footprint(f, obs["footprint"])
    return [fp[0]] if fp else None


def _match(rule: CauseRule, f: V.Facts) -> list[str] | None:
    ids: list[str] = []
    for obs in rule.requires_all:
        got = _observe(obs, f)
        if got is None:
            return None
        ids += got
    if rule.requires_any:
        found = [i for obs in rule.requires_any for i in (_observe(obs, f) or [])]
        if not found:
            return None
        ids += found
    return list(dict.fromkeys(ids))


def select(book: ActionBook, f: V.Facts, hyps: list[c.Hypothesis]) -> list[Pick]:
    """The field actions whose cause is in the case and whose evidence is on file. Deterministic: file order."""
    live = [h for h in hyps if h.status != "eliminated"]
    picks = []
    for name, entry in book.entries.items():
        sel = entry.select
        if sel is None:
            continue
        pool = f.supported_causes if sel.status == "supported" else f.live_causes
        found = []
        for cause, rule in sel.causes.items():
            if cause not in pool or (sel.exclusive and not (len(live) == 1 and live[0].kind == cause)):
                continue
            ids = _match(rule, f)
            if ids is not None:
                found.append((cause, ids))
        if found:
            picks.append(Pick(name, found[0][0], tuple(found[0][1]), tuple(x[0] for x in found[1:])))
    return picks


# ---------------------------------------------------------------- values
def _n(x: float, digits: int) -> str:
    return f"{x:.{digits}f}".rstrip("0").rstrip(".")


def _text_args(model: str, res: dict, digits: int) -> dict:
    fig, n = res.get("figures", {}), lambda x: _n(x, digits)           # noqa: E731
    base = {"eids": ", ".join(res.get("evidence_ids", [])), "amount": n(res.get("amount") or 0.0)}
    if model == "outage_customer_minutes":
        return {**base, "customers": n(fig["affected_customers"]), "minutes": n(fig["duration_minutes"])}
    if model == "billing_gap_tnd":
        tariff = next(d["value"] for d in res["drivers"] if d["name"] == "tariff_tnd_per_kwh")
        return {**base, "kwh": n(fig["kwh_gap"]), "hours": n(fig["window_hours"]), "tariff": n(tariff)}
    if model == "meter_misbilling_kwh":
        return {**base, "gap_w": n(fig["gap_w"]), "hours": n(fig["window_hours"])}
    if model == "overload_exposure":
        return {**base, "peak": n(res["amount"]), "hours": n(fig["window_hours"])}
    return {**base, "amount": n(fig["avoided_cost_tnd"])}                   # avoided_truck_roll


def _not_computed(model: str, reason: str, language: str, args: dict | None = None, *, failed: bool = False) -> c.ActionValue:
    text = load_locale(language)["value_reasons"].get(reason, reason)
    try:
        text = text.format(**(args or {}))
    except (KeyError, IndexError):
        pass
    return c.ActionValue(value_model=model, computable=False, reason=text[:300],
                         claim_check="failed" if failed else "not_run")


def to_value(res: dict, inq: Inquiry, f: V.Facts, book: ActionBook, language: str, rel_tol: float | None
             ) -> tuple[c.ActionValue, list[str]]:
    """(the value as the contract carries it, claim-check failures). A value whose wording fails the claim check is
    dropped: it is returned as not computable, with the failure as its reason."""
    model = res["value_model"]
    if not res["computable"]:
        return _not_computed(model, res["reason"], language), []
    loc = load_locale(language)
    digits = book.value.digits
    value = c.ActionValue(
        value_model=model, computable=True, unit=res["unit"], amount=res["amount"],
        tnd_equivalent=res.get("tnd_equivalent"), label=res.get("label"), figures=res.get("figures", {}),
        drivers=[c.ValueDriver(**d) for d in res["drivers"]], evidence_ids=res.get("evidence_ids", []),
        assumptions=res.get("assumptions", []), notes=[loc["value_notes"][k] for k in res.get("notes", [])],
        text=loc["value_text"][model].format(**_text_args(model, res, digits)))
    known = {*inq.evidence_ids, *(e for h in inq.hyps for e in (*h.supporting_evidence_ids, *h.contradicting_evidence_ids))}
    failures = check_value(
        value, value.text, known_ids=known, evidence_numbers=evidence_numbers(inq),
        window={"steps_observed": float(V.steps_observed(f)), "step_minutes": float(f.step_minutes)},
        params={k: (p.value, p.assumption) for k, p in book.value.params.items()}, rel_tol=rel_tol)
    if failures:
        return _not_computed(model, "claim_failed", language, {"why": "; ".join(failures)}, failed=True), failures
    return value.model_copy(update={"claim_check": "passed"}), []


def value_of(book: ActionBook, action: str, causes: list[str], f: V.Facts, inq: Inquiry, language: str,
             rel_tol: float | None) -> tuple[c.ActionValue, list[str]]:
    """The value of one action: the first computable model among the causes it answers (the picked cause first); if none
    computes, the first one's reason. An action with no model says so."""
    entry = book.entries.get(action)
    models = [(k, entry.value[k]) for k in dict.fromkeys(causes) if entry and k in entry.value]
    if not models:
        return _not_computed("none", "no_model", language), []
    first = None
    for _, model in models:
        value, failures = to_value(V.compute(model, f, book.value), inq, f, book, language, rel_tol)
        if value.computable or failures:
            return value, failures
        first = first or value
    return first, []


def case_value(book: ActionBook, f: V.Facts, inq: Inquiry, language: str, rel_tol: float | None
               ) -> tuple[c.ActionValue | None, list[str]]:
    """What the case delivers without any action (a benign event told apart from a fault). None when nothing applies:
    a case with no such value says nothing about one."""
    model = book.case_value.get("benign_separated")
    if model is None:
        return None, []
    value, failures = to_value(V.compute(model, f, book.value), inq, f, book, language, rel_tol)
    return (value if value.computable or failures else None), failures


# ---------------------------------------------------------------- work orders and ranking
def work_order_draft(book: ActionBook, action: str, node_id: str, now: datetime, language: str
                     ) -> c.WorkOrderDraft | None:
    spec = (book.entries.get(action) or Entry(action, None, {}, None)).work_order
    if spec is None:
        return None
    loc = load_locale(language)["work_order"]
    return c.WorkOrderDraft(who=loc["roles"][spec.who], what=loc["what"][action].format(node=node_id),
                            where=node_id, due=now + timedelta(minutes=spec.due_minutes),
                            checklist=[loc["steps"][k] for k in spec.checklist])


def _confidence(inq: Inquiry, causes: list[str]) -> tuple[float | None, str | None]:
    """The case's own weighed probability that one of these causes is the real one (estimates from measured checks);
    None when the evidence was not weighed. Never the detector's confidence under another name."""
    if not inq.belief or not causes:
        return None, None
    states = {NO_FAULT if k in REASONING.clean_data_is else k for k in causes}
    return round(min(1.0, sum(inq.belief.get(s, 0.0) for s in states)), 4), "weighed_belief"


def _reversibility(policy: dict, action: str) -> int:
    spec = policy["actions"][action]
    return 0 if spec["authority"] == "auto" else 1 + int(bool(spec["mutates_asset"]))


@dataclass
class Ranking:
    ranked: list = field(default_factory=list)            # c.RankedAction
    case_value: c.ActionValue | None = None
    failures: list = field(default_factory=list)          # claim-check failures of values (recorded, never hidden)


def rank(book: ActionBook, proposed: list[c.ProposedAction], picks: list[Pick], inq: Inquiry, policy: dict, *,
         now: datetime, language: str, step_minutes: int, rel_tol: float | None) -> Ranking:
    """Up to `max_actions` of the proposed actions, ranked: value first, then reversibility, then the action's name."""
    f = facts_of(inq, step_minutes)
    loc = load_locale(language)
    by_pick = {p.action: p for p in picks}
    live = [h.kind for h in inq.hyps if h.status != "eliminated"]
    out = Ranking()
    rows = []
    for a in {x.action: x for x in reversed(proposed)}.values():      # one entry per action (the first one proposed)
        pick = by_pick.get(a.action)
        answers = book.entries[a.action].value if a.action in book.entries else {}
        causes = [pick.cause, *pick.others] if pick else [k for k in live if k in answers]
        value, failures = value_of(book, a.action, causes, f, inq, language, rel_tol)
        out.failures += [f"{a.action}: {x}" for x in failures]
        tnd = value.tnd_equivalent if value.computable else None
        rows.append(((0 if tnd is not None else 1, -(tnd or 0.0), _reversibility(policy, a.action), a.action), a, pick,
                     causes, value))
    rows.sort(key=lambda r: r[0])
    for i, (_, a, pick, causes, value) in enumerate(rows[:book.max_actions], 1):
        ids = list(pick.evidence_ids) if pick else []
        why = loc["why"].format(rationale=a.rationale, cause=", ".join(causes), ids=", ".join(ids)) if ids else a.rationale
        conf, basis = _confidence(inq, causes)
        out.ranked.append(c.RankedAction(
            rank=i, action=a.action, action_hash=a.action_hash, authority=policy["actions"][a.action]["authority"],
            title=loc["actions"][a.action]["title"], why=why[:500], evidence_ids=ids, confidence=conf,
            confidence_basis=basis, value=value,
            work_order=work_order_draft(book, a.action, a.scope.node_id, now, language)
            if policy["actions"][a.action]["authority"] == "human" else None))
    out.case_value, more = case_value(book, f, inq, language, rel_tol)
    out.failures += [f"case value: {x}" for x in more]
    return out


def narrow(proposal: c.Proposal, kept: list[c.ProposedAction]) -> c.Proposal:
    """The proposal with fewer actions: the ranked list keeps only the actions still proposed, renumbered."""
    hashes = {a.action_hash for a in kept}
    ranked = [r for r in proposal.ranked_actions if r.action_hash in hashes]
    return proposal.model_copy(update={
        "proposed_actions": kept, "ranked_actions": [r.model_copy(update={"rank": i}) for i, r in enumerate(ranked, 1)]})


__all__ = ["ACTIONS", "ActionBook", "Pick", "Ranking", "case_value", "evidence_numbers", "facts_of", "load_book",
           "narrow", "rank", "select", "to_value", "value_of", "work_order_draft"]
