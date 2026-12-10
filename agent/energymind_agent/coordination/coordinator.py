"""Incident coordinator (plan Task 2): Phase 1 verdicts in, versioned and scoped investigation requests out.

Owns what the detector cannot: one incident per feeder event (a rotating-shedding outage of 13 houses is ONE incident),
monotonic versions (a new version invalidates older proposals and approvals), the under-trust memory (repeated
low-confidence detections), the scope token, and the constraints read from the policy file, never from the code.
"""
from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import energymind_contracts as c  # pyright: ignore[reportMissingImports]
from pydantic import ValidationError

from ..infra.clock import Clock
from ..infra.events import envelope
from ..case.leads import Lead
from ..infra.runtime_config import RuntimeConfig, default_config
from .scope import HmacScope
from ..infra.store import Store


def _zone(name: str) -> tzinfo:
    """An IANA zone from the tz database (Africa/Tunis, Europe/Paris...) or a fixed offset like +01:00."""
    if name and name[0] in "+-":
        try:
            sign = 1 if name[0] == "+" else -1
            hh, mm = name[1:].split(":")
            return timezone(sign * timedelta(hours=int(hh), minutes=int(mm)))
        except ValueError:
            raise ValueError(f"bad UTC offset {name!r}: use the form +01:00") from None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"unknown timezone {name!r}: use an IANA name such as Africa/Tunis, or +01:00") from None


def _aware(value, tz: timezone) -> datetime:
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=tz)


def normalise_verdict(raw: dict, *, source_tz: str) -> c.VerdictV1:
    """Phase 1 `Verdict.to_dict()` -> VerdictV1 (salvaged; the gaps are discarded here, see salvage_verdict)."""
    return salvage_verdict(raw, source_tz=source_tz)[0]


_CORE = ("probs", "label", "confidence")


def _keep_valid(items, model, label: str, gaps: list[str]) -> list:
    out = []
    for i, x in enumerate(items if isinstance(items, list) else []):
        try:
            out.append(model.model_validate(x).model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001 - a broken item is dropped and named
            gaps.append(f"verdict: {label} #{i} dropped ({type(exc).__name__})")
    return out


def salvage_verdict(raw: dict, *, source_tz: str) -> tuple[c.VerdictV1, list[str]]:
    """(verdict, gaps): the contract is the best case (plan 2026-11-10 section 2).

    Declares the timezone of naive timestamps (g8) and mints a deterministic evidence id when the detector gave none (the
    agent must always be able to cite its input). A part that breaks the contract is dropped and recorded; the NUMBERS
    are never invented: probabilities that cannot be used are rejected, and a label or confidence that disagrees with
    the verdict's own probabilities becomes `unresolved` with confidence max(probs).
    """
    if not isinstance(raw, dict):
        raise ValueError("verdict is not an object")
    gaps: list[str] = []
    d = dict(raw)
    if not d.get("node_id"):
        raise ValueError("verdict without node_id: the node cannot be identified")
    if not d.get("start") or not d.get("end"):
        raise ValueError("verdict without a time window (start, end)")
    tz = _zone(source_tz)
    d["start"], d["end"] = _aware(d["start"], tz), _aware(d["end"], tz)
    if d["end"] <= d["start"]:
        raise ValueError("verdict time window: end must be after start")
    known = set(c.VerdictV1.model_fields)
    for k in [k for k in d if k not in known]:
        d.pop(k)
        gaps.append(f"verdict: unknown field '{k}' ignored")
    if not d.get("evidence_ids"):
        d["evidence_ids"] = ["E-" + c.sha256_of({
            "node": d.get("node_id"), "start": d["start"].isoformat(), "end": d["end"].isoformat(),
            "run": d.get("model_run_id"), "label": d.get("label"), "probs": d.get("probs")})[7:17]]
    try:
        return c.VerdictV1.model_validate(d), gaps
    except ValidationError:
        pass
    # ---- optional parts: keep what is valid on its own ----
    if not d.get("incident_id") or not isinstance(d["incident_id"], str):
        d["incident_id"] = "pending"
    kinds = {h.value for h in c.HypothesisKind}
    hyps = [h for h in d.get("hypotheses") or [] if isinstance(h, str)]
    for h in [h for h in hyps if h.split(":", 1)[0] not in kinds]:
        gaps.append(f"verdict: unknown hypothesis '{h}' ignored")
    d["hypotheses"] = [h for h in hyps if h.split(":", 1)[0] in kinds]
    d["physics_checks"] = _keep_valid(d.get("physics_checks"), c.PhysicsCheckV1, "physics check", gaps)
    d["top_features"] = _keep_valid(d.get("top_features"), c.TopFeature, "top feature", gaps)
    for f in ("channels", "evidence_ids", "contradiction_ids", "missing"):
        if f in d:
            d[f] = [x for x in d[f] if isinstance(x, str)] if isinstance(d[f], list) else []
    if d.get("confidence_components") is not None:
        try:
            c.ConfidenceComponents.model_validate(d["confidence_components"])
        except Exception:  # noqa: BLE001
            d["confidence_components"] = None
            gaps.append("verdict: confidence_components ignored (invalid)")
    if d.get("novel_regime") not in (True, False, None):
        d["novel_regime"] = None                        # unknown regime is treated as novel by the policy
        gaps.append("verdict: novel_regime ignored (invalid): treated as unknown")
    for f, model_field in c.VerdictV1.model_fields.items():
        if f in d and model_field.annotation is str and not isinstance(d[f], str):
            d.pop(f)
            gaps.append(f"verdict: field '{f}' ignored (not text)")
    try:
        return c.VerdictV1.model_validate(d), gaps
    except ValidationError as exc:
        if not any(e["loc"] and e["loc"][0] in (*_CORE, "__root__") or not e["loc"] for e in exc.errors()):
            raise ValueError(f"verdict unusable: {exc.errors()[0]['msg']}") from None
    # ---- the numeric core: never invented ----
    probs = d.get("probs")
    ok = (isinstance(probs, list) and len(probs) == 3 and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in probs)
          and abs(sum(probs) - 1.0) <= 1e-3)
    if not ok:
        raise ValueError("verdict probabilities unusable (need 3 calibrated probabilities summing to 1): "
                         "the agent never invents a confidence")
    was = (d.get("label"), d.get("confidence"))
    d["label"], d["confidence"] = "unresolved", max(probs)
    gaps.append(f"verdict: label/confidence {was} disagree with probs: treated as unresolved, confidence max(probs)")
    return c.VerdictV1.model_validate(d), gaps


class LocalIncidentCoordinator:
    def __init__(self, store: Store, clock: Clock, scope: HmacScope, policy: dict, *,
                 config: RuntimeConfig | None = None, grid=None):
        self.store, self.clock, self.scope, self.policy = store, clock, scope, policy
        self.grid = grid       # GridPort (graph service): the authoritative feeder and section of a house
        self.unverified: set[str] = set()     # houses accepted on the caller's feeder while the grid was down
        self.cfg = config or default_config()
        self.deadline_s = self.cfg.investigation.deadline_s
        self.repeat_window_h = self.cfg.coordination.repeat_window_h
        self._lock = threading.Lock()

    # ---- under-trust memory ----
    def _record_detection(self, v: c.VerdictV1) -> None:
        if v.confidence <= self.policy["under_trust"]["max_conf"]:
            for ch in v.channels or [""]:
                self.store.detection_add(v.node_id, ch, self.clock.now().timestamp())

    def repeat_count(self, node_id: str, channels) -> int:
        since = (self.clock.now() - timedelta(hours=self.repeat_window_h)).timestamp()
        return max((self.store.detections_since(node_id, ch, since) for ch in (list(channels) or [""])), default=0)

    # ---- opening and updating incidents ----
    def ingest_raw(self, raw: dict, *, source_tz: str, feeder_id: str | None = None) -> c.InvestigationRequest | None:
        try:
            verdict, gaps = salvage_verdict(raw, source_tz=source_tz)
        except Exception as exc:  # noqa: BLE001 - whatever is wrong with the input, it stays visible
            self.store.rejected_add(raw, f"{type(exc).__name__}: {exc}"[:500])
            return None
        return self.ingest(verdict, feeder_id=feeder_id, input_gaps=gaps)

    def rejected(self) -> list[dict]:
        return self.store.rejected_list()

    def locate(self, node_id: str, claimed_feeder: str | None) -> tuple[str, str | None]:
        """(feeder, section) of a house from the grid service; the caller's claim is only checked against it."""
        if self.grid is None:
            if not claimed_feeder:
                raise ValueError("no feeder: give feeder_id, or configure the grid service")
            return claimed_feeder, None
        token = self.scope.issue("grid-lookup", 1, [node_id], None, ttl_s=self.cfg.coordination.scope_ttl_extra_s)
        try:
            g = c.GridContext.model_validate(self.grid.get_grid(node_id, token))
        except (ConnectionError, TimeoutError, OSError) as exc:
            if claimed_feeder:     # never lose a verdict because the graph service is down: keep it, unverified
                self.unverified.add(node_id)
                return claimed_feeder, None
            raise ValueError(f"grid service unreachable ({type(exc).__name__}) and no feeder given") from None
        except Exception as exc:  # noqa: BLE001 - an HTTP error from the grid service: same rule
            if claimed_feeder and type(exc).__name__ == "PortError" and getattr(exc, "status", 0) >= 500:
                self.unverified.add(node_id)
                return claimed_feeder, None
            raise
        if claimed_feeder and claimed_feeder != g.feeder_id:
            raise ValueError(f"caller says feeder {claimed_feeder!r} but the grid says {g.feeder_id!r} for {node_id}")
        return g.feeder_id, g.section_id

    def ingest(self, verdict: c.VerdictV1, *, feeder_id: str | None = None,
               input_gaps: list[str] | None = None) -> c.InvestigationRequest | None:
        return self.ingest_detail(verdict, feeder_id=feeder_id, input_gaps=input_gaps)[0]

    def _material(self, ep: dict | None, lead: Lead) -> str | None:
        """Why this lead needs a new investigation version, or None: it only extends its house's episode."""
        if ep is None:
            return "a new house in the incident"
        held = ep.get("origin", "model")                    # an episode stored before 2.5.0 came from a verdict
        v = lead.verdict
        if lead.origin == "physics":
            if held == "model":
                return "origin upgraded model -> physics"
            for law in lead.violated_laws:
                if law not in ep.get("violated_laws", []):
                    return f"new law violated: {law}"
        elif held == "physics":
            return "detector verdict joined physics lead"      # it brings the confidence
        cfg = self.cfg.coordination.episode
        if v is not None and ep.get("label") is not None and ep.get("confidence") is not None:
            if v.label != ep["label"]:
                return f"label changed ({ep['label']} -> {v.label})"
            for name in cfg.policy_lines:                     # the policy acts on these confidence lines: crossing one matters
                t = self.policy["thresholds"][name]
                if (v.confidence >= t) != (ep["confidence"] >= t):
                    return f"confidence crossed the policy's {name} ({ep['confidence']:.2f} -> {v.confidence:.2f})"
            if abs(v.confidence - ep["confidence"]) >= cfg.confidence_step:
                return f"confidence moved ({ep['confidence']:.2f} -> {v.confidence:.2f})"
        first = datetime.fromisoformat(ep["first_start"])
        if (lead.end - first) > cfg.growth_factor * (datetime.fromisoformat(ep["bumped_end"]) - first):
            return "the episode grew past its growth factor"
        return None

    def ingest_detail(self, verdict: c.VerdictV1, *, feeder_id: str | None = None,
                      input_gaps: list[str] | None = None) -> tuple[c.InvestigationRequest | None, dict]:
        """(request, info). No request: a normal verdict, or one absorbed into its house's episode (info says which
        incident and why)."""
        return self.ingest_lead(Lead.from_verdict(verdict, feeder_id), input_gaps=input_gaps)

    @staticmethod
    def priority(incident: dict) -> int:
        """Operator queue rank, lower first: a physics-only case 0 (nothing scored it), physics and model 1, model 2."""
        physics = any(x["origin"] == "physics" for x in incident.get("leads") or [])
        if physics:
            return 1 if incident.get("verdicts") else 0
        return 2

    def ingest_lead(self, lead: Lead, *, input_gaps: list[str] | None = None
                    ) -> tuple[c.InvestigationRequest | None, dict]:
        """(request, info) for a lead: a detector verdict or a violated physical law. No request: a normal verdict,
        or a lead absorbed into its house's episode (info says which incident and why)."""
        feeder_id, section_id = self.locate(lead.node_id, lead.feeder_id)
        verdict = lead.verdict
        if verdict is not None:
            self._record_detection(verdict)           # the under-trust memory counts detector verdicts only
            if verdict.label == "normal":
                return None, {"incident_id": None, "reason": "normal verdict: no incident"}
        with self._lock:
            inc = self._find(feeder_id, lead.start, lead.end)
            why = None
            if inc is not None:
                ep = (inc.get("episodes") or {}).get(lead.node_id)    # none = new house (or a pre-episode incident)
                why = self._material(ep, lead)
                if why is None:
                    ep["windows"] += 1
                    ep["last_end"] = max(ep["last_end"], lead.end.isoformat())
                    if verdict is not None:
                        # the newest verdict is kept with its episode: a late explanation of it still finds it (the
                        # investigation keeps the verdict of its version: nothing material changed)
                        ep["latest"] = verdict.model_copy(update={"incident_id": inc["incident_id"],
                                                                  "attribution": None}).model_dump(mode="json")
                        if verdict.attribution is not None:
                            kept = inc.setdefault("attributions", {}).get(lead.node_id)
                            if kept is None or (verdict.attribution.fidelity or 0.0) >= (kept.get("fidelity") or 0.0):
                                inc["attributions"][lead.node_id] = verdict.attribution.model_copy(
                                    update={"incident_id": inc["incident_id"]}).model_dump(mode="json")
                    self.store.incident_put(inc["incident_id"], inc["feeder_id"], inc)
                    return None, {"incident_id": inc["incident_id"], "absorbed": True,
                                  "investigation_id": f"INV-{inc['incident_id']}-{inc['version']}",
                                  "reason": f"extends the episode of {lead.node_id} ({ep['windows']} windows)"}
            if inc is None:
                number = self.store.next_counter("incident")
                inc = {"incident_id": f"INC-{feeder_id}-{number:04d}", "feeder_id": feeder_id, "version": 0,
                       "opened_at": self.clock.now().isoformat(), "verdicts": [], "extra_evidence": [],
                       "sections": [], "leads": []}
            if section_id and section_id not in inc.setdefault("sections", []):
                inc["sections"].append(section_id)
            if lead.node_id in self.unverified:
                inc["feeder_unverified"] = sorted({*inc.get("feeder_unverified", []), lead.node_id})
            inc.setdefault("input_gaps", {})[lead.node_id] = list(input_gaps or [])   # what was salvaged, visible
            old = (inc.get("episodes") or {}).get(lead.node_id)
            held = old.get("origin", "model") if old else lead.origin
            inc.setdefault("episodes", {})[lead.node_id] = {
                "first_start": old["first_start"] if old else lead.start.isoformat(),
                "last_end": lead.end.isoformat(), "bumped_end": lead.end.isoformat(),
                "windows": (old["windows"] + 1) if old else 1,
                # a physics lead has no label and no confidence: they come from the detector only
                "label": verdict.label if verdict else (old or {}).get("label"),
                "confidence": verdict.confidence if verdict else (old or {}).get("confidence"),
                "origin": lead.origin if held == lead.origin else "both",
                "violated_laws": sorted({*((old or {}).get("violated_laws") or []), *lead.violated_laws})}
            if verdict is not None:
                inc["verdicts"] = [v for v in inc["verdicts"] if v["node_id"] != lead.node_id]
                renamed = {"incident_id": inc["incident_id"]}
                if verdict.attribution is not None:      # the attribution explains THIS verdict: it follows the rename
                    renamed["attribution"] = verdict.attribution.model_copy(update={"incident_id": inc["incident_id"]})
                inc["verdicts"].append(verdict.model_copy(update=renamed).model_dump(mode="json"))
            self._put_lead(inc, lead)
            req = self._bump(inc, max_checks=self.cfg.investigation.max_checks)
            info = {"incident_id": inc["incident_id"]}
            if why is not None:
                info["reason"] = why
            return req, info

    @staticmethod
    def _put_lead(inc: dict, lead: Lead) -> None:
        """One lead per house and origin, in arrival order. A model lead is the verdict's window (it replaces the
        previous one, as the verdict does); a physics lead merges: the whole span, every law, the newest evidence."""
        leads = inc.setdefault("leads", [])
        prev = next((x for x in leads if x["node_id"] == lead.node_id and x["origin"] == lead.origin), None)
        ref = lead.ref().model_dump(mode="json")
        if prev is not None and lead.origin == "physics":
            ref["start"] = min(datetime.fromisoformat(prev["start"]), lead.start).isoformat()
            ref["end"] = max(datetime.fromisoformat(prev["end"]), lead.end).isoformat()
            ref["violated_laws"] = sorted({*prev["violated_laws"], *lead.violated_laws})
            ref["channels"] = sorted({*prev["channels"], *lead.channels})
            ref["law_evidence_id"] = lead.law_evidence_id or prev.get("law_evidence_id")
        inc["leads"] = [x for x in leads if x is not prev] + [ref]

    def attach_attribution(self, artifact: c.ExplanationArtifact) -> str | None:
        """A SHAP/LIME artifact that arrived after its verdict (contract 2.3.0). Incidents are renamed here, so it is
        matched on what both sides share: the node and the model run of the verdict it explains, and the hashed input
        (`input_hash` == the verdict's `content_hash`) whenever both state one, because a producer may write the same
        model run on every verdict. It is stored on that incident (shown, never evidence); when several artifacts
        explain one verdict the one whose producer states the higher fidelity is kept. Returns the incident id;
        None = it explains no verdict we hold (the caller makes that visible)."""
        def explains(v: dict) -> bool:
            if v["node_id"] != artifact.node_id or not v.get("model_run_id") or                     v["model_run_id"] != artifact.model_run_id:
                return False
            return not (artifact.input_hash and v.get("content_hash")) or v["content_hash"] == artifact.input_hash

        with self._lock:
            hits = [inc for inc in self.store.incidents_all()
                    if any(explains(v) for v in [*inc["verdicts"], *(e["latest"] for e in (inc.get("episodes") or {}
                                                                                      ).values() if e.get("latest"))])]
            if not hits:
                return None
            inc = max(hits, key=lambda x: x["opened_at"])       # no hash to tell them apart: the most recent incident
            kept = inc.setdefault("attributions", {}).get(artifact.node_id)
            if kept is None or (artifact.fidelity or 0.0) >= (kept.get("fidelity") or 0.0):
                inc["attributions"][artifact.node_id] = artifact.model_copy(
                    update={"incident_id": inc["incident_id"]}).model_dump(mode="json")
                self.store.incident_put(inc["incident_id"], inc["feeder_id"], inc)
            return inc["incident_id"]

    def add_evidence(self, incident_id: str, evidence_ids: list[str], *, remaining_checks: int) -> c.InvestigationRequest:
        """New incident version after a human asked for more evidence. Budget is not renewed (plan D10)."""
        with self._lock:
            inc = self.store.incident_get(incident_id)
            if inc is None:
                raise KeyError(incident_id)
            inc["extra_evidence"] = sorted({*inc["extra_evidence"], *evidence_ids})
            return self._bump(inc, max_checks=max(0, min(self.cfg.investigation.max_checks, remaining_checks)))

    def add_question(self, incident_id: str, question: str, previous: dict, *, remaining_checks: int
                     ) -> c.InvestigationRequest:
        """New incident version carrying an operator's question to the agent (sypen design 5.8). The diagnostic budget is
        not renewed: the agent answers with what is left and the free tools (context, graph, measurements, cases)."""
        with self._lock:
            inc = self.store.incident_get(incident_id)
            if inc is None:
                raise KeyError(incident_id)
            inc.setdefault("operator_questions", []).append({"question": question, "previous": previous})
            return self._bump(inc, max_checks=max(0, min(self.cfg.investigation.max_checks, remaining_checks)))

    # ---- internals ----
    def _find(self, feeder_id: str, start: datetime, end: datetime) -> dict | None:
        for inc in self.store.incidents_of_feeder(feeder_id):
            spans = [(x["start"], x["end"]) for x in [*inc["verdicts"], *(inc.get("leads") or [])]]
            if not spans:
                continue
            lo = min(datetime.fromisoformat(a) if isinstance(a, str) else a for a, _ in spans)
            hi = max(datetime.fromisoformat(b) if isinstance(b, str) else b for _, b in spans)
            ends = [datetime.fromisoformat(e["last_end"]) for e in (inc.get("episodes") or {}).values()]
            hi = max([hi, *ends])                      # an episode keeps its incident open while it grows
            margin = timedelta(seconds=self.cfg.coordination.group_margin_s)
            if start <= hi + margin and end >= lo - margin:
                return inc
        return None

    def _bump(self, inc: dict, *, max_checks: int) -> c.InvestigationRequest:
        inc["version"] += 1
        inc["verdicts"].sort(key=lambda x: (x["confidence"], x["node_id"]))   # most cautious first; leads keep arrival order
        verdicts = [c.VerdictV1.model_validate(x) for x in inc["verdicts"]]
        leads = [c.LeadRef.model_validate(x) for x in inc.get("leads") or []]
        nodes = sorted({*(v.node_id for v in verdicts), *(x.node_id for x in leads)})
        now = self.clock.now()
        basis = {"verdicts": sorted((v.node_id, sorted(v.evidence_ids)) for v in verdicts),
                 "extra": sorted(inc["extra_evidence"])}
        laws = sorted((x.node_id, x.law_evidence_id) for x in leads if x.law_evidence_id)
        if laws:                                       # absent for a verdict-only incident: its hash is unchanged
            basis["laws"] = laws
        evidence_version = c.sha256_of(basis)
        req = c.InvestigationRequest(
            idempotency_key=f"{inc['incident_id']}:v{inc['version']}",
            scope_token=self.scope.issue(inc["incident_id"], inc["version"], nodes, inc["feeder_id"],
                                         ttl_s=self.deadline_s + self.cfg.coordination.scope_ttl_extra_s),
            incident=c.IncidentSnapshot(
                incident_id=inc["incident_id"], incident_version=inc["version"], evidence_version=evidence_version,
                node_ids=nodes, feeder_id=inc["feeder_id"], opened_at=datetime.fromisoformat(inc["opened_at"]),
                verdicts=verdicts, leads=leads, feeder_evidence_ids=list(inc["extra_evidence"]),
                topology_snapshot_id=next((v.topology_snapshot_id for v in verdicts if v.topology_snapshot_id), None)),
            constraints=c.InvestigationConstraints(
                max_checks=max_checks, deadline=now + timedelta(seconds=self.deadline_s),
                allowed_actions=[a for a in self.policy["actions"] if a in {x.value for x in c.ActionType}],
                policy_version=self.policy["version"]))
        event = envelope("incident.updated.v1", req, entity_id=inc["incident_id"], entity_version=inc["version"],
                         correlation_id=inc["incident_id"], event_time=max(x.end for x in [*verdicts, *leads]), now=now,
                         asset_id=inc["feeder_id"])
        self.store.incident_commit(inc["incident_id"], inc["feeder_id"], inc, inc["version"], event=event)
        return req
