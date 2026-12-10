"""The EnergyMind platform (/platform): the project's one web deliverable.

Live: the feeder, incidents opening as verdicts arrive, the agent's reasoning as it happens (its own audit trail), the
replay of the ML team's detector output and a form to send any verdict. Incidents: the full case file with the
operator's controls. Evidence: the impact study. Integrations: every external piece, its owner, what is plugged in
and whether it answers (configs/platform.yaml).

Reading needs the `operator` or `ops` key. A DECISION is never taken here: the page calls /v1/operator/decisions, which
forwards it to the approval service under the operator's own key.
"""
from __future__ import annotations

import os
from pathlib import Path

import httpx
import yaml
import json
import queue
import time

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse

from .cases import RequestOpenIn, RequestReplyIn, audience_of, incident_rows, model_check
from .evidence import last_version, load_case, load_impact
from .series import house_series, transformer_series


def detector_results_path() -> Path:
    """The detector's measured test result (services benchmark.detector_eval): the stack's source (run_stack sets
    EM_DETECTOR_RESULTS), else v4's."""
    from ..infra.paths import RESULTS_DIR
    return Path(os.environ.get("EM_DETECTOR_RESULTS") or RESULTS_DIR.parent / "detector" / "v4_test.json")


def detector_macro_f1() -> str:
    """The macro F1 on the test blocks, read from the results file (never typed here); '(not measured here)' without it."""
    try:
        return f"{float(json.loads(detector_results_path().read_text(encoding='utf-8'))['macro_f1']):.2f}"
    except (OSError, ValueError, KeyError, TypeError):
        return "(not measured here)"


def noosphere_shared() -> list[dict]:
    """NOOSPHERE's `shared` entries with the measured numbers filled in from the results files."""
    return [{**e, "example": e["example"].format(macro_f1=detector_macro_f1())} if "{macro_f1}" in e["example"] else e
            for e in NOOSPHERE["shared"]]


# What sites share in the noosphere, what stays local and why, how a lesson travels (challenge goal 4).
NOOSPHERE = {
    "shared": [
        {"kind": "case_card", "what": "The verified cause of a reviewed case, the signature of the case "
         "(which checks and laws separated it, the channel, how long it lasted) and its outcome.",
         "example": "frozen or dropout on a smart three-phase meter, separated by the frozen-run check, "
         "confirmed by an operator"},
        {"kind": "calibration", "what": "Law tolerances and check thresholds learned "
         "per equipment class and cable type, with how they were learned.",
         "example": "the voltage-law tolerance learned on clean data for this feeder's cables"},
        {"kind": "detector_bundle", "what": "A model bundle with its leakage audit and its "
         "scores measured on held-out data.",
         "example": "our XGBoost detector, 0 suspect features, macro F1 {macro_f1} on blocks it never trained on"},
    ],
    "local": [
        {"what": "The raw readings of every meter", "why": "they reveal what people do at home (presence, "
         "appliances, habits); a peer never needs them to use a lesson"},
        {"what": "House identities and addresses", "why": "a card names an equipment class and a period, "
         "never a house"},
        {"what": "Operator decisions and approvals", "why": "accountability stays with the site that acted"},
        {"what": "The agent's audit trail", "why": "it holds the readings the agent reasoned on; only the "
         "reviewed outcome leaves the site"},
    ],
    "protocol": [
        {"text": "An operator reviews a closed case; only a reviewed outcome becomes a candidate card.",
         "status": "live"},
        {"text": "A curator checks the card for anything that identifies a house and sets its scope "
         "(equipment class, period), then publishes it.", "status": "live"},
        {"text": "Another site's agent retrieves cards by the similarity of their signature, as a hint that "
         "raises a cause to check, never as evidence.", "status": "live"},
        {"text": "A card expires with its scope; a card a peer's reviewed outcome contradicts is withdrawn.",
         "status": "design"},
        {"text": "A detector bundle travels only with its leakage audit and measured scores; a site serves "
         "it only once its own gate passes.", "status": "design"},
    ],
    "peers": [
        {"name": "Sfax", "kind": "a factory power line", "status": "design"},
        {"name": "Djerba", "kind": "a solar microgrid", "status": "design"},
        {"name": "Tunis, second district", "kind": "a smart-metered neighbourhood", "status": "design"},
    ],}


def shareable_package(settings) -> dict:
    """What this site would share, read from its own files: the law tolerances and check thresholds it learned on its
    clean history (feeder-wide values: no house data), and its detector bundle with the leakage audit."""
    out: dict = {"laws": [], "checks": {}, "snapshot": None, "detector": None}
    cal = Path(settings.calibration_dir) if settings.calibration_dir else None
    if cal and (cal / "laws.json").exists():
        d = json.loads((cal / "laws.json").read_text(encoding="utf-8"))
        out["snapshot"] = d.get("snapshot_id")
        for law, per in sorted((d.get("laws") or {}).items()):
            whole = per.get("*") if isinstance(per, dict) else None
            if whole:
                out["laws"].append({"law": law, "center": whole.get("center"), "half_width": whole.get("half_width"),
                                    "n": whole.get("n")})
    if cal and (cal / "current.json").exists():
        d = json.loads((cal / "current.json").read_text(encoding="utf-8"))
        out["checks"] = {k: v.get("*") for k, v in sorted((d.get("thresholds") or {}).items()) if isinstance(v, dict)}
    gate = detector_gate(settings.detector_audit)
    if gate:
        cfgp = Path(settings.detector_audit).parent / "model" / "model_config.json"
        feats = len(json.loads(cfgp.read_text(encoding="utf-8")).get("features") or []) if cfgp.exists() else None
        out["detector"] = {"model": gate.get("model"), "features": feats, **(gate.get("gate") or {})}
    return out


def detector_gate(audit_path: str | None) -> dict | None:
    """The detector bundle's leakage audit as Inside shows it: counts, when it ran, and whether the model changed since
    (its hashes no longer match the bundle's files). None when no audit file is configured."""
    import hashlib
    if not audit_path:
        return None
    p = Path(audit_path)
    if not p.exists():
        return {"model": None, "gate": {"audited": False}}
    rec = json.loads(p.read_text(encoding="utf-8"))
    hashes = rec.get("hashes") or {}
    now = {n: hashlib.sha256((p.parent / n).read_bytes()).hexdigest() if (p.parent / n).exists() else None
           for n in hashes}
    cfg = p.parent / "model" / "model_config.json"
    model = json.loads(cfg.read_text(encoding="utf-8")).get("model") if cfg.exists() else None
    return {"model": model, "gate": {"audited": True, "suspect": rec.get("suspect"), "expected": rec.get("expected"),
                                     "rows": rec.get("rows"), "ran_at": rec.get("ran_at"), "stale": now != hashes}}
from .operator import ALL_STATES, _origin, investigation_detail

STATIC = Path(__file__).resolve().parent / "static" / "platform-classic"      # the vanilla UI, kept as a fallback
NEXT = Path(__file__).resolve().parent / "static" / "platform"                # the Next.js static export (/platform)
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "platform.yaml"
_HIDDEN = {"prev_hash", "hash", "kind"}          # chain bookkeeping, not information


def load_platform_config(path: str | None = None) -> dict:
    return yaml.safe_load(Path(path or os.environ.get("EM_PLATFORM_CONFIG_PATH") or DEFAULT_CONFIG)
                          .read_text(encoding="utf-8"))


def _url(settings, port: dict) -> str | None:
    if not port.get("setting"):
        return None
    v = getattr(settings, port["setting"], None)
    if v is None and port.get("fallback"):
        v = getattr(settings, port["fallback"], None)
    return v if isinstance(v, str) else None


def hide_power(x, refused: set):
    """The stream's live figures without the consumption of the houses whose customer refused STEG's view."""
    if not refused:
        return x
    if isinstance(x, list):
        return [hide_power(v, refused) for v in x]
    if isinstance(x, dict):
        return {k: ({h: p for h, p in v.items() if h not in refused} if k == "power_kw" and isinstance(v, dict)
                    else hide_power(v, refused)) for k, v in x.items()}
    return x


def build_router(engine, store, audit, settings, require, ports, cfg_path: str | None = None,
                 scope=None, bus=None, role_of=None, record_outcome=None, vault=None, clock=None) -> APIRouter:
    pcfg = load_platform_config(cfg_path or settings.platform_config_path)
    live = pcfg["live"]
    r = APIRouter()
    read = [Depends(require("operator", "ops"))]
    # the technical manager reads the anomaly views (never writes): the same GET routes with their role added
    see = [Depends(require("operator", "ops", "tech_manager"))]

    # ---------------- the page ----------------
    @r.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/platform")

    @r.get("/platform-classic", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})

    types = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".woff2": "font/woff2"}

    @r.get("/platform-classic/{path:path}", include_in_schema=False)
    def asset(path: str):
        f = (STATIC / path).resolve()
        folder = f.parent.relative_to(STATIC.resolve()).as_posix() if f.is_relative_to(STATIC.resolve()) else None
        if folder not in (".", "js", "fonts") or not f.is_file() or f.suffix not in types:
            raise HTTPException(404)
        return FileResponse(f, media_type=types[f.suffix],
                            headers={"Cache-Control": "public, max-age=86400" if f.suffix == ".woff2" else "no-cache"})

    # the Next.js export: a real file, else `<path>.html` / `<path>/index.html` (its routes), else index.html for a path
    # without an extension (client-side routing); a missing asset (has an extension) stays a 404
    @r.api_route("/platform", methods=["GET", "HEAD"], include_in_schema=False)
    @r.api_route("/platform/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)     # Next prefetches with HEAD
    def next_app(path: str = ""):
        root = NEXT.resolve()
        base = (root / path).resolve()
        if not base.is_relative_to(root):
            raise HTTPException(404)
        # Next 16 prefetches a segment as `__next.<group>.a.b.__PAGE__.txt`; the export writes `__next.<group>/a/b/__PAGE__.txt`
        seg = base.name.split(".")
        dotted = (base.parent / ".".join(seg[:2]) / "/".join(seg[2:-2]) / ".".join(seg[-2:])
                  if base.name.startswith("__next.") and base.suffix == ".txt" and seg[3:] else base)
        for f in (base, dotted.resolve(), base.with_name(base.name + ".html"), base / "index.html"):
            if f.is_file() and f.is_relative_to(root):
                immutable = f.relative_to(root).parts[:2] == ("_next", "static")
                return FileResponse(f, headers={"Cache-Control": "public, max-age=31536000, immutable" if immutable
                                                else "no-cache"})
        if base.suffix or not (root / "index.html").is_file():
            raise HTTPException(404)
        return FileResponse(root / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})

    # ---------------- live ----------------
    @r.get("/v1/platform/incidents", dependencies=see)
    def incidents():
        floor = float(live.get("hide_below", 0.0))
        recorded = {e.get("incident_id") for e in audit.read() if e.get("type") == "outcome_reviewed"}
        return [{**r, "cause_recorded": r["incident_id"] in recorded} for r in incident_rows(engine, store, pcfg)
                if r.get("confidence") is None or r["confidence"] >= floor][:live["incidents"]]

    @r.get("/v1/platform/incidents/{investigation_id}", dependencies=see)
    def incident(investigation_id: str):
        from .scorecard import decisions_of
        d = investigation_detail(engine, investigation_id)
        iid = d["resource"]["incident_id"]
        rows = list(audit.read())
        trace = [{k: v for k, v in e.items() if k not in _HIDDEN} for e in rows if e.get("incident_id") == iid]
        kinds = sorted({h["kind"] for h in (d["resource"].get("proposal") or {}).get("hypotheses", [])
                        if h.get("status") == "supported"})
        replies = store.customer_replies(iid)           # the customer's answer, as the operator sees it on the case
        return {**d, "trace": last_version(trace), "approved": list(decisions_of(rows)["approved"]), "audience": audience_of(kinds, pcfg["audience"]),
                "model_check": model_check(engine.snapshot(investigation_id) or {}),
                "customer_reply": replies[-1] if replies else None, "customer_replies": replies}

    # ---------------- what customers ask STEG, and the operator's reply ----------------
    @r.get("/v1/platform/requests", dependencies=read)
    def customer_requests(status: str | None = None, house: str | None = None):
        rows = store.threads(house, status)
        return {"requests": rows, "open": sum(1 for x in store.requests() if x["status"] == "open")}

    @r.post("/v1/platform/requests", status_code=201)
    def open_request(body: RequestOpenIn, role: str = Depends(require("operator"))):
        """STEG writes first to one household (it appears in that client's space only)."""
        if not body.text.strip():
            raise HTTPException(422, "the message is empty")
        rid = store.request_open(body.house, body.subject.strip(), body.text.strip(), "steg", clock.now().isoformat(), role)
        audit.append({"type": "request_opened", "request_id": rid, "house": body.house, "origin": "steg",
                      "text_chars": len(body.text)})
        return store.request_thread(rid)

    @r.post("/v1/platform/requests/{request_id}/close")
    def close_request(request_id: str, role: str = Depends(require("operator"))):
        if not store.request_close(request_id):
            raise HTTPException(404, f"no request {request_id}")
        audit.append({"type": "request_closed", "request_id": request_id, "role": role})
        return store.request_thread(request_id)

    @r.post("/v1/platform/requests/{request_id}/reply")
    def reply_to_request(request_id: str, body: RequestReplyIn, role: str = Depends(require("operator"))):
        if store.request_get(request_id) is None:
            raise HTTPException(404, f"no request {request_id}")
        if not body.text.strip():
            raise HTTPException(422, "the reply is empty")
        store.request_reply(request_id, body.text.strip(), role, clock.now().isoformat())
        audit.append({"type": "request_replied", "request_id": request_id, "role": role, "reply_chars": len(body.text)})
        return store.request_thread(request_id)

    @r.get("/v1/platform/events", dependencies=see)
    def events(after: int = 0):
        """The agent's audit trail from position `after` on (the page polls with the `next` it was given). A restart
        of the agent keeps the trail, so a cursor stays valid."""
        rows = audit.read()
        after = max(0, min(after, len(rows)))
        page_ = rows[after:after + live["events_page"]]
        return {"events": [{"seq": after + i, **{k: v for k, v in e.items() if k not in _HIDDEN}}
                           for i, e in enumerate(page_)], "next": after + len(page_), "total": len(rows)}

    # ---------------- the live stream (server-sent events) ----------------
    @r.get("/v1/platform/stream")
    def stream(request: Request, key: str | None = None, after: int | None = None, budget: int = 1,
               max_events: int | None = None, last_event_id: str | None = Header(default=None)):
        """Audit entries pushed as they are written (`id:` = their position in the log, so a reconnecting browser's
        Last-Event-ID resumes exactly), and the LLM budget every few seconds. EventSource cannot send headers: the
        key comes in the query."""
        if role_of is None or bus is None:
            raise HTTPException(503, "live stream not available")
        role = role_of(key or request.headers.get("x-api-key"))
        if role not in ("operator", "ops"):
            raise HTTPException(403, f"role '{role}' may not read the platform")
        q = bus.subscribe()                          # before reading the backlog: nothing falls in between
        rows = audit.read()
        if last_event_id and last_event_id.strip().isdigit():
            start = int(last_event_id) + 1
        elif after is not None:
            start = after
        else:
            start = max(0, len(rows) - live["events_page"])
        every, keep = float(live["stream_budget_s"]), float(live["stream_keepalive_s"])

        def msg(event: str, data: dict, seq: int | None = None) -> str:
            head = f"id: {seq}\n" if seq is not None else ""
            return f"{head}event: {event}\ndata: {json.dumps(data, default=str, ensure_ascii=False)}\n\n"

        def gen():
            sent, last = 0, start - 1
            try:
                for seq in range(max(start, 0), len(rows)):
                    yield msg("audit", {"seq": seq, **{k: v for k, v in rows[seq].items() if k not in _HIDDEN}}, seq)
                    last, sent = seq, sent + 1
                    if max_events and sent >= max_events:
                        return
                next_budget = time.monotonic()
                quiet_since = time.monotonic()
                while True:
                    now = time.monotonic()
                    if budget and now >= next_budget:
                        yield msg("budget", engine.agent_budget())
                        next_budget, sent = now + every, sent + 1
                        if max_events and sent >= max_events:
                            return
                    try:
                        seq, entry = q.get(timeout=max(0.05, min(next_budget - time.monotonic() if budget else keep,
                                                                    keep)))
                    except queue.Empty:
                        if time.monotonic() - quiet_since >= keep:
                            yield ": keep-alive\n\n"
                            quiet_since = time.monotonic()
                        continue
                    if seq <= last:
                        continue
                    yield msg("audit", {"seq": seq, **{k: v for k, v in entry.items() if k not in _HIDDEN}}, seq)
                    last, sent, quiet_since = seq, sent + 1, time.monotonic()
                    if max_events and sent >= max_events:
                        return
            finally:
                bus.unsubscribe(q)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @r.get("/v1/platform/feeder", dependencies=see)
    def feeder():
        """The feeder as the node context describes it: buses, branches, houses on their buses."""
        nc = getattr(ports, "node_context", None)
        houses = sorted({x["node"] for x in incidents() if x.get("node")})
        probe = houses[0] if houses else os.environ.get("EM_PLATFORM_PROBE_NODE", "house_01")
        if nc is None:
            return {"source": "none", "houses": [{"house": h, "bus": None} for h in houses], "buses": [], "branches": []}
        # a read-only token for this one house, as short-lived as the platform config says (the node context service
        # refuses unsigned reads)
        token = scope.issue("platform-feeder", 1, [probe], None, ttl_s=live["scope_ttl_s"]) if scope else ""
        try:
            d = nc.get_node_context(probe, token)
        except Exception as exc:  # noqa: BLE001 - no graph: the platform still lists houses
            why = getattr(exc, "message", None) or type(exc).__name__          # the graph service's own words
            return {"source": f"unavailable: {str(why)[:160]}",
                    "houses": [{"house": h, "bus": None} for h in houses], "buses": [], "branches": []}
        zone = (d or {}).get("zone") or {}
        members = ((d or {}).get("boundary") or {}).get("zone_members") or []
        asset_buses = zone.get("asset_buses") or {}
        hs = sorted(set(members) | set(asset_buses) | set(houses))
        meters = {(m.get("location") or {}).get("asset_id"): m for m in (d or {}).get("meters", [])
                  if (m.get("location") or {}).get("asset_id")}
        pv = {n["asset_id"]: n.get("pv_kwp") for n in (d or {}).get("neighbours", [])}
        own = (d or {}).get("asset") or {}
        pv[own.get("asset_id")] = own.get("pv_kwp")
        bmeter = next((m for m in (d or {}).get("meters", [])
                       if m.get("meter_id") == ((d or {}).get("boundary") or {}).get("meter_id")), None)
        ext = [e["bus_id"] for e in zone.get("ext_grids", [])]
        trafo_bus = ((bmeter or {}).get("location") or {}).get("bus_id") or (ext[0] if ext else None)

        def symbols(h: str) -> dict:
            chans = {ch["channel"] for ch in (meters.get(h) or {}).get("channels", [])}
            return {"meter_id": (meters.get(h) or {}).get("meter_id"), "pv_kwp": pv.get(h),
                    "has_pv": pv.get(h) is not None or "pv" in chans,
                    "battery_kwh": own.get("battery_kwh") if h == own.get("asset_id") else None,
                    "has_battery": "soc" in chans}
        return {"source": "node_context", "snapshot": (d or {}).get("topology_snapshot_id"), "trafo_bus": trafo_bus,
                "houses": [{"house": h, "bus": asset_buses.get(h), **symbols(h)} for h in hs],
                "buses": [b["bus_id"] for b in zone.get("buses", [])],
                "branches": [{"id": b["branch_id"], "from": b["from_bus"], "to": b["to_bus"], "type": b.get("type")}
                             for b in zone.get("branches", [])],
                "ext_grids": [e["bus_id"] for e in zone.get("ext_grids", [])],
                "boundary": ((d or {}).get("boundary") or {}).get("meter_id")}

    # ---------------- measured series for the charts (the window ends at the live replay clock) ----------------
    @r.get("/v1/platform/houses/{house}/series", dependencies=see)
    def house_series_route(house: str, hours: int | None = None):
        # the customer's own answer: a refusal hides their consumption here (detection reads the meter, not this route)
        if store.consent(house)["status"] == "refused":
            raise HTTPException(403, f"the customer of {house} refused to let STEG view their consumption")
        return house_series(ports, scope, settings, clock, pcfg, house, hours)

    @r.get("/v1/platform/houses/{house}/consent", dependencies=see)
    def house_consent(house: str):
        return store.consent(house)

    @r.get("/v1/platform/transformer/series", dependencies=see)
    def transformer_series_route(hours: int | None = None, house: str | None = None):
        """The feeder's boundary (transformer) meter. Any house of the feeder names it: `house`, else the first one with
        a case, else EM_PLATFORM_PROBE_NODE."""
        probe = house or next((x["node"] for x in incident_rows(engine, store, pcfg) if x.get("node")), None)             or os.environ.get("EM_PLATFORM_PROBE_NODE")
        if not probe:
            raise HTTPException(409, "no house is known to ask the node context for the transformer meter: pass ?house=")
        return transformer_series(ports, scope, settings, clock, pcfg, probe, hours)

    # ---------------- the agent, the case library, the graph explorer, the measured results ----------------
    @r.get("/v1/platform/agent", dependencies=read)
    def agent():
        spec = engine.agent.spec if engine.agent else None
        families = {k.value if hasattr(k, "value") else str(k): v
                    for k, v in __import__("energymind_contracts").HYPOTHESIS_FAMILY.items()}
        return {**engine.agent_budget(), "tools": list(spec.tools) if spec else [],
                "max_turns": spec.max_turns if spec else 0, "deadline_s": engine.cfg.investigation.deadline_s,
                "families": families}

    @r.get("/v1/platform/cases", dependencies=read)
    def cases():
        tool = __import__("energymind_contracts").ToolName.RETRIEVE_CASES.value
        retrievals = [{"incident_id": e.get("incident_id"), "status": e.get("status"), "ts": e.get("ts")}
                      for e in audit.read() if e.get("type") == "tool_call" and e.get("tool") == tool][-20:]
        if not settings.cases_url:
            return {"available": False, "why": "no case library configured (EM_CASES_URL)", "cards": [],
                    "retrievals": retrievals}
        try:
            resp = httpx.get(settings.cases_url.rstrip("/") + "/v1/cases/events", timeout=live["probe_timeout_s"])
            resp.raise_for_status()
            latest: dict = {}                   # the library's change log: one line per change; keep each card's last
            for e in resp.json():
                latest[e.get("case_id")] = e      # dicts keep first-seen order, so a card stays where it first appeared
            return {"available": True, "cards": list(latest.values()), "retrievals": retrievals}
        except Exception as exc:  # noqa: BLE001 - the page says why, it never shows an empty library as the truth
            return {"available": False, "why": f"case library unreachable ({type(exc).__name__})", "cards": [],
                    "retrievals": retrievals}

    # ---------------- the noosphere: what this site shares with others, what never leaves it, and why ----------------
    @r.get("/v1/platform/scorecard", dependencies=see)
    def scorecard_route():
        """Design 5.6: measured in the open; the inspection service adds its after-the-fact evaluation (counts)."""
        from .scorecard import scorecard
        evaluation, why = None, None
        if settings.inspection_url and settings.inspector_api_key is not None:
            try:
                resp = httpx.get(settings.inspection_url.rstrip("/") + "/v1/evaluation", timeout=3,
                                 headers={"X-API-Key": settings.inspector_api_key.get_secret_value()})
                resp.raise_for_status()
                evaluation = resp.json()
            except Exception as exc:  # noqa: BLE001 - the scorecard stands without it, and says why
                why = f"inspection service unreachable ({type(exc).__name__})"
        else:
            why = "no inspection service configured (EM_INSPECTION_URL)"
        return {**scorecard(audit.read(), evaluation), "evaluation_why": why}

    # ---------------- the actions: ranked, with their value, assumptions and evidence; the work orders; the pipeline ----
    @r.get("/v1/platform/actions/{investigation_id}", dependencies=read)
    def actions(investigation_id: str):
        """What the agent proposes to DO, ranked by the value computed from its evidence (then reversibility), with the
        numbers each value rests on, the assumptions it uses, the evidence it cites and the work order each approval
        would open. Authority is not here: the policy and the approver decide."""
        from ..case.field_actions import ACTIONS
        res = engine.resource(investigation_id)
        p = res.proposal
        if p is None:
            raise HTTPException(409, "the agent has not proposed yet")
        st = engine.snapshot(investigation_id) or {}
        evidence, resolved, executed = st.get("evidence") or {}, st.get("resolved") or {}, st.get("executed") or {}
        pending = set(res.pending_approval_action_hashes)

        def link(eid: str) -> dict:
            rec = evidence.get(eid) or {}
            return {"evidence_id": eid, "kind": rec.get("kind"), "produced_by": rec.get("produced_by"),
                    "summary": rec.get("summary") or {}, "href": f"/v1/platform/incidents/{investigation_id}#evidence:{eid}"}

        def row(r) -> dict:
            h = r.action_hash
            wo = store.workorder_by_action(h)
            ids = list(dict.fromkeys([*r.evidence_ids, *r.value.evidence_ids,
                                      *(d.evidence_id for d in r.value.drivers if d.evidence_id)]))
            return {**r.model_dump(mode="json"),
                    "state": "awaiting_approval" if h in pending else resolved.get(h) or
                    ("executed" if h in executed else (st.get("decisions") or {}).get(h, {}).get("outcome", "proposed")),
                    "policy_outcome": (st.get("decisions") or {}).get(h, {}).get("outcome"),
                    "evidence": [link(e) for e in ids],
                    "work_order_id": wo["work_order_id"] if wo else None,
                    "work_order_status": wo["status"] if wo else None}

        ranked = [row(r) for r in p.ranked_actions]
        used = {k for r in p.ranked_actions for k in r.value.assumptions}
        if p.case_value is not None:
            used |= set(p.case_value.assumptions)
        params = ACTIONS.value.params
        return {"investigation_id": investigation_id, "incident_id": p.incident_id, "version": p.incident_version,
                "language": p.explanation.language, "policy_version": engine.policy["version"],
                "actions_version": ACTIONS.version, "ranked": ranked,
                "case_value": ({**p.case_value.model_dump(mode="json"),
                                "evidence": [link(e) for e in p.case_value.evidence_ids]} if p.case_value else None),
                "assumptions": [{"key": k, "value": params[k].value, "unit": params[k].unit,
                                 "assumption": params[k].assumption, "source": params[k].source}
                                for k in sorted(used) if k in params],
                "not_claimed": sorted({n for r in p.ranked_actions for n in r.value.notes}
                                      | set(p.case_value.notes if p.case_value else [])),
                "not_computable": [r["action"] for r in ranked if not r["value"]["computable"]]}

    @r.get("/v1/platform/workorders/pending", dependencies=read)
    def workorders_pending():
        """Actions that send a person on site (they open a work order once approved) and wait for a decision, across
        every case: the operator approves them from the work orders page."""
        from ..case.field_actions import ACTIONS
        out = []
        for thread, _status, _deadline in store.list_investigations(["awaiting_approval"]):
            try:
                res = engine.resource(thread)
            except Exception:  # noqa: BLE001 - a broken row never hides the others
                continue
            p, pending = res.proposal, set(res.pending_approval_action_hashes)
            if p is not None and engine.stale_reason(thread):
                continue                      # resume would refuse it (409): a newer version, or the policy changed
            for a in (p.ranked_actions if p else []):
                entry = ACTIONS.entries.get(a.action)
                if a.action_hash in pending and entry is not None and entry.work_order is not None:
                    out.append({"investigation_id": thread, "incident_id": p.incident_id, "version": p.incident_version,
                                "action": a.action, "action_hash": a.action_hash, "title": a.title,
                                "node_id": next((x.scope.node_id for x in p.proposed_actions if x.action_hash == a.action_hash), None),
                                "work_order": a.work_order.model_dump(mode="json") if a.work_order else None,
                                "created_at": p.created_at.isoformat() if getattr(p, "created_at", None) else None})
        return {"pending": out}

    @r.get("/v1/platform/workorders", dependencies=read)
    def workorders(status: str | None = None, incident_id: str | None = None):
        from ..coordination import workorders as WO
        if status is not None and status not in WO.STATUSES:
            raise HTTPException(422, f"status is one of {', '.join(WO.STATUSES)}")
        rows = store.workorders(status, incident_id)
        return {"work_orders": [WO.as_contract(w).model_dump(mode="json") for w in rows],
                "counts": {s: sum(1 for w in store.workorders() if w["status"] == s) for s in WO.STATUSES}}

    @r.get("/v1/platform/pipeline", dependencies=read)
    def pipeline():
        """The platform in one line of counts: the stream, the detector's alarms, the investigations, the decisions and
        what is shared. From the stores and the audit; a figure a service would have to give, and that is not configured,
        is null with the reason."""
        from .scorecard import decisions_of
        counts = store.count_by_status()
        finished = ("closed", "failed", "superseded", "rejected_input")
        awaiting = 0
        for thread, _, _ in store.list_investigations(["awaiting_approval"]):
            try:
                awaiting += len(engine.resource(thread).pending_approval_action_hashes)
            except Exception:  # noqa: BLE001 - one unreadable case never hides the others
                continue
        decided = decisions_of(audit.read())
        incidents_ = store.incidents_all()
        alarms = sum(sum(int(e.get("windows") or 0) for e in (i.get("episodes") or {}).values()) or len(i.get("verdicts") or [])
                     for i in incidents_)
        houses, scored, why = None, None, None
        try:
            if settings.replay_url and settings.replay_admin_key is not None:
                scored = _replay("GET", "/v1/replay").get("events_done")
            else:
                why = "no replay service configured (EM_REPLAY_URL): the agent does not see the steps that raised no alarm"
        except HTTPException as exc:
            why = str(exc.detail)[:160]
        try:
            f = feeder()
            houses = len(f["houses"]) if f.get("source") == "node_context" else None
        except Exception:  # noqa: BLE001
            houses = None
        share, share_why = {"candidates": None, "sealed": None, "retrieved": None}, None
        if vault is None:
            share_why = "no Noosphere vault configured (EM_NOOSPHERE_DSN)"
        else:
            try:
                cards = vault.summary()["cards"]
                share = {"candidates": len(cards), "sealed": sum(1 for x in cards if x.get("card_id")),
                         "retrieved": sum(int(x.get("retrieved_count") or 0) for x in cards)}
            except Exception as exc:  # noqa: BLE001
                share_why = f"vault unavailable ({type(exc).__name__})"
        return {"stream": {"scored_steps": scored, "houses": houses, "reason": why},
                "detect": {"alarms": alarms},
                "investigate": {"open": sum(v for k, v in counts.items() if k not in finished),
                                "done": sum(counts.get(k, 0) for k in finished)},
                "decide": {"awaiting": awaiting, "approved": len(decided["approved"]),
                           "rejected": len(decided["rejected"]), "overridden": len(decided["overridden"])},
                "share": {**share, "reason": share_why}}

    @r.get("/v1/platform/noosphere", dependencies=see)
    def noosphere():
        try:
            f = feeder()
        except Exception:  # noqa: BLE001 - the page still explains the design without the drawing's facts
            f = {}
        lib = cases()
        return {
            "site": {"feeder": f.get("feeder") or "FDR-1", "houses": len(f.get("houses") or []),
                     "snapshot": f.get("snapshot")},
            **{**NOOSPHERE, "shared": noosphere_shared()},
            "package": shareable_package(settings),
            "cards": lib.get("cards", []), "retrievals": lib.get("retrievals", []),
            "library": {"available": lib.get("available"), "why": lib.get("why")},
        }

    @r.get("/v1/platform/explore/{asset_id}", dependencies=read)
    def explore(asset_id: str, relation: str, depth: int = 1):
        port = getattr(ports, "graph_explore", None)
        if port is None:
            raise HTTPException(503, "no grid graph configured (EM_NODE_CONTEXT_URL to the graph service)")
        token = scope.issue("platform-explore", 1, [asset_id], None, ttl_s=live["scope_ttl_s"]) if scope else ""
        try:
            return port.explore(asset_id, relation, depth, token)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"grid graph unavailable ({type(exc).__name__}: {str(exc)[:160]})") from None

    @r.get("/v1/platform/results", dependencies=see)
    def results():
        from ..infra.paths import RESULTS_DIR
        path = Path(os.environ.get("EM_AGENT_RESULTS") or RESULTS_DIR / "ml_impact_agent.json")
        # the detector measured by our scripts on the test blocks (services benchmark.detector_eval): the stack's
        # source (run_stack sets EM_DETECTOR_RESULTS), else v4's
        det = detector_results_path()
        detector = json.loads(det.read_text(encoding="utf-8")) if det.exists() else None
        # the same measurement after merging the four sensor-fault subtypes into one type (before / after)
        merged_path = det.with_name(f"{det.stem}_merged{det.suffix}")
        detector_merged = json.loads(merged_path.read_text(encoding="utf-8")) if merged_path.exists() else None
        # what running the agent costs, measured from its audit (services benchmark.running_cost)
        rc = Path(os.environ.get("EM_RUNNING_COST") or RESULTS_DIR / "running_cost.json")
        running = json.loads(rc.read_text(encoding="utf-8")) if rc.exists() else None
        # the weighing threshold, measured on held-out labelled events (services benchmark.belief_calibration)
        bc = Path(os.environ.get("EM_BELIEF_CALIBRATION") or RESULTS_DIR / "belief_calibration.json")
        belief_cal = {k: v for k, v in json.loads(bc.read_text(encoding="utf-8")).items() if k != "events"}             if bc.exists() else None
        if not path.exists():
            return {"available": False, "why": f"no evaluation at {path.name}: run agent/scripts/ml_impact_e2e.py",
                    "detector": detector, "detector_merged": detector_merged, "running": running,
                    "belief_calibration": belief_cal}
        d = json.loads(path.read_text(encoding="utf-8"))
        return {"available": True, "summary": d.get("summary", {}), "rows": d.get("rows", {}), "detector": detector,
                "detector_merged": detector_merged, "running": running, "belief_calibration": belief_cal,
                **{k: d.get(k) for k in ("from", "to", "dataset", "note")}}

    # ---------------- integrations ----------------
    @r.get("/v1/platform/integrations", dependencies=read)
    def integrations():
        out = []
        for port in pcfg["ports"]:
            row = {k: port.get(k) for k in ("port", "title", "owner", "env", "contract", "plug_in")}
            if port["port"] == "llm":
                h = engine.llm_health()
                row.update(url=settings.llm_model if h["configured"] else None,
                           status="off" if not h["configured"] else ("ok" if h["ok"] else "error"),
                           detail=h.get("last_error") or ("templates only" if not h["configured"] else ""),
                           plugged="Groq" if h["configured"] else "none")
                out.append(row)
                continue
            url = _url(settings, port)
            if not url:
                built_in = {"policy": "versioned policy file", "executor": "sandbox executor"}.get(port["port"])
                row.update(url=None, status="built-in" if built_in else "missing", plugged=built_in or "nothing",
                           detail=built_in or f"set {port['env']}")
                out.append(row)
                continue
            try:
                resp = httpx.get(url.rstrip("/") + port["probe"], timeout=live["probe_timeout_s"])
                if resp.status_code == 404 and port["probe"] != "/healthz":     # a teammate's service may have only this
                    resp = httpx.get(url.rstrip("/") + "/healthz", timeout=live["probe_timeout_s"])
                body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                row.update(url=url, status="ok" if resp.status_code < 400 else "error",
                           plugged="our stand-in" if body.get("stand_in") or port["port"] == "detector_source"
                           and body.get("replay") else "connected", detail=f"HTTP {resp.status_code}")
            except Exception as exc:  # noqa: BLE001 - a dead service is shown red, the page keeps working
                row.update(url=url, status="down", plugged="unreachable", detail=type(exc).__name__)
            out.append(row)
        return {"ports": out, "contract": __import__("energymind_contracts").CONTRACT_VERSION,
                "policy": {"version": engine.policy["version"], "thresholds": engine.policy["thresholds"]},
                "detector": detector_gate(settings.detector_audit), "demo_recorded": settings.demo_recorded}

    # ---------------- the replay of the ML team's detector output ----------------
    def _replay(method: str, path: str, body: dict | None = None):
        if not settings.replay_url or settings.replay_admin_key is None:
            raise HTTPException(503, "no replay service configured (EM_REPLAY_URL, EM_REPLAY_ADMIN_KEY)")
        try:
            resp = httpx.request(method, settings.replay_url.rstrip("/") + path, json=body, timeout=10,
                                 headers={"X-API-Key": settings.replay_admin_key.get_secret_value()})
        except httpx.TransportError as exc:
            raise HTTPException(503, f"replay service unreachable ({type(exc).__name__})") from None
        if resp.status_code >= 400:
            try:                              # the stream service's own sentence, not its JSON envelope
                detail = resp.json().get("detail") or resp.text
            except ValueError:
                detail = resp.text
            raise HTTPException(resp.status_code, str(detail)[:300])
        return resp.json()

    @r.get("/v1/platform/replay", dependencies=see)
    def replay_status():
        return hide_power(_replay("GET", "/v1/replay"), store.refused_houses())

    @r.post("/v1/platform/replay/start", dependencies=read)
    def replay_start(body: dict):
        return _replay("POST", "/v1/replay/start", {k: body.get(k) for k in ("from", "to", "nodes", "limit", "scenario")
                                                    if body.get(k) is not None})

    @r.get("/v1/platform/replay/scenarios", dependencies=see)
    def replay_scenarios():
        """The testbed's public scenario catalogue (no window, no truth); 404 on a dataset that declares none."""
        return _replay("GET", "/v1/replay/scenarios")

    @r.get("/v1/platform/replay/houses", dependencies=see)
    def replay_houses():
        """Each house's tier and type from the testbed (public, no truth); 404 on a dataset that declares none."""
        return _replay("GET", "/v1/replay/houses")

    @r.post("/v1/platform/replay/stop", dependencies=read)
    def replay_stop():
        return _replay("POST", "/v1/replay/stop")

    # ---------------- the case library's review: publish or decline candidate cards (challenge goal 4) ----------------
    def _library(method: str, path: str, body: dict | None = None):
        if not settings.cases_url or settings.cases_reviewer_key is None:
            raise HTTPException(503, "no case library review configured (EM_CASES_URL, EM_CASES_REVIEWER_KEY)")
        try:
            resp = httpx.request(method, settings.cases_url.rstrip("/") + path, json=body, timeout=10,
                                 headers={"X-API-Key": settings.cases_reviewer_key.get_secret_value()})
        except httpx.TransportError as exc:
            raise HTTPException(503, f"case library unreachable ({type(exc).__name__})") from None
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail") or resp.text
            except ValueError:
                detail = resp.text
            raise HTTPException(resp.status_code, str(detail)[:300])
        return resp.json()

    @r.get("/v1/platform/noosphere/candidates", dependencies=read)
    def candidates():
        return _library("GET", "/v1/cases/candidates")

    @r.post("/v1/platform/noosphere/candidates/{candidate_id}", dependencies=[Depends(require("operator"))])
    def review_candidate(candidate_id: str, body: dict):
        decision = {"approve": "approve", "decline": "reject", "reject": "reject"}.get(str(body.get("decision")))
        if decision is None:
            raise HTTPException(422, "decision is approve or decline")
        out = _library("POST", f"/v1/cases/candidates/{candidate_id}/review",
                       {"decision": decision, "scope": str(body.get("scope") or ""), "reason": str(body.get("reason") or "")})
        audit.append({"type": "card_reviewed", "candidate_id": candidate_id, "decision": decision,
                      "scope": body.get("scope") or "", "reviewer": "operator"})
        return out

    @r.post("/v1/platform/noosphere/cards/{case_id}/revoke", dependencies=[Depends(require("operator"))])
    def revoke_card(case_id: str, body: dict):
        """A published card withdrawn (wrong, outdated, a duplicate): retrieval stops returning it at once."""
        reason = str(body.get("reason") or "").strip()
        if not reason:
            raise HTTPException(422, "revoking a card needs a reason")
        out = _library("POST", f"/v1/cases/{case_id}/revoke", {"reason": reason})
        audit.append({"type": "card_revoked", "case_id": case_id, "reason": reason, "reviewer": "operator"})
        return out

    # ---------------- record the true cause of a decided case: a candidate card (challenge goal 4) ----------------
    @r.post("/v1/platform/incidents/{investigation_id}/outcome", dependencies=[Depends(require("operator"))])
    def record_cause(investigation_id: str, body: dict):
        import secrets
        from datetime import datetime, timezone

        import energymind_contracts as c
        state = engine.snapshot(investigation_id) if record_outcome else None
        if not record_outcome:
            raise HTTPException(503, "recording outcomes is not available on this service")
        if state is None or state.get("proposal") is None:
            raise HTTPException(409, "the agent has not proposed yet: a cause is recorded once the case is decided")
        prop = c.Proposal.model_validate(state["proposal"])
        evidence = list(prop.evidence_ids) or sorted((state.get("evidence") or {}).keys())[:1]
        try:
            out = c.ReviewedOutcome(outcome_id=f"O-{secrets.token_hex(4)}", incident_id=prop.incident_id,
                                    incident_version=prop.incident_version, verified_cause=body.get("verified_cause"),
                                    evidence_ids=evidence, reviewer_id="operator",
                                    source=body.get("source") or "operator",
                                    decided_at=datetime.now(timezone.utc))
        except Exception as exc:  # noqa: BLE001 - a cause the contract does not know, a bad source
            raise HTTPException(422, f"not a recordable outcome: {exc}"[:300]) from None
        return record_outcome(investigation_id, out)

    # ---------------- Try it: a visitor's fault on one house (the stream service injects and scores it) ----------------
    @r.post("/v1/platform/try", dependencies=read, status_code=202)
    def try_it(body: dict):
        return _replay("POST", "/v1/replay/inject", {"house": body.get("house"), "fault": body.get("fault")})

    @r.get("/v1/platform/try/faults", dependencies=read)
    def try_faults():
        return _replay("GET", "/v1/replay/faults")

    def _proposed(investigation_id: str) -> bool:
        try:
            return engine.resource(investigation_id).proposal is not None
        except Exception:  # noqa: BLE001 - an investigation this agent does not know has no proposal here
            return False

    @r.get("/v1/platform/try", dependencies=read)
    def try_list():
        """The visitor's injections. What was injected stays hidden until the agent has proposed, so the page can never
        show the answer before the agent reached its own; a fault the detector did not flag is shown at once."""
        out = []
        for row in _replay("GET", "/v1/replay/injections"):
            ids = row.get("investigation_ids") or []
            hidden = row.get("flagged") is not False and row.get("status") != "failed" and                 not any(_proposed(i) for i in ids)
            if hidden:
                row = {**row, "fault": None, "description": None, "params": None,
                       "status": "waiting for the agent's proposal" if row.get("status") in ("investigating", "done")
                       else row.get("status")}
            out.append(row)
        return out

    # ---------------- evidence: the impact study ----------------
    @r.get("/v1/platform/evidence", dependencies=read)
    def evidence():
        return load_impact()

    @r.get("/v1/platform/evidence/cases/{event}", dependencies=read)
    def evidence_case(event: int):
        got = load_case(event)
        if got is None:
            raise HTTPException(404, f"no case {event} in the impact study")
        return got

    return r


__all__ = ["build_router", "load_platform_config"]
