"""Operator interface (plan 2026-11-10 step 5): the queue puts what waits for a person first, the detail shows the laws
and what could not be used, and a decision is never taken here: it is forwarded to the approval service."""
from __future__ import annotations

import pytest

from test_service import DET, build, verdict_body

OPR = {"X-API-Key": "k-operator"}


@pytest.fixture()
def svc(tmp_path):
    client, app, clock, approvals, world = build(tmp_path, operator_api_key="k-operator")
    b = client.post("/v1/verdicts", json=verdict_body(), headers=DET).json()
    return client, b["investigation_id"]


def test_the_page_is_served_and_the_api_needs_the_operator_key(svc):
    client, _ = svc
    assert client.get("/operator").status_code == 200 and "operator.js" in client.get("/operator").text
    assert client.get("/operator/operator.js").status_code == 200
    assert client.get("/operator/../app.py").status_code == 404
    assert client.get("/v1/operator/queue", headers=DET).status_code == 403
    assert client.get("/v1/operator/queue").status_code in (401, 403)


def test_what_waits_for_a_person_comes_first(svc):
    client, inv = svc
    rows = client.get("/v1/operator/queue", headers=OPR).json()
    assert rows and rows[0]["investigation_id"] == inv and rows[0]["state"] == "awaiting_approval"
    assert rows[0]["pending"] >= 1


def test_the_detail_shows_causes_actions_and_what_could_not_be_used(svc):
    client, inv = svc
    d = client.get(f"/v1/operator/investigations/{inv}", headers=OPR).json()
    assert d["resource"]["proposal"]["hypotheses"] and d["resource"]["pending_approval_action_hashes"]
    assert "laws_not_checkable" in d and "context_source" in d and isinstance(d["context_gaps"], list)


def test_a_rejection_without_a_reason_is_refused_before_anything_is_sent(svc):
    client, inv = svc
    h = client.get(f"/v1/operator/investigations/{inv}", headers=OPR).json()["resource"]["pending_approval_action_hashes"][0]
    r = client.post("/v1/operator/decisions", headers=OPR,
                    json={"investigation_id": inv, "action_hash": h, "decision": "rejected", "reason": " "})
    assert r.status_code == 400


def test_without_an_approval_service_no_decision_is_possible(svc):
    client, inv = svc
    h = client.get(f"/v1/operator/investigations/{inv}", headers=OPR).json()["resource"]["pending_approval_action_hashes"][0]
    r = client.post("/v1/operator/decisions", headers=OPR,
                    json={"investigation_id": inv, "action_hash": h, "decision": "approved"})
    assert r.status_code == 503                 # the agent never records an approval itself


def test_a_decision_on_an_action_that_is_not_waiting_is_refused(svc, tmp_path):
    client, app, *_ = build(tmp_path / "b", operator_api_key="k-operator", approvals_url="http://127.0.0.1:9")
    b = client.post("/v1/verdicts", json=verdict_body(), headers=DET).json()
    r = client.post("/v1/operator/decisions", headers=OPR,
                    json={"investigation_id": b["investigation_id"], "action_hash": "sha256:" + "0" * 64,
                          "decision": "approved"})
    assert r.status_code == 409


def test_a_late_attribution_is_accepted_and_shown_as_model_behaviour(tmp_path):
    """Work item 2: the ML owner posts SHAP/LIME after the verdict; the operator sees it, labelled, beside the laws."""
    import json
    from pathlib import Path

    import energymind_contracts as c
    # its own agent: the shared fixture posts this same window first, and an identical window is now (2026-11-13)
    # absorbed into that house's episode instead of opening a new version
    client, *_ = build(tmp_path, operator_api_key="k-operator")
    inv = client.post("/v1/verdicts", json=verdict_body(model_run_id="M3"), headers=DET).json()["investigation_id"]
    d = client.get(f"/v1/operator/investigations/{inv}", headers=OPR).json()
    v = d["verdict"]
    art = json.loads((Path(c.__file__).resolve().parents[1] / "examples" / "60_explanation_artifact.json").read_text())
    art.update(node_id=v["node_id"], incident_id="ML-7", model_run_id=v["model_run_id"])
    assert client.post("/v1/attributions", json=art, headers=OPR).status_code == 403          # detector key only
    r = client.post("/v1/attributions", json=art, headers=DET)
    assert r.status_code == 202 and r.json()["incident_id"] == d["resource"]["incident_id"]
    shown = client.get(f"/v1/operator/investigations/{inv}", headers=OPR).json()["attribution"]
    assert shown["method"] == "shap" and shown["items"][0][0] == "v_mean_dev_7d"
    art.update(model_run_id="M-unknown")
    assert client.post("/v1/attributions", json=art, headers=DET).status_code == 404            # explains nothing we hold


# ---------------------------------------------------------------- physics-led cases (contract 2.5.0)
from datetime import datetime, timedelta, timezone  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import energymind_contracts as c  # noqa: E402
from energymind_agent.case.leads import Lead  # noqa: E402
from energymind_agent.infra.runtime_config import default_config  # noqa: E402
from energymind_agent.service.operator import build_router  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from test_coordinator import make, normalise_verdict  # noqa: E402
from test_episodes import window  # noqa: E402

_T0 = datetime(2026, 7, 14, 17, 0, tzinfo=timezone(timedelta(hours=1)))


class _FakeEngine:
    """Just enough of the engine for the operator router: investigations with a chosen state and request."""

    def __init__(self):
        self.rows: dict[str, tuple[str, str, c.InvestigationRequest, datetime]] = {}

    def add(self, thread, state, req, updated_at):
        self.rows[thread] = (state, thread, req, updated_at)

    def resource(self, thread):
        state, _, req, at = self.rows[thread]
        return c.InvestigationResource(
            investigation_id=thread, incident_id=req.incident.incident_id, incident_version=req.incident.incident_version,
            state=state, checks_used=0, llm_calls_used=0, trace_id=f"T-{thread}", updated_at=at,
            pending_approval_action_hashes=[])

    def snapshot(self, thread):
        return {"request": self.rows[thread][2].model_dump(mode="json")}

    def attribution_of(self, thread):
        return None


def _operator_client(engine):
    store = SimpleNamespace(list_investigations=lambda statuses: [(t, r[0], "") for t, r in engine.rows.items()])
    app = FastAPI()
    app.include_router(build_router(engine, store, SimpleNamespace(approvals_url=None, http_timeout_s=1),
                                    lambda *roles: (lambda: "operator"), default_config()))
    return TestClient(app)


def _physics(node, feeder, k=0):
    s = _T0 + timedelta(minutes=15 * k)
    return Lead(node_id=node, start=s, end=s + timedelta(minutes=15), origin="physics", channels=["v"], feeder_id=feeder,
                law_evidence_id="E-law-1", violated_laws=["kirchhoff_current"])


def test_the_detail_of_a_physics_only_incident_is_served(tmp_path):
    coord, *_ = make(tmp_path)
    req, _ = coord.ingest_lead(_physics("H12", "F1"))
    assert req.incident.verdicts == []
    engine = _FakeEngine()
    engine.add("INV-1", "proposing", req, _T0)
    client = _operator_client(engine)
    r = client.get("/v1/operator/investigations/INV-1")
    assert r.status_code == 200 and r.json()["verdict"]["node_id"] == "H12" and r.json()["verdict"]["origin"] == "physics"
    row = client.get("/v1/operator/queue").json()[0]
    assert row["node"] == "H12" and row["label"] is None and row["confidence"] is None and row["priority"] == 0


def test_physics_priority_applies_within_the_state_order_never_across_it(tmp_path):
    (tmp_path / "a").mkdir()
    coord, *_ = make(tmp_path / "a")
    phys_closed, _ = coord.ingest_lead(_physics("H01", "F1"))
    model_waiting, _ = coord.ingest_lead(Lead.from_verdict(
        normalise_verdict(window(0, node="H02"), source_tz="Africa/Tunis"), "F2"))
    phys_closed_2, _ = coord.ingest_lead(_physics("H03", "F3"))
    model_closed, _ = coord.ingest_lead(Lead.from_verdict(
        normalise_verdict(window(0, node="H04"), source_tz="Africa/Tunis"), "F4"))
    engine = _FakeEngine()
    engine.add("A-physics-closed", "closed", phys_closed, _T0)
    engine.add("B-model-awaiting", "awaiting_approval", model_waiting, _T0 - timedelta(hours=1))   # oldest of all
    engine.add("C-physics-closed-older", "closed", phys_closed_2, _T0 - timedelta(minutes=5))
    engine.add("D-model-closed-newest", "closed", model_closed, _T0 + timedelta(minutes=5))
    rows = _operator_client(engine).get("/v1/operator/queue").json()
    assert [r["investigation_id"] for r in rows] == [
        "B-model-awaiting",                                   # waiting for a person outranks any physics case
        "A-physics-closed", "C-physics-closed-older",         # then, inside the closed ones, physics first (newest first)
        "D-model-closed-newest"]                              # a newer model case does not pass physics ones


# ---------------------------------------------------------------- who opened each case (task 7)
def test_operator_queue_lists_physics_first_with_badge(tmp_path):
    coord, *_ = make(tmp_path)
    model, _ = coord.ingest_lead(Lead.from_verdict(normalise_verdict(window(0, node="H02"), source_tz="Africa/Tunis"), "F1"))
    both, _ = coord.ingest_lead(_physics("H02", "F1"))                       # same house, same feeder: joins the model case
    other, _ = coord.ingest_lead(_physics("H09", "F9"))
    model_only, _ = coord.ingest_lead(Lead.from_verdict(
        normalise_verdict(window(0, node="H05"), source_tz="Africa/Tunis"), "F5"))
    engine = _FakeEngine()
    engine.add("INV-model", "closed", model_only, _T0 + timedelta(minutes=9))          # newest, but model only
    engine.add("INV-both", "closed", both, _T0 + timedelta(minutes=3))
    engine.add("INV-physics", "closed", other, _T0)
    rows = _operator_client(engine).get("/v1/operator/queue").json()
    assert [r["investigation_id"] for r in rows] == ["INV-physics", "INV-both", "INV-model"]
    assert [r["origin"] for r in rows] == ["physics", "both", "model"]
    assert [r["priority"] for r in rows] == sorted(r["priority"] for r in rows)


def test_the_detail_of_an_unscored_case_shows_no_confidence_floor(tmp_path):
    """The policy floor (0.0) is an input to the policy, never a number a consumer may display (carried item b)."""
    from test_physics_lead_engine import _physics_env, _run
    eng, res, _ = _run(_physics_env(tmp_path))
    assert res.proposal is not None and res.proposal.confidence == 0.0         # the floor exists inside the engine ...
    store = SimpleNamespace(list_investigations=lambda statuses: [(res.investigation_id, res.state, "")])
    app = FastAPI()
    app.include_router(build_router(eng, store, SimpleNamespace(approvals_url=None, http_timeout_s=1),
                                    lambda *roles: (lambda: "operator"), default_config()))
    d = TestClient(app).get(f"/v1/operator/investigations/{res.investigation_id}").json()
    assert d["resource"]["proposal"]["confidence"] is None                      # ... and does not leave it
    assert d["origin"] == "physics" and "label" not in d["verdict"]


def test_the_detail_of_a_scored_case_keeps_its_confidence(svc):
    client, inv = svc
    d = client.get(f"/v1/operator/investigations/{inv}", headers=OPR).json()
    assert d["origin"] == "model" and d["resource"]["proposal"]["confidence"] == pytest.approx(
        d["resource"]["proposal"]["confidence"]) and d["resource"]["proposal"]["confidence"] is not None
    assert d["verdict"]["label"]


def test_the_console_never_prints_undefined_for_a_case_without_a_detector_score():
    from pathlib import Path
    js = (Path(__file__).resolve().parents[1] / "energymind_agent" / "service" / "static" / "operator.js").read_text(
        encoding="utf-8")
    assert "no detector score" in js and "originBadge" in js
    import re
    assert re.search(r"v\.label\s*\?\s*`Verdict: \$\{esc\(v\.label\)\}", js)    # the verdict line only when there is a label
