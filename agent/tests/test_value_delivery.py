"""value_delivered on the scorecard, the pipeline counts, the platform's actions and work-order routes, the work-order
endpoints and the inspection report that closes a work order."""
from __future__ import annotations

import pytest

import energymind_contracts as c
from energymind_agent.service.scorecard import decisions_of, scorecard, value_delivered

from test_service import APP, DET, OPS, approve, build, started

OPR = {"X-API-Key": "k-operator"}
CLI = {"X-API-Key": "k-client"}
INS = {"X-API-Key": "k-inspector"}
H = {n: "sha256:" + f"{n:064x}" for n in range(1, 12)}


def value(inc, h, action, unit, amount, *, computable=True, tnd=None, key=None, version=1):
    return {"type": "value_computed", "incident_id": inc, "incident_version": version, "action": action, "action_hash": h,
            "value_model": "m", **({"value_key": key} if key else {}), "computable": computable, "unit": unit if computable else None,
            "amount": amount if computable else None, "tnd_equivalent": tnd, "reason": None if computable else "no"}


def case(inc, *vals, review=True):
    rows = [{"type": "proposal", "incident_id": inc, "escalation_reason": "none"}, *vals]
    if review:
        rows.append({"type": "policy_decision", "incident_id": inc, "action": "x", "outcome": "review"})
    return rows


def approved(inc, h, action="dispatch_crew"):
    return {"type": "action_approved", "incident_id": inc, "action": action, "action_hash": h, "executed_hash": h}


# ---------------------------------------------------------------- the arithmetic
def synthetic():
    return [
        *case("I-1", value("I-1", H[1], "dispatch_crew", "customer_minutes", 360.0),
              value("I-1", H[2], "notify_customers", "customer_minutes", 360.0)),
        approved("I-1", H[1]), {"type": "action_rejected", "incident_id": "I-1", "action_hash": H[2], "operator_id": "op-1"},
        *case("I-2", value("I-2", H[3], "billing_review", "TND", 2.5), value("I-2", H[4], "remote_meter_restart", "kWh", 1.2)),
        approved("I-2", H[3], "billing_review"), approved("I-2", H[4], "remote_meter_restart"),
        *case("I-3", value("I-3", H[5], "relief_plan", "peak_loading_pct", 123.0)), approved("I-3", H[5], "relief_plan"),
        *case("I-4", value("I-4", H[6], "dispatch_crew", "customer_minutes", 999.0)),
        {"type": "action_overridden", "incident_id": "I-4", "action_hash": H[6], "executed_hash": H[7]},
        *case("I-5", value("I-5", H[8], "billing_review", None, None, computable=False)), approved("I-5", H[8], "billing_review"),
        *case("I-6", value("I-6", None, "case", "truck_rolls_avoided", 1.0, tnd=190.0), review=False),
        *case("I-7", value("I-7", None, "case", "truck_rolls_avoided", 1.0, tnd=190.0), review=True),
        *case("I-8", value("I-8", H[9], "dispatch_crew", "customer_minutes", 50.0)),      # never decided: nothing delivered
    ]


def test_value_delivered_sums_each_unit_apart_from_the_audit_alone():
    v = value_delivered(synthetic())
    assert v["units"] == {"customer_minutes": 360.0, "kWh": 1.2, "TND": 2.5, "truck_rolls_avoided": 1.0}
    assert v["actions"] == {"approved": 5, "rejected": 1, "overridden": 1}
    assert v["not_computable"] == 1                                  # counted, never turned into a number
    assert v["computed"] == 5 and v["other_units_counted"] == {"peak_loading_pct": 1}      # a peak is counted, not summed
    assert v["cases_valued"] == 1                                    # the benign case nobody had to decide on


def test_a_rejected_overridden_or_undecided_action_delivers_nothing():
    rows = synthetic()
    assert value_delivered([r for r in rows if r.get("incident_id") in ("I-4", "I-8")])["units"] == {
        "customer_minutes": 0.0, "kWh": 0.0, "TND": 0.0, "truck_rolls_avoided": 0.0}


def test_a_later_proposal_of_a_case_replaces_the_values_of_the_earlier_one():
    rows = [*case("I-1", value("I-1", None, "case", "truck_rolls_avoided", 1.0), review=False),
            *case("I-1", value("I-1", None, "case", "truck_rolls_avoided", 1.0), review=True)]
    assert value_delivered(rows)["cases_valued"] == 0


def test_an_approval_from_before_action_approved_existed_is_read_from_its_intent():
    rows = [*case("I-1", value("I-1", H[1], "dispatch_crew", "customer_minutes", 60.0)),
            {"type": "execution_intent", "incident_id": "I-1", "action_hash": H[1], "approval_id": "A9", "authority": "human"},
            {"type": "execution_intent", "incident_id": "I-1", "action_hash": H[2], "approval_id": None, "authority": "auto"}]
    assert decisions_of(rows)["approved"].keys() == {H[1]}
    assert value_delivered(rows)["units"]["customer_minutes"] == 60.0


def test_two_approved_actions_that_price_the_same_value_of_one_case_count_it_once():
    # one outage: the crew and the customer notice both price its customer-minutes; the operator approves both
    outage = [*case("I-1", value("I-1", H[1], "dispatch_crew", "customer_minutes", 360.0, key="outage_customer_minutes"),
                    value("I-1", H[2], "notify_customers", "customer_minutes", 360.0, key="outage_customer_minutes")),
              approved("I-1", H[1]), approved("I-1", H[2], "notify_customers")]
    v = value_delivered(outage)
    assert v["units"]["customer_minutes"] == 360.0 and v["computed"] == 1 and v["same_value_folded"] == 1
    # one falsified meter: the billing review and the security check both price the billing gap
    meter = [*case("I-2", value("I-2", H[3], "billing_review", "TND", 12.5, key="billing_gap"),
                   value("I-2", H[4], "security_check", "TND", 12.5, key="billing_gap")),
             approved("I-2", H[3], "billing_review"), approved("I-2", H[4], "security_check")]
    assert value_delivered(meter)["units"]["TND"] == 12.5
    both = value_delivered(outage + meter)
    assert both["units"]["customer_minutes"] == 360.0 and both["units"]["TND"] == 12.5 and both["computed"] == 2
    # a different case with the same key is another quantity
    other = [*case("I-3", value("I-3", H[5], "dispatch_crew", "customer_minutes", 90.0, key="outage_customer_minutes")),
             approved("I-3", H[5])]
    assert value_delivered(outage + other)["units"]["customer_minutes"] == 450.0


def test_approvals_across_incident_versions_count_the_latest_once_and_a_computable_one_before_a_gap():
    rows = [*case("I-1", value("I-1", H[1], "dispatch_crew", "customer_minutes", 100.0, key="k", version=1)), approved("I-1", H[1]),
            *case("I-1", value("I-1", H[2], "dispatch_crew", "customer_minutes", 140.0, key="k", version=2)), approved("I-1", H[2])]
    assert value_delivered(rows)["units"]["customer_minutes"] == 140.0
    gap = [*case("I-2", value("I-2", H[3], "billing_review", None, None, computable=False, key="g", version=2)), approved("I-2", H[3], "billing_review"),
           *case("I-2", value("I-2", H[4], "security_check", "TND", 3.0, key="g", version=1)), approved("I-2", H[4], "security_check")]
    v = value_delivered(gap)
    assert v["units"]["TND"] == 3.0 and v["not_computable"] == 0 and v["computed"] == 1


def test_every_priced_action_of_the_book_has_its_value_key_and_the_audit_carries_it(svc):
    from energymind_agent.case.field_actions import ACTIONS
    models = {m for e in ACTIONS.entries.values() for m in e.value.values()}
    assert ACTIONS.value_key("outage_customer_minutes") == "outage_customer_minutes" and models
    assert ACTIONS.value_key("billing_gap_tnd") == ACTIONS.value_key("meter_misbilling_kwh") == "billing_gap"
    dispatch = {e.value["outage"] for n, e in ACTIONS.entries.items() if n in ("dispatch_crew", "notify_customers")}
    assert len(dispatch) == 1                                         # both price the outage with the SAME model
    client, app, *_ = svc
    vals = [e for e in app.state.audit.read() if e["type"] == "value_computed"]
    assert vals and all(e.get("value_key") for e in vals)


def test_the_scorecard_carries_value_delivered():
    s = scorecard(synthetic(), None)
    assert s["value_delivered"]["units"]["customer_minutes"] == 360.0 and "not savings" in s["value_delivered"]["note"]


def test_an_empty_audit_delivers_zero_and_claims_nothing():
    v = value_delivered([])
    assert sum(v["units"].values()) == 0 and v["computed"] == v["not_computable"] == 0


# ---------------------------------------------------------------- the service
@pytest.fixture()
def svc(tmp_path):
    client, app, clock, approvals, _ = build(tmp_path, operator_api_key="k-operator", client_api_key="k-client",
                                             inspector_api_key="k-inspector")
    res = started(client)
    return client, app, clock, approvals, res


def approved_inspection(svc):
    client, app, clock, approvals, res = svc
    r = approve(client, approvals, clock, res)
    assert r.status_code == 200 and r.json()["state"] == "closed"
    [wo] = app.state.store.workorders()
    return wo


def test_the_proposal_values_are_in_the_audit_and_the_chain_still_verifies(svc):
    client, app, *_ = svc
    rows = app.state.audit.read()
    vals = [e for e in rows if e["type"] == "value_computed"]
    assert vals and all("series" not in e and "raw" not in e for e in vals) and app.state.audit.verify()
    assert {e["action"] for e in vals} >= {"flag_sample", "request_inspection"}


def test_work_orders_are_listed_read_and_moved_by_the_right_roles(svc):
    client, app, *_ = svc
    wo = approved_inspection(svc)
    wid = wo["work_order_id"]
    assert client.get("/v1/workorders").status_code == 401
    assert client.get("/v1/workorders", headers=DET).status_code == 403
    assert client.get("/v1/workorders", headers=APP).status_code == 403
    listing = client.get("/v1/workorders", headers=OPR).json()
    assert [w["work_order_id"] for w in listing["work_orders"]] == [wid] and listing["counts"]["open"] == 1
    got = c.WorkOrder.model_validate(client.get(f"/v1/workorders/{wid}", headers=INS).json())
    assert got.approver_id == "op-1" and got.status == "open" and got.node_id == got.where
    assert client.get("/v1/workorders/WO-NOPE", headers=OPR).status_code == 404
    assert client.get("/v1/workorders?status=bogus", headers=OPR).status_code == 422
    assert client.get("/v1/workorders?status=done", headers=OPR).json()["work_orders"] == []
    # operator and client move it; nobody else
    assert client.post(f"/v1/workorders/{wid}/status", json={"status": "in_progress"}, headers=INS).status_code == 403
    assert client.post(f"/v1/workorders/{wid}/status", json={"status": "in_progress", "note": "on my way"},
                       headers=CLI).json()["changed"] is True
    again = client.post(f"/v1/workorders/{wid}/status", json={"status": "in_progress"}, headers=OPR).json()
    assert again["changed"] is False and again["work_order"]["status"] == "in_progress"    # idempotent
    assert client.post(f"/v1/workorders/{wid}/status", json={"status": "done", "note": "measured"}, headers=OPR).status_code == 200
    r = client.post(f"/v1/workorders/{wid}/status", json={"status": "open"}, headers=OPR)
    assert r.status_code == 409                                                              # done is final
    assert client.post(f"/v1/workorders/{wid}/status", json={"status": "finished"}, headers=OPR).status_code == 422
    changes = [e for e in app.state.audit.read() if e["type"] == "workorder_status"]
    assert [(e["to"], e["role"]) for e in changes] == [("in_progress", "client"), ("done", "operator")]
    assert app.state.audit.verify()


def test_the_inspection_report_closes_its_work_order_with_the_finding(svc):
    client, app, *_ = svc
    wo = approved_inspection(svc)
    [ticket] = app.state.store.inspections("open")
    assert ticket["action_hash"] == wo["action_hash"]
    r = client.post(f"/v1/inspections/{ticket['ticket_id']}/report", headers=INS,
                    json={"finding": "sensor_bias", "source": "dataset", "detail": "meter bias", "simulated": True})
    assert r.status_code == 200 and r.json()["work_order"] == wo["work_order_id"]
    closed = app.state.store.workorder_get(wo["work_order_id"])
    assert closed["status"] == "done" and "sensor_bias" in closed["outcome_note"]
    [entry] = [e for e in app.state.audit.read() if e["type"] == "workorder_status"]
    assert entry["via"] == "inspection_report" and entry["finding"] == "sensor_bias" and entry["to"] == "done"


def test_a_visit_with_no_finding_still_closes_the_work_order(svc):
    client, app, *_ = svc
    wo = approved_inspection(svc)
    [ticket] = app.state.store.inspections("open")
    client.post(f"/v1/inspections/{ticket['ticket_id']}/report", headers=INS, json={"finding": None, "detail": "nothing found"})
    assert app.state.store.workorder_get(wo["work_order_id"])["outcome_note"].startswith("inspection reported: no finding")


def test_the_platform_lists_work_orders_and_says_what_is_ranked(svc):
    client, app, clock, approvals, res = svc
    assert client.get("/v1/platform/workorders").status_code == 401
    assert client.get("/v1/platform/workorders", headers=OPR).json()["work_orders"] == []
    a = client.get(f"/v1/platform/actions/{res.investigation_id}", headers=OPR).json()
    assert a["actions_version"].startswith("sha256:") and a["policy_version"] == "policy-1.6"
    assert [r["rank"] for r in a["ranked"]] == list(range(1, len(a["ranked"]) + 1))
    insp = next(r for r in a["ranked"] if r["action"] == "request_inspection")
    assert insp["state"] == "awaiting_approval" and insp["policy_outcome"] == "review" and insp["work_order"]["where"]
    assert insp["value"]["computable"] is False and insp["value"]["reason"] and insp["value"]["amount"] is None
    assert "request_inspection" in a["not_computable"]
    wo = approved_inspection(svc)
    after = client.get(f"/v1/platform/actions/{res.investigation_id}", headers=OPR).json()
    insp = next(r for r in after["ranked"] if r["action"] == "request_inspection")
    assert insp["work_order_id"] == wo["work_order_id"] and insp["work_order_status"] == "open"
    assert client.get("/v1/platform/workorders?status=open", headers=OPR).json()["counts"]["open"] == 1
    assert client.get("/v1/platform/actions/INV-NOPE-1", headers=OPR).status_code == 404


def test_field_actions_waiting_for_approval_are_listed_until_approved(svc):
    client, app, clock, approvals, res = svc
    waiting = client.get("/v1/platform/workorders/pending", headers=OPR).json()["pending"]
    [insp] = [w for w in waiting if w["action"] == "request_inspection"]
    assert insp["investigation_id"] == res.investigation_id and insp["action_hash"] and insp["work_order"]["who"]
    assert insp["node_id"] and all(w["action"] != "flag_sample" for w in waiting)     # only actions that send someone
    approved_inspection(svc)
    assert all(w["action_hash"] != insp["action_hash"]
               for w in client.get("/v1/platform/workorders/pending", headers=OPR).json()["pending"])


def test_the_pipeline_counts_what_the_stores_and_the_audit_hold(svc):
    client, app, clock, approvals, res = svc
    p = client.get("/v1/platform/pipeline", headers=OPR).json()
    assert p["detect"]["alarms"] >= 1 and p["investigate"] == {"open": 1, "done": 0}
    assert p["decide"] == {"awaiting": 1, "approved": 0, "rejected": 0, "overridden": 0}
    assert p["share"]["candidates"] is None and "vault" in p["share"]["reason"]          # not configured: null, with why
    assert p["stream"]["scored_steps"] is None and p["stream"]["reason"]
    approved_inspection(svc)
    p = client.get("/v1/platform/pipeline", headers=OPR).json()
    assert p["investigate"] == {"open": 0, "done": 1} and p["decide"]["awaiting"] == 0 and p["decide"]["approved"] == 1
    assert client.get("/v1/platform/pipeline").status_code == 401


def test_the_scorecard_route_reports_value_delivered_and_counts_what_was_not_computable(svc):
    client, app, *_ = svc
    approved_inspection(svc)
    v = client.get("/v1/platform/scorecard", headers=OPR).json()["value_delivered"]
    assert v["actions"]["approved"] == 1 and v["not_computable"] == 1        # an inspection has no value model: said so
    assert sum(v["units"].values()) == 0


@pytest.mark.autonomy
def test_the_agent_sends_a_technician_alone_and_tells_steg_why(svc):
    client, app, *_ = svc
    wos = [w for w in app.state.store.workorders() if w["action"] == "request_inspection"]
    assert len(wos) == 1 and wos[0]["status"] == "open"                       # no person approved it: policy-1.6
    threads = client.get("/v1/platform/requests", headers={"X-API-Key": "k-operator"}).json()["requests"]
    [t] = [x for x in threads if x["origin"] == "agent"]
    assert t["house"] == wos[0]["node_id"] and t["status"] == "open"
    assert wos[0]["work_order_id"] in t["messages"][0]["text"] and "Why:" in t["messages"][0]["text"]


def test_an_action_of_an_outdated_incident_version_is_not_offered_for_approval(svc, monkeypatch):
    # a newer version of the incident exists: approving the old one would be refused (STALE_INCIDENT, 409)
    client, app, clock, approvals, res = svc
    assert client.get("/v1/platform/workorders/pending", headers=OPR).json()["pending"]
    monkeypatch.setattr(app.state.store, "latest_version", lambda incident_id: res.incident_version + 1)
    assert client.get("/v1/platform/workorders/pending", headers=OPR).json()["pending"] == []


def test_an_action_paused_under_an_older_policy_is_not_offered_for_approval(svc):
    # the policy changed during the pause: approving would be refused (PRECONDITION_FAILED, 409)
    client, app, *_ = svc
    assert client.get("/v1/platform/workorders/pending", headers=OPR).json()["pending"]
    app.state.engine.policy = {**app.state.engine.policy, "version": "policy-99"}
    assert client.get("/v1/platform/workorders/pending", headers=OPR).json()["pending"] == []
