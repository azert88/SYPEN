"""The inspection service (design 5.5): the one place the truth is read. It plays the inspector for approved
inspection tickets, after a delay, and scores the agent's own closures after the fact, as aggregates only."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from energymind_services.inspection.app import Inspector

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
TZ = "Africa/Tunis"
CASE = {"nodes": ["house_07"], "data_start": "2018-02-13T10:00:00+01:00", "data_end": "2018-02-13T16:00:00+01:00",
        "injected": None}


def _labels(rows):
    return lambda: [{**r, "start": pd.Timestamp(r["start"]), "end": pd.Timestamp(r["end"])} for r in rows]


def make(case=CASE, injections=(), labels=(), delay_s=120, tickets=(), sent=None, closed=(), answer_key=True):
    sent = [] if sent is None else sent
    return Inspector(case_of=lambda inc: case, injections=lambda: list(injections), labels=_labels(labels),
                     open_tickets=lambda: list(tickets), report=lambda tid, body: sent.append((tid, body)),
                     closed_by_agent=lambda: list(closed),
                     fault_to_cause={"meter_frozen": "frozen_or_dropout", "localized_grid_outage": "outage"},
                     delay_s=delay_s, now=lambda: NOW, answer_key=lambda: answer_key)


def test_truth_prefers_the_visitors_injection():
    ins = make(case={**CASE, "injected": "inj-1"},
               injections=[{"injection_id": "inj-1", "house": "house_07", "fault": "meter_frozen"}],
               labels=[{"house_id": "house_07", "type": "localized_grid_outage", "start": "2018-02-13T09:00+01:00",
                        "end": "2018-02-13T18:00+01:00"}])
    t = ins.truth("INC-1", "house_07")
    assert t == {"finding": "frozen_or_dropout", "source": "injection", "detail": "meter frozen"}


def test_truth_from_the_dataset_label():
    ins = make(labels=[{"house_id": "house_07", "type": "localized_grid_outage", "start": "2018-02-13T12:00+01:00",
                        "end": "2018-02-13T13:00+01:00"},
                       {"house_id": "house_02", "type": "meter_frozen", "start": "2018-02-13T10:00+01:00",
                        "end": "2018-02-13T16:00+01:00"}])
    assert ins.truth("INC-1", "house_07") == {"finding": "outage", "source": "dataset", "detail": "localized grid outage"}


def test_nothing_found_when_no_label_overlaps():
    ins = make(labels=[{"house_id": "house_07", "type": "meter_frozen", "start": "2018-02-14T10:00+01:00",
                        "end": "2018-02-14T11:00+01:00"}])
    assert ins.truth("INC-1", "house_07") == {"finding": None, "source": "dataset", "detail": "nothing found"}


def test_an_unknown_case_is_nothing_found():
    assert make(case=None).truth("INC-9", "house_07")["finding"] is None


def test_the_worker_reports_only_after_the_delay():
    sent = []
    old = {"ticket_id": "INSP-1", "incident_id": "INC-1", "node_id": "house_07",
           "created_at": (NOW - timedelta(seconds=200)).isoformat()}
    new = {**old, "ticket_id": "INSP-2", "created_at": (NOW - timedelta(seconds=30)).isoformat()}
    ins = make(tickets=[old, new], sent=sent,
               labels=[{"house_id": "house_07", "type": "meter_frozen", "start": "2018-02-13T10:00+01:00",
                        "end": "2018-02-13T16:00+01:00"}])
    assert ins.tick() == 1
    assert sent == [("INSP-1", {"finding": "frozen_or_dropout", "source": "dataset", "detail": "meter frozen",
                                "simulated": True})]


def test_evaluation_returns_aggregates_only():
    labels = [{"house_id": "house_07", "type": "meter_frozen", "start": "2018-02-13T10:00+01:00",
               "end": "2018-02-13T16:00+01:00"}]
    closed = [{"incident_id": "INC-1", "node_id": "house_07", "verified_cause": "frozen_or_dropout"},
              {"incident_id": "INC-2", "node_id": "house_07", "verified_cause": "sensor_noise"}]
    out = make(labels=labels, closed=closed).evaluation()
    assert out == {"closed_by_agent": 2, "correct": 1, "wrong": 1, "unknown": 0}
    assert "INC-1" not in str(out) and "house_07" not in str(out)


def test_a_hard_negative_is_reported_as_no_fault_with_what_it_was():
    hn = [{"house_id": "house_07", "kind": "hn_cloud_passage", "start": "2018-02-13T11:00+01:00",
           "end": "2018-02-13T12:00+01:00"}]
    sent = []
    old = {"ticket_id": "INSP-1", "incident_id": "INC-1", "node_id": "house_07",
           "created_at": (NOW - timedelta(seconds=200)).isoformat()}
    ins = make(labels=[], tickets=[old], sent=sent)
    ins.hard_negatives = _labels(hn)
    assert ins.truth("INC-1", "house_07")["no_fault"] is True
    assert ins.tick() == 1
    assert sent == [("INSP-1", {"finding": None, "source": "dataset", "simulated": True,
                                "detail": "no fault: cloud passage (normal behaviour)"})]


def test_closing_a_hard_negative_as_a_fault_is_a_wrong_closure():
    hn = [{"house_id": "house_07", "kind": "hn_meter_exchange", "start": "2018-02-13T11:00+01:00",
           "end": "2018-02-13T12:00+01:00"}]
    ins = make(labels=[], closed=[{"incident_id": "INC-1", "node_id": "house_07", "verified_cause": "frozen_or_dropout"}])
    ins.hard_negatives = _labels(hn)
    assert ins.evaluation() == {"closed_by_agent": 1, "correct": 0, "wrong": 1, "unknown": 0}


def test_an_upload_has_no_answer_key_so_only_a_try_it_fault_is_reported():
    old = (NOW - timedelta(seconds=200)).isoformat()
    tickets = [{"ticket_id": "INSP-1", "incident_id": "INC-1", "node_id": "house_07", "created_at": old}]
    sent = []
    make(tickets=tickets, sent=sent, answer_key=False).tick()
    assert sent == []                          # "nothing found" would be a guess: a person reports instead
    inj = [{"injection_id": "inj-1", "house": "house_07", "fault": "meter_frozen"}]
    make(case={**CASE, "injected": "inj-1"}, injections=inj, tickets=tickets, sent=sent, answer_key=False).tick()
    assert [b["finding"] for _, b in sent] == ["frozen_or_dropout"]
