"""The engine investigates a case that physics opened (no detector verdict, so no confidence), and caps a case that
only the detector suspects (contract 2.5.0, policy-1.4)."""
from __future__ import annotations

import json
from datetime import timedelta

import energymind_contracts as c
from energymind_agent.case.catalog import REASONING
from energymind_agent.case.inquiry import derived_window_ref, primary_of, window_ref
from energymind_agent.llm.packet import build_packet
from energymind_agent.case.locales import load_locale

from env import Env
from helpers import NOW, verdict
from test_law_screen import FULL, VIOLATED_L7, Ctx, Laws, _law

EN = load_locale("en")["template"]
START, END = NOW - timedelta(minutes=20), NOW - timedelta(minutes=5)      # the window `verdict()` covers


def _lead(eid="E-L-test", laws=("L7_voltage_sensitivity",), channels=("v",), start=START, end=END, node="H12"):
    return c.LeadRef(node_id=node, start=start, end=end, origin="physics", law_evidence_id=eid,
                     violated_laws=list(laws), channels=list(channels))


def _physics_env(tmp_path, lead=None, extra_verdicts=()):
    """An Env whose request is a physics-only incident (verdicts empty) unless `extra_verdicts` joins one."""
    env = Env(tmp_path)
    lead = lead or _lead()
    old = env.request
    inc = old.incident.model_copy(update={"verdicts": list(extra_verdicts), "leads": [lead]})
    env.request = old.model_copy(update={"incident": inc})
    return env


def _lineage(env):
    """What the law engine writes for the window the case investigates."""
    return ["meter:H12", f"window:{window_ref(primary_of(env.request.incident))}"]


def _run(env, laws=None, **kw):
    eng = env.engine(node_context=Ctx(FULL), laws=laws if laws is not None else Laws(VIOLATED_L7),
                     language=kw.pop("language", "en"), **kw)
    res = eng.investigate(env.request)
    return eng, res, eng.snapshot(res.investigation_id)


def test_physics_only_case_runs_to_a_proposal(tmp_path):
    env = _physics_env(tmp_path)
    eng, res, st = _run(env)
    assert res.proposal is not None and c.proposal_violations(res.proposal, env.request) == []
    # policy-1.5: an L7 break also proposes the field actions; the loop below checks they all wait for a person
    assert {a.action for a in res.proposal.proposed_actions} <= {"flag_sample", "request_inspection", "dispatch_crew",
                                                                 "notify_customers"}
    assert st["lead_basis"] == "physics_unscored"
    assert not [k for k, e in st["evidence"].items() if e["kind"] == "model_run"]        # gap d: nothing downstream needs it
    by_hash = {a.action_hash: a.action for a in res.proposal.proposed_actions}
    for h, d in st["decisions"].items():            # only flagging is automatic; everything else waits for a human
        assert by_hash[h] == "flag_sample" or d["outcome"] == "review"
    assert env.audit.verify()


def test_every_policy_request_carries_the_lead_basis(tmp_path):
    env = _physics_env(tmp_path)
    seen = []
    inner = env.policy_port

    class Spy:
        def evaluate(self, req):
            seen.append(req)
            return inner.evaluate(req)

    eng, res, st = _run(env, policy=Spy())
    assert seen and {p.lead_basis for p in seen} == {"physics_unscored"}
    assert {p.confidence for p in seen} == {0.0}               # the policy floor, never shown


def test_physics_only_case_states_no_confidence(tmp_path):
    env = _physics_env(tmp_path)
    eng, res, st = _run(env)
    text = res.proposal.explanation.text
    assert EN["verdict_unscored"] in text and "%" not in text
    assert text.splitlines()[0] == EN["opened_physics"].format(laws="L7_voltage_sensitivity", eid="E-L-test")
    assert res.proposal.explanation.claim_check == "passed"
    packet = json.loads(build_packet(eng._inquiry(st)).text)
    assert packet["verdict"]["confidence"] is None and packet["opened_by"] == "physics"
    assert packet["verdict"]["label"] == "unresolved"
    assert packet["allowed_numbers"] and 0.0 not in packet["allowed_numbers"]


def test_law_screen_reuses_lead_report(tmp_path):
    env = _physics_env(tmp_path)
    report = c.LawReport(evidence_id="E-L-test", asset_id="H12", results=VIOLATED_L7, source_lineage=_lineage(env),
                         duration_ms=5)
    env.store.evidence_put("E-L-test", report.model_dump(mode="json"))
    laws = Laws(VIOLATED_L7)
    eng, res, st = _run(env, laws)
    assert laws.calls == 0
    assert st["law_screen"]["status"] == "ok" and st["law_screen"]["violated"] == 1
    assert st["law_report"]["evidence_id"] == "E-L-test" and "E-L-test" in st["evidence"]
    assert "law_screen" in [x["check_id"] for x in st["checks_run"]]   # recorded like a screen
    assert st["lead_basis"] == "physics_unscored"


def test_law_screen_calls_the_tool_when_the_lead_report_is_missing_or_for_another_window(tmp_path):
    env = _physics_env(tmp_path)
    laws = Laws(VIOLATED_L7)
    _run(env, laws)                                                    # nothing stored: the tool runs as today
    assert laws.calls == 1
    # a physics lead of an EARLIER window and a verdict of this one: the stored report is not this window's
    (tmp_path / "b").mkdir()
    early = _lead(start=START - timedelta(minutes=15), end=END - timedelta(minutes=15))
    env2 = _physics_env(tmp_path / "b", lead=early, extra_verdicts=[verdict(label="measurement_problem", conf=0.8,
                                                                           hypotheses=("sensor_bias:v",))])
    env2.store.evidence_put("E-L-test", c.LawReport(evidence_id="E-L-test", asset_id="H12", results=VIOLATED_L7,
                            source_lineage=["meter:H12"], duration_ms=5).model_dump(mode="json"))
    laws2 = Laws(VIOLATED_L7)
    _run(env2, laws2)
    assert laws2.calls == 1


def test_store_evidence_put_get_is_idempotent(tmp_path):
    env = Env(tmp_path)
    assert env.store.evidence_get("E-nope") is None
    env.store.evidence_put("E1", {"a": 1})
    env.store.evidence_put("E1", {"a": 1})
    assert env.store.evidence_get("E1") == {"a": 1}


def test_model_only_case_is_capped(tmp_path):
    held = [_law("L4_zone_balance_p", "verified", observed=0.002, lo=-0.02, hi=0.02, unit="1")]
    env = Env(tmp_path, truth="sensor_bias", label="measurement_problem", conf=0.95, hypotheses=("sensor_bias:v",))
    eng, res, st = _run(env, Laws(held))
    assert st["lead_basis"] == "model_only"
    assert res.proposal.confidence == 0.95 and "95" in res.proposal.explanation.text    # the detector's own number
    assert res.proposal.explanation.text.splitlines()[0] == EN["opened_model_only"]
    others = {a.action: st["decisions"][a.action_hash]["outcome"] for a in res.proposal.proposed_actions
              if a.action != "flag_sample"}
    assert others and set(others.values()) == {"review"}


def test_model_case_with_violated_law_is_not_model_only(tmp_path):
    env = Env(tmp_path, truth="sensor_bias", label="measurement_problem", conf=0.95, hypotheses=("sensor_bias:v",))
    eng, res, st = _run(env, Laws(VIOLATED_L7))
    assert st["lead_basis"] == "scored"
    assert not res.proposal.explanation.text.startswith(EN["opened_model_only"])


def test_a_verdict_and_a_physics_lead_on_one_case_is_scored_and_opens_with_physics(tmp_path):
    env = _physics_env(tmp_path, extra_verdicts=[verdict(label="measurement_problem", conf=0.8,
                                                         hypotheses=("sensor_bias:v",))])
    eng, res, st = _run(env, Laws([_law("L4_zone_balance_p", "verified", unit="1")]))
    assert env.request.incident.origin == "both" and st["lead_basis"] == "scored"
    assert res.proposal.explanation.text.splitlines()[:2] == [
        EN["opened_physics"].format(laws="L7_voltage_sensitivity", eid="E-L-test"),
        EN["verdict"].format(label=EN_LABEL("measurement_problem"), conf="80 %")]


def _verdict_beside_another_houses_lead(tmp_path):
    """A 0.95 detector verdict on H12 whose own window breaks no law, in an incident where H13 has a physics lead."""
    env = Env(tmp_path, truth="sensor_bias", label="measurement_problem", conf=0.95, hypotheses=("sensor_bias:v",))
    old = env.request
    inc = old.incident.model_copy(update={"leads": [_lead(node="H13", eid="E-L-h13")], "node_ids": ["H12", "H13"]})
    env.request = old.model_copy(update={"incident": inc, "scope_token": env.scope.issue("I17", 1, ["H12", "H13"], "F1")})
    assert env.request.incident.origin == "both"            # the incident as a whole has a physics lead ...
    return env


def test_a_verdict_on_a_house_whose_own_window_breaks_no_law_is_model_only_beside_another_houses_lead(tmp_path):
    env = _verdict_beside_another_houses_lead(tmp_path)
    held = [_law("L4_zone_balance_p", "verified", observed=0.002, lo=-0.02, hi=0.02, unit="1")]
    eng, res, st = _run(env, Laws(held))
    assert st["lead_basis"] == "model_only"                  # ... but H12's own episode has none: still flag-only
    others = {a.action: st["decisions"][a.action_hash]["outcome"] for a in res.proposal.proposed_actions
              if a.action != "flag_sample"}
    assert others and set(others.values()) == {"review"}
    lines = res.proposal.explanation.text.splitlines()
    assert lines[0] == EN["opened_model_only"]               # never "Opened by physics: <H13's law>" for H12
    assert "L7_voltage_sensitivity" not in lines[0] and "E-L-h13" not in res.proposal.explanation.text.splitlines()[0]


def test_the_packet_says_who_opened_the_investigated_house_not_the_incident(tmp_path):
    env = _verdict_beside_another_houses_lead(tmp_path)
    held = [_law("L4_zone_balance_p", "verified", observed=0.002, lo=-0.02, hi=0.02, unit="1")]
    eng, _res, st = _run(env, Laws(held))
    packet = json.loads(build_packet(eng._inquiry(st)).text)
    assert packet["opened_by"] == "model"


def EN_LABEL(k):
    return load_locale("en")["labels"][k]


def test_skipped_screen_basis_follows_the_primary(tmp_path):
    # no law is checkable: the screen is skipped; a physics-only case is physics_unscored, a verdict case scored
    env = _physics_env(tmp_path)
    eng = env.engine(node_context=Ctx({"asset": {"asset_id": "H12", "asset_type": "house"}}), laws=Laws(VIOLATED_L7),
                     language="en")
    st = eng.snapshot(eng.investigate(env.request).investigation_id)
    assert st["law_screen"]["status"] == "skipped" and st["lead_basis"] == "physics_unscored"
    (tmp_path / "v").mkdir()
    env2 = Env(tmp_path / "v", label="measurement_problem", conf=0.93, hypotheses=("sensor_bias:v",))
    eng2 = env2.engine(node_context=Ctx({"asset": {"asset_id": "H12", "asset_type": "house"}}), laws=Laws(VIOLATED_L7))
    st2 = eng2.snapshot(eng2.investigate(env2.request).investigation_id)
    assert st2["law_screen"]["status"] == "skipped" and st2["lead_basis"] == "scored"


def test_a_failed_law_call_on_a_model_case_is_not_model_only(tmp_path):
    # the screen did not run: "no physical law was broken" is not known, so the case is not capped as model-only
    env = Env(tmp_path, label="measurement_problem", conf=0.93, hypotheses=("sensor_bias:v",))
    eng, res, st = _run(env, Laws(fail=True))
    assert st["law_screen"]["status"] == "error" and st["lead_basis"] == "scored"


# ---- the gaps carried from earlier reviews ----
def test_a_physics_lead_with_no_evidence_id_is_investigated(tmp_path):                       # gap a
    env = _physics_env(tmp_path, lead=_lead(eid=None))
    eng, res, st = _run(env)
    assert res.proposal is not None and st["final"] != "rejected_input"


def test_hypotheses_trace_names_the_lead_origin_and_omits_a_missing_confidence(tmp_path):    # gap b
    env = _physics_env(tmp_path)
    _run(env)
    first = next(e for e in env.audit.read() if e["type"] == "hypotheses_initial" and e["source"] != "equipment")
    assert first["source"] == "physics" and "confidence" not in first
    (tmp_path / "m").mkdir()
    envm = Env(tmp_path / "m", label="measurement_problem", conf=0.93, hypotheses=("sensor_bias:v",))
    _run(envm)
    firstm = next(e for e in envm.audit.read() if e["type"] == "hypotheses_initial")
    assert firstm["source"] == "verdict" and firstm["confidence"] == 0.93
    for e in env.audit.read():
        if e["type"] == "hypotheses_initial":
            assert "confidence" not in e


def test_a_physics_lead_without_channels_investigates_the_default_families(tmp_path):         # gap c
    env = _physics_env(tmp_path, lead=_lead(channels=()))
    eng, res, st = _run(env)
    every = sorted(set().union(*(REASONING.channel_sets[k] for k in REASONING.investigate_when_unnamed)))
    assert eng._req(st).incident.leads[0].channels == every
    assert res.proposal is not None
    assert st["data_gaps"] and any("no channel named" in g for g in st["data_gaps"])


def test_the_lead_with_channels_keeps_them(tmp_path):
    env = _physics_env(tmp_path)
    eng, res, st = _run(env)
    assert eng._req(st).incident.leads[0].channels == ["v"]


def test_the_opening_lines_exist_in_every_language_and_claim_check_passes(tmp_path):
    for lang in ("fr", "ar"):
        loc = load_locale(lang)["template"]
        assert all(loc.get(k) for k in ("opened_physics", "opened_model_only", "verdict_unscored"))
        sub = tmp_path / lang
        sub.mkdir()
        env = _physics_env(sub)
        _, res, _ = _run(env, language=lang)
        lines = res.proposal.explanation.text.splitlines()
        assert lines[0] == loc["opened_physics"].format(laws="L7_voltage_sensitivity", eid="E-L-test")
        assert lines[1] == loc["verdict_unscored"] and "%" not in res.proposal.explanation.text
        assert res.proposal.explanation.claim_check == "passed"


# ---- fix round 1: the report that opened the case stays its evidence ----
LEAD_EID = "E-L-lead"          # not the Laws double's "E-L-test": the two sources can be told apart


def _stored_report(env, eid=LEAD_EID, asset="H12"):
    env.store.evidence_put(eid, c.LawReport(evidence_id=eid, asset_id=asset, results=VIOLATED_L7,
                                            source_lineage=_lineage(env), duration_ms=5).model_dump(mode="json"))


def test_the_stored_report_stays_evidence_when_no_law_is_checkable(tmp_path):
    env = _physics_env(tmp_path, lead=_lead(eid=LEAD_EID))
    _stored_report(env)
    laws = Laws(VIOLATED_L7)
    eng = env.engine(node_context=Ctx({"asset": {"asset_id": "H12", "asset_type": "house"}}), laws=laws, language="en")
    res = eng.investigate(env.request)
    st = eng.snapshot(res.investigation_id)
    assert st["law_screen"]["status"] == "skipped" and laws.calls == 0
    assert LEAD_EID in st["evidence_ids"] and st["evidence"][LEAD_EID]["produced_by"] == "law-engine"
    assert LEAD_EID in res.proposal.evidence_ids or LEAD_EID in res.proposal.explanation.text


def test_reuse_adds_the_lead_report_not_the_tool_report(tmp_path):
    env = _physics_env(tmp_path, lead=_lead(eid=LEAD_EID))
    _stored_report(env)
    laws = Laws(VIOLATED_L7)
    _, _, st = _run(env, laws)
    assert laws.calls == 0 and st["law_report"]["evidence_id"] == LEAD_EID
    assert "E-L-test" not in st["evidence_ids"] and LEAD_EID in st["evidence_ids"]


def test_a_stored_record_of_another_node_or_id_is_not_reused(tmp_path):
    for bad in (dict(asset="H99"), dict(eid="E-other")):
        sub = tmp_path / ("n" if "asset" in bad else "i")
        sub.mkdir()
        env = _physics_env(sub, lead=_lead(eid=LEAD_EID))
        env.store.evidence_put(LEAD_EID, c.LawReport(
            evidence_id=bad.get("eid", LEAD_EID), asset_id=bad.get("asset", "H12"), results=VIOLATED_L7,
            source_lineage=_lineage(env), duration_ms=5).model_dump(mode="json"))
        laws = Laws(VIOLATED_L7)
        _run(env, laws)
        assert laws.calls == 1


def test_a_corrupt_stored_row_falls_back_to_the_tool(tmp_path):
    import sqlite3
    env = _physics_env(tmp_path, lead=_lead(eid=LEAD_EID))
    _stored_report(env)
    db = sqlite3.connect(env.store.path)
    db.execute("UPDATE evidence_reports SET body='{not json' WHERE evidence_id=?", (LEAD_EID,))
    db.commit()
    db.close()
    assert env.store.evidence_get(LEAD_EID) is None
    laws = Laws(VIOLATED_L7)
    _, res, _ = _run(env, laws)
    assert laws.calls == 1 and res.proposal is not None


def test_a_report_that_covers_only_part_of_a_merged_lead_span_is_not_reused(tmp_path):
    # the stored lead was widened over two 15-minute windows but keeps only the newest window's report: the report
    # names the window it covers, and a case over the whole span runs the law engine on the whole span
    wide = _lead(eid=LEAD_EID, start=START - timedelta(minutes=15), end=END)
    env = _physics_env(tmp_path, lead=wide)
    newest = derived_window_ref("H12", START, END)
    env.store.evidence_put(LEAD_EID, c.LawReport(
        evidence_id=LEAD_EID, asset_id="H12", results=VIOLATED_L7, source_lineage=["meter:H12", f"window:{newest}"],
        duration_ms=5).model_dump(mode="json"))
    laws = Laws(VIOLATED_L7)
    _run(env, laws)
    assert laws.calls == 1
