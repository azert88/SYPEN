"""The conformance command teammates run on their own output: python -m energymind_contracts.check <Model> file.json"""
from __future__ import annotations

import json
from pathlib import Path

from energymind_contracts.check import main

EX = Path(__file__).resolve().parents[1] / "examples"


def test_a_conforming_message_exits_zero(capsys):
    assert main(["Proposal", str(EX / "20_proposal.json")]) == 0
    assert "OK" in capsys.readouterr().out


def test_a_tampered_message_exits_one_and_names_the_problem(tmp_path, capsys):
    data = json.loads((EX / "20_proposal.json").read_text(encoding="utf-8"))
    data["proposed_actions"][0]["scope"]["channels"] = ["v", "i"]          # the hash no longer matches
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    assert main(["Proposal", str(bad)]) == 1
    assert "action_hash" in capsys.readouterr().out


def test_an_unknown_field_is_reported(tmp_path, capsys):
    data = json.loads((EX / "41_resume_request.json").read_text(encoding="utf-8"))
    data["authority"] = "auto"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    assert main(["ResumeRequest", str(bad)]) == 1


def test_an_unknown_model_or_unreadable_file_exits_two(capsys):
    assert main(["NoSuchModel", str(EX / "20_proposal.json")]) == 2
    assert main(["Proposal", "does-not-exist.json"]) == 2


def test_list_shows_every_message_a_teammate_may_produce(capsys):
    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    for name in ("VerdictV1", "CheckResult", "AssetContext", "EvidenceCertificate", "PolicyDecision", "ApprovalRecord",
                 "ReviewedOutcome", "CaseCandidate", "ExecutionState", "EventEnvelope"):
        assert name in out


def test_every_example_validates_with_the_command(capsys):
    pairs = {"01_investigation_request": "InvestigationRequest", "10_tool_asset_context": "AssetContext",
             "12_tool_check_result": "CheckResult", "14_tool_evidence_certificate": "EvidenceCertificate",
             "31_policy_decision_flag": "PolicyDecision", "40_approval_record": "ApprovalRecord",
             "00_incident_updated_event": "EventEnvelope"}
    for stem, model in pairs.items():
        assert main([model, str(EX / f"{stem}.json")]) == 0, stem
