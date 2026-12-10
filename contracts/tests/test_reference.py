"""The message reference (docs/MESSAGES.md) is generated from the code and must cover every message, with a real example."""
from __future__ import annotations

import json
from pathlib import Path

import energymind_contracts as c
from energymind_contracts.common import ContractModel
from energymind_contracts.reference import CATALOGUE, INTERNAL, nested_models, render_reference

ROOT = Path(__file__).resolve().parents[1]


def test_every_catalogued_message_exists_and_its_example_validates():
    for section, name, example, flow in CATALOGUE:
        model = getattr(c, name)
        data = json.loads((ROOT / "examples" / f"{example}.json").read_text(encoding="utf-8"))
        model.model_validate(data)
        assert flow and section


def test_every_contract_message_is_catalogued_nested_or_explicitly_internal():
    exported = {n for n, o in vars(c).items() if isinstance(o, type) and issubclass(o, ContractModel) and o is not ContractModel}
    covered = {name for _, name, _, _ in CATALOGUE} | INTERNAL
    for _, name, _, _ in CATALOGUE:
        covered |= nested_models(getattr(c, name))
    assert exported - covered == set(), f"messages with no place in the reference: {sorted(exported - covered)}"


def test_each_owner_section_of_the_team_document_has_its_messages():
    sections = {s for s, _, _, _ in CATALOGUE}
    for letter in ("A", "B", "C", "D", "E", "F", "G", "H"):
        assert any(s.startswith(letter + ".") for s in sections), letter


def test_the_generated_reference_is_up_to_date():
    # regenerate with: python scripts/build_message_reference.py
    assert (ROOT / "docs" / "MESSAGES.md").read_text(encoding="utf-8") == render_reference()


def test_the_reference_shows_every_field_of_a_message_with_its_type_and_rules():
    text = render_reference()
    for field in ("probs", "confidence", "hypotheses", "novel_regime", "confidence_components"):
        assert f"`{field}`" in text
    assert "sha256 hash" in text and "datetime (timezone required)" in text
    assert "required" in text and "optional" in text
    assert "### VerdictV1" in text and "### CheckResult" in text and "### ExecutionState" in text


def test_every_example_file_is_referenced_by_the_catalogue_or_is_a_known_extra():
    used = {e for _, _, e, _ in CATALOGUE}
    extra = {"00_incident_updated_event", "02b_incident_physics_lead","03_verdict_with_attribution", "30_policy_request_2", "32_policy_decision_inspection", "90_error_stale"}
    on_disk = {p.stem for p in (ROOT / "examples").glob("*.json")}
    assert on_disk - used - extra == set(), sorted(on_disk - used - extra)


def test_every_message_with_a_cross_field_rule_documents_it():
    from energymind_contracts.reference import CROSS_FIELD
    missing = []
    for name, obj in vars(c).items():
        if isinstance(obj, type) and issubclass(obj, ContractModel) and obj is not ContractModel:
            dec = obj.__pydantic_decorators__
            if (dec.model_validators or dec.field_validators) and name not in CROSS_FIELD:
                missing.append(name)
    assert missing == [], f"rules enforced by code but absent from the reference: {missing}"


def test_cross_field_rules_appear_in_the_generated_reference():
    text = render_reference()
    assert "Rules the schema cannot show" in text
    assert "must equal `probs[label]`" in text and "data-repair action" in text
