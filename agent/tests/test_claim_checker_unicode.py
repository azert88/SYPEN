"""LLMs write typographic hyphens and dashes (U+2010-U+2015, e.g. "service‑connection"): naming a cause that way names it."""
from energymind_agent.case.claim_checker import missing_mentions


def test_a_non_breaking_hyphen_still_names_the_cause():
    assert missing_mentions("a service‑connection fault stays open", ["service_connection_fault"]) == []


def test_an_en_dash_still_names_the_cause():
    assert missing_mentions("sensor–bias remains possible", ["sensor_bias"]) == []


def test_a_cause_not_named_is_still_missing():
    assert missing_mentions("the grid is fine", ["sensor_bias"]) == ["sensor_bias"]
