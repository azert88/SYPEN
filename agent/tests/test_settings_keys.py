"""An empty key line in .env is no key; one key list is the truth for both LLM clients."""
from __future__ import annotations

import pytest

from energymind_agent.infra.clock import FakeClock
from energymind_agent.infra.config import Settings, build_llm

from helpers import NOW


def test_an_empty_key_is_no_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEYS", "  ")
    s = Settings(_env_file=None)
    assert s.groq_api_key is None and s.groq_api_keys is None


def test_the_key_list_alone_is_enough_for_the_legacy_client(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    s = Settings(_env_file=None, groq_api_keys="gsk_one,gsk_two")
    assert build_llm(s, FakeClock(NOW)) is not None


def test_no_key_and_required_still_refuses(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEYS", raising=False)
    with pytest.raises(RuntimeError):
        build_llm(Settings(_env_file=None), FakeClock(NOW))


def test_the_platform_speaks_english_by_default(monkeypatch):
    # the jury reads English: case INC-...-0090 concluded in French because the default was "fr"
    monkeypatch.delenv("EM_LANGUAGE", raising=False)
    assert Settings(_env_file=None).language == "en"
