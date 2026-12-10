"""Live check against the REAL Groq API (no fakes): key, models, strict schemas, tokens, latency.

    python scripts/live_check.py

Reads GROQ_API_KEY from the environment or .env. Never prints the key.
"""
from __future__ import annotations

import sys
import time
from datetime import timedelta

import groq

import energymind_contracts as c
from energymind_agent.infra.clock import SystemClock
from energymind_agent.infra.config import Settings
from energymind_agent.llm.client import GroqLLM, LLMUnavailable


def main() -> int:
    s = Settings()
    if s.groq_api_key is None:
        print("GROQ_API_KEY is not set")
        return 2
    client = groq.Groq(api_key=s.groq_api_key.get_secret_value(), max_retries=0, timeout=20)
    try:
        ids = sorted(m.id for m in client.models.list().data)
    except groq.GroqError as exc:
        print(f"key rejected or service unreachable: {type(exc).__name__}")
        return 1
    print(f"key accepted; {len(ids)} models visible")
    for wanted in (s.llm_model, s.llm_fallback_model):
        print(f"  {wanted}: {'available' if wanted in ids else 'NOT LISTED'}")

    clock = SystemClock()
    ok = True
    for model in (s.llm_model, s.llm_fallback_model):
        llm = GroqLLM(s.model_copy(update={"llm_model": model, "llm_fallback_model": model, "llm_attempts": 1}), clock)
        for schema, system, user in (
            (c.PlannerDecision, "Choose the next check. Reply with the JSON schema only.",
             '<evidence_packet>{"candidates":[{"check":"neighbour_voltage_consistency","separates":["grid_voltage_event"]},'
             '{"check":"upstream_voltage_consistency","separates":["grid_voltage_event"]}]}</evidence_packet>'),
            (c.ExplanationDraft, "Write a one-sentence explanation. Reply with the JSON schema only. Use only listed numbers.",
             '<evidence_packet>{"node":"N1","allowed_numbers":[0.45],"evidence_ids":["E92"]}</evidence_packet>'),
        ):
            t0 = time.time()
            try:
                r = llm.structured(schema, system, user, purpose="live_check",
                                   deadline=clock.now() + timedelta(seconds=60))
                print(f"  OK   {model:<22} {schema.__name__:<17} {time.time() - t0:5.2f}s "
                      f"tokens in/out {r.prompt_tokens}/{r.completion_tokens}")
            except LLMUnavailable as exc:
                ok = False
                print(f"  FAIL {model:<22} {schema.__name__:<17} {exc}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
