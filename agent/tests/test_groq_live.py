"""One real round trip to Groq: the configured model calls a tool with valid JSON arguments (needs GROQ_API_KEY)."""
import json
import time

import pytest
import yaml

from energymind_agent.harness.groq_client import GroqLLM
from energymind_agent.harness.ratelimit import RateLimiter
from energymind_agent.infra.config import Settings
from energymind_agent.infra.paths import REPO_ROOT

pytestmark = pytest.mark.live


def test_live_tool_call_round_trip():
    key = Settings().groq_api_key
    if key is None:
        pytest.skip("GROQ_API_KEY not set")
    cfg = yaml.safe_load((REPO_ROOT / "agent" / "configs" / "agent.yaml").read_text(encoding="utf-8"))["llm"]
    llm = GroqLLM(cfg, api_key=key.get_secret_value(), limiter=RateLimiter(cfg["assumed_tpm"], cfg["assumed_rpd"]))
    tool = {"type": "function", "function": {"name": "get_node_context", "description": "Grid context of one node",
            "parameters": {"type": "object", "properties": {"node_id": {"type": "string"}}, "required": ["node_id"]}}}
    turn = llm.complete([{"role": "user", "content": "Look up the grid context of house_07."}], [tool],
                        deadline=time.monotonic() + 60)
    assert turn.tool_calls and turn.tool_calls[0].name == "get_node_context"
    assert json.loads(turn.tool_calls[0].arguments)["node_id"] == "house_07"
    assert turn.prompt_tokens > 0
