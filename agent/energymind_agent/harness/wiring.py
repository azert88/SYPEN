"""Builds the production agent: the Groq client (shared rate limiter), the tool registry, the investigator spec.

No key means no agent: the service then refuses to start when the LLM is required, and otherwise every investigation
ends visibly "agent unavailable" (flag + inspection). Nothing substitutes a scripted agent.
"""
from __future__ import annotations

from pathlib import Path

from ..infra.config import Settings
from ..infra.runtime_config import RuntimeConfig
from .groq_client import GroqLLM, KeySlot, groq_transport
from .loop import AgentLoop
from .ratelimit import RateLimiter
from .spec import load_specs
from .toolset import build_registry

AGENT_DIR = Path(__file__).resolve().parents[2]
AGENTS_PATH = AGENT_DIR / "configs" / "agents.yaml"
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "llm" / "prompts"


def api_keys(single: str | None, several: str | None) -> list[str]:
    """GROQ_API_KEY and GROQ_API_KEYS (comma-separated, one per account), in order, each once."""
    out: list[str] = []
    for k in [single or "", *(several or "").split(",")]:
        k = k.strip()
        if k and k not in out:
            out.append(k)
    return out


def build_agent(settings: Settings, cfg: RuntimeConfig, audit, *, agent_name: str = "investigator",
                agents_path: str | Path = AGENTS_PATH):
    from ..engine.agentic import AgentRuntime
    if not settings.llm_enabled:
        return None
    keys = api_keys(settings.groq_api_key.get_secret_value() if settings.groq_api_key else None,
                    settings.groq_api_keys.get_secret_value() if settings.groq_api_keys else None)
    if not keys:
        if settings.llm_required:
            raise RuntimeError("the agent needs an LLM: set GROQ_API_KEY (or EM_LLM_REQUIRED=false to run without "
                               "an agent, every case then ends 'agent unavailable')")
        return None
    if cfg.llm is None:
        raise RuntimeError("agent.yaml has no llm block: the agent loop has no model to run")
    llm_cfg = cfg.llm.model_dump()
    spec = load_specs(agents_path, llm_cfg=llm_cfg)[agent_name]
    # one budget per key (per account): the client rotates between them
    slots = [KeySlot(k, RateLimiter(cfg.llm.assumed_tpm, cfg.llm.assumed_rpd), groq_transport(k, float(llm_cfg["timeout_s"])))
             for k in keys]
    llm = GroqLLM({**llm_cfg, "model": spec.model}, slots=slots)
    loop = AgentLoop(spec, llm, build_registry(), audit, prompts_dir=PROMPTS_DIR)
    return AgentRuntime(loop=loop, spec=spec)
