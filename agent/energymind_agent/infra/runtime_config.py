"""Runtime values, loaded from configs/agent.yaml and validated. Nothing the agent acts on is a constant in code.

`RuntimeConfig.version` is the hash of the file's content: it is pinned in every investigation and checked again when a
human decision resumes it, so an approval given under other values cannot be applied (report 8.3: pinned versions).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

import energymind_contracts as c

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "agent.yaml"
_CONTRACT_MAX_CHECKS = c.InvestigationConstraints.model_fields["max_checks"].metadata


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Identity(_Section):
    agent_version: str = Field(min_length=1)
    workflow_version: str = Field(min_length=1)


class Investigation(_Section):
    deadline_s: int = Field(gt=0)
    unfinished_nudges: int = Field(default=1, ge=0)   # submissions returned as "not finished yet" (design 5.3)
    check_window_steps: int = Field(default=6, ge=1)  # a check spans at least this many data steps (see agent.yaml)
    data_step_minutes: int = Field(default=15, gt=0)  # the readings' step (v3: 15 min): what one data step is
    belief_alpha: float = Field(default=1.0, gt=0)     # Laplace smoothing of the measured outcome counts
    belief_prior_floor: float = Field(default=0.01, gt=0)  # start weight of a cause the detector does not name
    reserve_s: int = Field(ge=0)
    watchdog_margin_s: int = Field(ge=0)
    max_checks: int = Field(ge=0)
    max_attempts: int = Field(ge=1)
    recursion_limit: int = Field(ge=10)
    retrieval_top_k: int = Field(ge=1)


class Episode(_Section):
    growth_factor: float = Field(gt=1)       # re-investigate once a house's episode is this many times longer
    confidence_step: float = Field(gt=0)     # ... or its confidence moved this much since the last investigation
    policy_lines: list[str] = Field(default_factory=list)   # ... or it crossed one of these policy confidence lines


class Coordination(_Section):
    episode: Episode
    group_margin_s: int = Field(ge=0)
    repeat_window_h: int = Field(gt=0)
    scope_ttl_extra_s: int = Field(ge=0)


class Leases(_Section):
    ttl_s: float = Field(gt=0)
    wait_s: float = Field(gt=0)


class Claims(_Section):
    rel_tol: float = Field(gt=0, lt=0.2)
    top_attributions: int = Field(ge=0, le=20)


class Curation(_Section):
    card_ttl_days: int = Field(gt=0)


class Retention(_Section):
    checkpoint_days: int = Field(gt=0)


class Laws(_Section):
    min_neighbours: int = Field(ge=1)


class Footprint(_Section):
    zone_share: float = Field(gt=0, le=1)    # this share of the zone alarming together = a zone-wide footprint


class Api(_Section):
    events_page: int = Field(gt=0)
    operator_queue: int = Field(gt=0)
    events_page_max: int = Field(gt=0)


class Watch(_Section):
    """The physics watch (task 6): every house, every window, the law service decides. Off unless switched on."""
    enabled: bool = False
    window_s: int = Field(default=900, ge=60)          # length of one evaluated window (the detector's own is 15 minutes)
    min_consecutive: int = Field(default=1, ge=1)      # windows in a row with a violated law before a case opens
    keep_windows: int = Field(default=8, ge=1)         # reports kept per house in memory
    nodes: list[str] = Field(default_factory=list)     # the houses watched (run_stack fills it from the dataset)

    @model_validator(mode="after")
    def _ring(self) -> "Watch":
        if self.keep_windows < self.min_consecutive:
            raise ValueError("watch.keep_windows must be at least watch.min_consecutive")
        return self


class LLM(_Section):
    """The agent loop's model (sypen design 5.4). Limits are the starting assumption; Groq's headers replace them."""
    provider: str = Field(pattern="^groq$")
    model: str = Field(min_length=1)
    fallback_model: str | None = None
    reasoning_effort: str | None = Field(default=None, pattern="^(low|medium|high)$")
    temperature: float = Field(ge=0, le=2)
    max_completion_tokens: int = Field(gt=0)
    assumed_tpm: int = Field(gt=0)
    assumed_rpd: int = Field(gt=0)
    max_wait_s: float = Field(gt=0)
    transient_retries: int = Field(ge=0)
    timeout_s: float = Field(gt=0)
    min_rest_s: float = Field(default=2.0, ge=0)   # a rate-limited key rests at least this long


class RuntimeConfig(_Section):
    name: str
    identity: Identity
    investigation: Investigation
    coordination: Coordination
    leases: Leases
    claims: Claims
    curation: Curation
    retention: Retention
    laws: Laws
    footprint: Footprint
    api: Api
    watch: Watch = Field(default_factory=Watch)
    llm: LLM | None = None                   # None: no agent loop can start (the engine refuses, it never scripts)
    version: str = ""                        # filled by load(): hash of the file content

    @model_validator(mode="after")
    def _limits(self) -> "RuntimeConfig":
        ceiling = _contract_max_checks()
        if ceiling is not None and self.investigation.max_checks > ceiling:
            raise ValueError(f"max_checks={self.investigation.max_checks} exceeds the contract ceiling of {ceiling} "
                             "(report 8.1: at most three approved checks)")
        if self.investigation.reserve_s >= self.investigation.deadline_s:
            raise ValueError("reserve_s must be smaller than deadline_s")
        return self

    @classmethod
    def load(cls, path: str | Path | None = None) -> "RuntimeConfig":
        path = Path(path or os.environ.get("EM_AGENT_CONFIG") or DEFAULT_PATH)
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text) or {}
        return cls.model_validate({**data, "version": c.sha256_of(text)})

    def with_values(self, **sections) -> "RuntimeConfig":
        """A copy with some sections replaced (tests and the test bench); the version changes with the content."""
        data = self.model_dump()
        for name, values in sections.items():
            data[name] = {**data[name], **values}
        data.pop("version")
        return RuntimeConfig.model_validate({**data, "version": c.sha256_of(data)})


def _contract_max_checks() -> int | None:
    for m in _CONTRACT_MAX_CHECKS:
        if getattr(m, "le", None) is not None:
            return m.le
    return None


@lru_cache(maxsize=4)
def default_config(path: str | None = None) -> RuntimeConfig:
    return RuntimeConfig.load(path)
