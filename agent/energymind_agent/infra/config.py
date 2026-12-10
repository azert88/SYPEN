"""Runtime settings. Secrets are SecretStr (never printed), read from the environment or a git-ignored `.env`.

The LLM is ON and REQUIRED by default: the service refuses to start without `GROQ_API_KEY` unless
`EM_LLM_REQUIRED=false` is set explicitly. It is a cloud service: only reduced, aliased evidence packets leave the
machine (plan D8); enable Groq's Zero Data Retention in the console. At run time an LLM failure never stops an
investigation: the template is used and the failure is visible in /readyz and the metrics.
"""
from __future__ import annotations

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .clock import Clock
from .paths import REPO_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EM_", env_file=(str(REPO_ROOT / ".env"), ".env"), extra="ignore", populate_by_name=True)

    groq_api_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("GROQ_API_KEY", "groq_api_key"))
    # more keys, one per account, comma-separated: the agent's client rotates between them (harness/wiring.py)
    groq_api_keys: SecretStr | None = Field(default=None, validation_alias=AliasChoices("GROQ_API_KEYS", "groq_api_keys"))
    llm_enabled: bool = True
    llm_required: bool = True

    @field_validator("groq_api_key", "groq_api_keys", "client_keys", mode="before")
    @classmethod
    def _blank_is_none(cls, v):
        """`GROQ_API_KEY=` left empty in .env (up.ps1's "run without the model") is no key, not an empty one."""
        raw = v.get_secret_value() if isinstance(v, SecretStr) else v
        return None if raw is None or not str(raw).strip() else v
    llm_model: str = "openai/gpt-oss-120b"
    llm_fallback_model: str = "openai/gpt-oss-20b"
    llm_timeout_s: float = 10.0
    llm_max_tokens: int = 2000
    llm_reasoning_effort: str = "low"
    llm_attempts: int = 3
    llm_min_remaining_s: float = 0.5        # below this time before the deadline, the LLM is not called
    breaker_failures: int = 5
    breaker_open_s: float = 60.0

    hmac_secret: SecretStr | None = None
    # one key per role; the service refuses to start with none (fail closed)
    detector_api_key: SecretStr | None = None     # may ingest verdicts
    approvals_api_key: SecretStr | None = None    # the approval service: may resume investigations
    ops_api_key: SecretStr | None = None          # operators: maintenance, rejected inputs
    inspector_api_key: SecretStr | None = None    # the simulated inspector: reports approved inspections (design 5.5)
    inspection_url: str | None = None             # the inspection service: the scorecard's after-the-fact evaluation
    operator_api_key: SecretStr | None = None     # operator interface (/operator): reads; decisions are forwarded to
                                                  # the approval service under the same operator key
    client_api_key: SecretStr | None = None       # the client: may approve a card for the Noosphere (secure cards)
    # customer keys, each bound to ONE house: "key1:house_02,key2:house_05" (EM_CLIENT_KEYS). A house-bound key reads only
    # that house's own data; it is not the `client` role above and cannot approve cards or work orders
    client_keys: SecretStr | None = None
    dev_cors: bool = False                        # EM_DEV_CORS=1: lets the Next dev server (localhost:3000) call the API
    tech_manager_api_key: SecretStr | None = None # the technical manager: reads security alerts, the ledger, card integrity
    # secure Noosphere cards: the vault exists only when a PostgreSQL DSN is set (compose `postgres`); never a fallback
    noosphere_dsn: str | None = None              # postgresql://... the `noosphere` schema (scripts/db/noosphere.sql)
    keys_dir: str | None = None                   # site key files (git-ignored agent/keys; scripts/keys.py makes them)
    site_id: str = "tunis-feeder"                 # this site's name in the Noosphere
    noosphere_certificate_ttl_s: int = 900        # how long a retrieval certificate of sealed cards stays valid
    noosphere_keepalive_s: float = 15.0           # the security stream's keep-alive
    noosphere_ledger_page: int = 50               # default page of GET /v1/security/ledger
    noosphere_k: int = 3                          # k-anonymity: distinct houses or sites that must be able to match a card
    qdrant_url: str | None = Field(default=None, validation_alias=AliasChoices("QDRANT_URL", "EM_QDRANT_URL"))
    maintenance_interval_s: float = 15.0
    data_dir: str = "data"
    checkpoint_target: str | None = None      # SQLite path (default) or postgresql://... DSN
    checkpoint_pool_max: int = 8              # PostgreSQL checkpoints: pooled connections, checked before use
    policy_path: str | None = None
    agent_config_path: str | None = None      # configs/agent.yaml by default (EM_AGENT_CONFIG_PATH)
    language: str = "en"                  # the jury reads English; "fr" and "ar" stay available (EM_LANGUAGE)
    execution_mode: str = "active"            # active | shadow (policy evaluated and logged, nothing executed)
    # teammate services (or their services): one URL each; the agent never runs on test doubles
    feeder_url: str | None = None             # checks, evidence, context, simulation, estimates
    grid_url: str | None = None               # GridContext; defaults to feeder_url
    node_context_url: str | None = None       # NodeContext (2.2.0); defaults to grid_url, then feeder_url
    physics_url: str | None = None            # law engine (2.2.0, ours); defaults to feeder_url
    cases_url: str | None = None              # retrieval of approved cases
    approvals_url: str | None = None          # approval service
    policy_url: str | None = None             # OPA gateway; default: the versioned policy file
    executor_url: str | None = None           # external executor; default: the sandbox executor
    replay_url: str | None = None             # replay service: the ML team's detector output streamed in (platform)
    replay_admin_key: SecretStr | None = None # its admin key (the platform's replay controls)
    detector_audit: str | None = None         # the detector bundle's leakage_audit.json (shown on Inside)
    demo_recorded: str | None = None          # the date of the recorded demo run that seeded this store, if any
    platform_config_path: str | None = None   # configs/platform.yaml by default
    http_timeout_s: float = 10.0
    host: str = "127.0.0.1"
    port: int = 8000
    cases_curation_key: SecretStr | None = None   # lets the agent submit candidate cards
    cases_reviewer_key: SecretStr | None = None   # lets the platform's reviewer publish or decline candidate cards
    calibration_dir: str | None = None             # this site's learned law tolerances and check thresholds
    benchmark_mode: bool = False              # accepts simulated_ground_truth outcomes (benchmark only)
    testbench: bool = False                   # mounts /v1/testbench (dev and demo only)
    testbench_api_key: SecretStr | None = None
    bench_url: str | None = None              # scenario service (benchmark stand-in) used by the test bench
    bench_api_key: SecretStr | None = None
    services_admin_key: SecretStr | None = None   # chaos switches of the services (test bench only)
    testbench_operator_key: SecretStr | None = None   # the console decides as this operator (approval service)
    # physics watch overrides (EM_WATCH_ENABLED=1, EM_WATCH_NODES=H01,H02): unset = what configs/agent.yaml says
    watch_enabled: bool | None = None
    watch_nodes: str | None = None            # comma-separated house ids

    def client_key_houses(self) -> list[tuple[str, str]]:
        """[(key, house)] from EM_CLIENT_KEYS; a pair that is not `key:house` stops the service at start."""
        out = []
        for pair in (self.client_keys.get_secret_value() if self.client_keys else "").split(","):
            if pair.strip():
                key, _, house = pair.strip().partition(":")
                if not key.strip() or not house.strip():
                    raise ValueError("EM_CLIENT_KEYS is 'key:house' pairs, comma-separated")
                out.append((key.strip(), house.strip()))
        return out

    def watch_overrides(self) -> dict:
        """The `watch` section values the environment overrides (nothing set: an empty dict)."""
        out: dict = {}
        if self.watch_enabled is not None:
            out["enabled"] = self.watch_enabled
        if self.watch_nodes is not None:
            out["nodes"] = [n.strip() for n in self.watch_nodes.split(",") if n.strip()]
        return out


def build_llm(settings: Settings, clock: Clock):
    """The Groq client. None only when the LLM is explicitly disabled, or not required and without a key.
    Raises when the LLM is required but no key is configured: the service must not start silently degraded."""
    if not settings.llm_enabled:
        return None
    from ..harness.wiring import api_keys
    keys = api_keys(settings.groq_api_key.get_secret_value() if settings.groq_api_key else None,
                    settings.groq_api_keys.get_secret_value() if settings.groq_api_keys else None)
    if not keys:
        if settings.llm_required:
            raise RuntimeError("the LLM is required but GROQ_API_KEY is not set (set it, or EM_LLM_REQUIRED=false)")
        return None
    from ..llm.client import GroqLLM
    # the same key list as the agent's client (harness/wiring.py): this one uses the first key
    return GroqLLM(settings.model_copy(update={"groq_api_key": SecretStr(keys[0])}), clock)
