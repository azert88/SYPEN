"""Run the agent service: `python -m energymind_agent.service` (settings from the environment and .env).

Every external capability comes from a configured URL (EM_FEEDER_URL, EM_CASES_URL, EM_APPROVALS_URL, ...); the
service refuses to start without them, without API keys, without the scope secret, or without the LLM key when the LLM
is required. It never falls back to a test double.
"""
from __future__ import annotations

import logging

import uvicorn

from ..infra.clock import SystemClock
from ..infra.config import Settings, build_llm
from ..coordination.policy import load_policy
from ..infra.single_instance import AnotherAgentRunning, acquire
from ..infra.wiring import build_ports
from .app import create_app
from .logredact import log_config


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings()
    try:
        lock = acquire(settings.data_dir)       # one agent per store (SQLite outbox and approvals): held for life
    except AnotherAgentRunning as exc:
        raise SystemExit(str(exc)) from None
    clock = SystemClock()
    policy = load_policy(settings.policy_path)
    ports = build_ports(settings, clock, policy)
    app = create_app(settings, ports=ports, clock=clock, policy=policy, llm=build_llm(settings, clock))
    try:
        uvicorn.run(app, host=settings.host, port=settings.port, log_level="info", log_config=log_config())     # keys in ?key= never reach the log
    finally:
        lock.release()


if __name__ == "__main__":
    main()
