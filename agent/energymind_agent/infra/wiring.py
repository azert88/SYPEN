"""Builds the agent's ports from configuration. Every external capability is a URL; a missing URL refuses startup.

The policy port is the versioned policy file (report Table 8: "policy file now, OPA later") unless EM_POLICY_URL points
to the governance owner's gateway. The executor is the agent's sandbox executor unless EM_EXECUTOR_URL is set.
"""
from __future__ import annotations

from ..adapters.http import (HttpApprovalPort, HttpExecutionPort, HttpFeederPort, HttpPolicyPort,
                            HttpRetrievalPort)
from ..adapters.policy_file import PolicyFilePort
from .clock import Clock
from .config import Settings
from .gateway import Ports


class MissingService(RuntimeError):
    pass


def build_ports(settings: Settings, clock: Clock, policy: dict) -> Ports:
    missing = [name for name, url in (("EM_FEEDER_URL", settings.feeder_url), ("EM_CASES_URL", settings.cases_url),
                                      ("EM_APPROVALS_URL", settings.approvals_url)) if not url]
    if missing:
        raise MissingService(f"service URL(s) not configured: {', '.join(missing)} (the agent never runs on doubles)")
    t = settings.http_timeout_s
    feeder = HttpFeederPort(settings.feeder_url, timeout_s=t)
    grid = HttpFeederPort(settings.grid_url, timeout_s=t) if settings.grid_url else feeder
    node_context = HttpFeederPort(settings.node_context_url, timeout_s=t) if settings.node_context_url else grid
    laws = HttpFeederPort(settings.physics_url, timeout_s=t) if settings.physics_url else feeder
    return Ports(
        context=feeder, evidence=feeder, checks=feeder, simulation=feeder,
        retrieval=HttpRetrievalPort(settings.cases_url, timeout_s=t),
        policy=HttpPolicyPort(settings.policy_url, timeout_s=t) if settings.policy_url else PolicyFilePort(policy, clock),
        execution=HttpExecutionPort(settings.executor_url, timeout_s=t) if settings.executor_url else None,
        approvals=HttpApprovalPort(settings.approvals_url, timeout_s=t),
        grid=grid, estimates=feeder, node_context=node_context, laws=laws, measurements=feeder,
        graph_explore=node_context)
