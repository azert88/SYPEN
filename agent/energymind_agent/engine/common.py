"""Constants, errors and the graph state shared by every engine module."""
from __future__ import annotations

import copy
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import energymind_contracts as c

from ..infra.audit import AuditUnavailable
from ..case.catalog import CHECKS, LAWS
from ..infra.checkpointing import make_checkpointer
from ..infra.clock import Clock
from ..infra.gateway import Budget, CallContext, Ports, ToolGateway
from ..case.hypotheses import (apply_physics_evidence, count_independent_sources, ensure_rival_families, from_strings,
                         open_families, update_hypotheses)
from ..case.attribution import pick_attribution
from ..case.inquiry import Inquiry, verdict_hash, window_ref
from ..case.context_intake import from_grid_context, from_verdict, parse_node_context
from energymind_contracts.law_catalog import law_requirements
from ..coordination.signature import build_signature
from ..llm.client import LLMUnavailable
from ..llm.explainer import draft_explanation
from ..llm.packet import build_packet
from ..llm.planner import choose_check
from ..case.planner import could_rule_out, candidate_checks, plan_next
from ..coordination.policy import validate_approval
from ..case.catalog import REASONING
from ..infra.events import envelope
from ..case.proposal_builder import NoSafeAction, build_proposal, fallback_proposal
from ..infra.runtime_config import RuntimeConfig, default_config
from ..coordination.scope import HmacScope
from ..infra.store import Store



# sypen: `investigate` is the agent loop (one LLM turn per step, routing to itself until a proposal is submitted)
NODES = ["validate", "context", "assess", "investigate", "propose", "policy", "dispatch"]
GRAPH_NODES = [*NODES, "await"]
ALL_CRASH_POINTS = [f"{w}:{n}" for n in NODES for w in ("before", "after")] + ["after_reserve", "after_intent",
                                                                               "after_submit"]
STEP_STATUS = {"validate": "evidence_received", "context": "evidence_received", "assess": "investigating",
               "investigate": "investigating", "law_screen": "investigating",
               "plan": "investigating", "act": "investigating",
               "retrieve": "retrieving", "propose": "proposing", "policy": "policy_evaluated",
               "dispatch": "policy_evaluated", "await": "awaiting_approval"}
ACTIVE = ["evidence_received", "investigating", "retrieving", "proposing", "policy_evaluated"]

_EXEC_LOCKS: dict[str, threading.Lock] = {}
_EXEC_LOCKS_GUARD = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _EXEC_LOCKS_GUARD:
        return _EXEC_LOCKS.setdefault(key, threading.Lock())


def lease_name(thread: str) -> str:
    return f"thread:{thread}"


class SimulatedCrash(BaseException):
    """Raised by tests at a crash point. A BaseException so no `except Exception` can swallow a process death."""


class LostRace(Exception):
    """This worker no longer owns the investigation (its lease expired and another worker took over)."""


class EngineError(Exception):
    def __init__(self, code: str, message: str, *, expected_version: int | None = None,
                 current_version: int | None = None):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message
        self.expected_version, self.current_version = expected_version, current_version

    def body(self, request_id: str) -> c.ErrorBody:
        return c.ErrorBody(request_id=request_id, error=c.ErrorDetail(
            code=self.code, message=self.message, retryable=self.code == "DEPENDENCY_UNAVAILABLE",
            expected_version=self.expected_version, current_version=self.current_version))


class GraphState(TypedDict):
    s: dict      # the whole investigation state, JSON-pure; replaced by every node

