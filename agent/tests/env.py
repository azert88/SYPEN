"""A complete agent environment on a temp directory. `engine()` builds a NEW Engine over the same durable pieces,
which is exactly what a process restart looks like."""
from __future__ import annotations

import os
from pathlib import Path
from datetime import timedelta

import energymind_contracts as c
from energymind_agent.infra.audit import AuditUnavailable, JsonlAudit
from energymind_agent.infra.checkpointing import make_checkpointer
from energymind_agent.infra.clock import FakeClock
from energymind_agent.engine import Engine
from energymind_agent.coordination.executor import SandboxExecutor
from doubles import FakeApprovals, FakeWorld, LocalPolicyPort
from energymind_agent.infra.gateway import Ports
from energymind_agent.coordination.policy import load_policy
from energymind_agent.coordination.scope import HmacScope
from energymind_agent.infra.store import Store

from helpers import NOW, POLICY_PATH, request, verdict

I17_HYPS = ("sensor_bias:v", "service_connection_fault", "grid_voltage_event")


class SwitchableAudit(JsonlAudit):
    """Audit whose writes can be made to fail, to prove actions never run without a trace."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.broken_types: set[str] = set()

    def append(self, entry: dict) -> str:
        if entry.get("type") in self.broken_types or "*" in self.broken_types:
            raise AuditUnavailable("audit down (test)")
        return super().append(entry)


# Opt-in: run the Env-based suites (reliability, engine, ...) with PostgreSQL checkpoints instead of SQLite.
#   docker compose --env-file agent/.stack.env --profile postgres up -d postgres
#   set EM_TEST_PG_DSN=postgresql://energymind:<POSTGRES_PASSWORD>@127.0.0.1:5432/energymind
# Each Env gets its own fresh database (thread ids repeat across tests); conftest.py closes and drops them.
OPEN_SAVERS: list = []            # (database, saver) of every engine opened
CREATED_DBS: list[str] = []       # oldest first
KEEP_LIVE = 4                     # some tests use an earlier Env after building a later one


def release_pg(keep: int = 0) -> None:
    """Close the connections of all but the `keep` most recent Envs' databases and drop those databases."""
    import psycopg
    old = CREATED_DBS[:max(0, len(CREATED_DBS) - keep)]
    if not old:
        return
    for db, saver in [x for x in OPEN_SAVERS if x[0] in old]:
        try:
            saver.conn.close()
        except Exception:  # noqa: BLE001 - best effort: the database is dropped next
            pass
    OPEN_SAVERS[:] = [x for x in OPEN_SAVERS if x[0] not in old]
    with psycopg.connect(os.environ["EM_TEST_PG_DSN"], autocommit=True) as conn:
        for db in old:
            conn.execute(f'DROP DATABASE IF EXISTS "{db}" WITH (FORCE)')
    del CREATED_DBS[:len(old)]


def _pg_database(data_dir) -> str:
    """A fresh database for a new Env. Property tests build hundreds of Envs in one test: all but the few most recent
    are released first, which bounds the server's connections."""
    import psycopg
    import hashlib
    base = os.environ["EM_TEST_PG_DSN"]
    # one database per data directory: a second Env on the same directory is a process restart and must see the
    # same checkpoints, exactly as with the SQLite file beside the store
    name = "t_" + hashlib.sha256(str(Path(data_dir).resolve()).encode()).hexdigest()[:16]
    if name in CREATED_DBS:
        return base.rsplit("/", 1)[0] + "/" + name
    release_pg(keep=KEEP_LIVE - 1)
    with psycopg.connect(base, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        conn.execute(f'CREATE DATABASE "{name}"')
    CREATED_DBS.append(name)
    return base.rsplit("/", 1)[0] + "/" + name


class Env:
    def __init__(self, tmp_path, *, truth="sensor_bias", channels=("v",), label="unresolved", conf=0.45,
                 hypotheses=I17_HYPS, neighbours=("H11", "H13"), has_upstream=True, novel=False, deadline_s=180,
                 allowed=None, check_latency_s=0.0, version=1, verdicts=None, policy_version=None):
        self.clock = FakeClock(NOW)
        self.store = Store(tmp_path / "agent.db")
        self.audit = SwitchableAudit(tmp_path / "audit.jsonl", self.clock)
        self.world = FakeWorld(truth=truth, channels=channels, neighbours=neighbours, has_upstream=has_upstream,
                               clock=self.clock, check_latency_s=check_latency_s)
        self.scope = HmacScope(b"test-secret", self.clock)
        self.policy = load_policy(POLICY_PATH)
        if policy_version:
            self.policy = {**self.policy, "version": policy_version}
        self.executor = SandboxExecutor(self.store, self.clock)
        self.approvals = FakeApprovals()
        self.policy_port = LocalPolicyPort(self.policy, self.clock)
        vs = verdicts or [verdict(label=label, conf=conf, channels=channels, hypotheses=hypotheses, novel=novel)]
        nodes = sorted({v.node_id for v in vs})
        token = self.scope.issue("I17", version, nodes, "F1")
        self.request = request(vs, version=version, deadline_s=deadline_s, allowed=allowed, scope=token)
        self.thread = f"INV-I17-{version}"
        self.checkpoint_target = _pg_database(tmp_path) if os.environ.get("EM_TEST_PG_DSN") else None

    def ports(self, **override) -> Ports:
        base = dict(context=self.world, evidence=self.world, checks=self.world, simulation=self.world,
                    retrieval=self.world, policy=self.policy_port, execution=self.executor, approvals=self.approvals)
        base.update(override)
        return Ports(**base)

    def engine(self, *, crash=None, ports=None, policy_dict=None, coordinator=None, llm=None, lease_ttl_s=None,
               lease_wait_s=None, config=None, language="fr", agent="planner", **ports_override) -> Engine:
        """`policy=`, `checks=`, ... override a PORT; `policy_dict=` overrides the policy file contents;
        `config=` a RuntimeConfig (default: configs/agent.yaml)."""
        cp = None
        if self.checkpoint_target:                 # a new connection per engine = a process restart on the same DB
            cp = make_checkpointer(self.checkpoint_target)
            OPEN_SAVERS.append((self.checkpoint_target.rsplit("/", 1)[1], cp))
        holder: list = []
        if agent == "planner":                    # the agent loop driven by the rules planner (tests/doubles.py)
            agent = planner_agent(lambda: holder[0], self.audit, config)
        eng = Engine(ports or self.ports(**ports_override), self.store, self.clock, self.audit,
                     policy_dict or self.policy, self.scope, crash=crash, coordinator=coordinator, llm=llm,
                     lease_ttl_s=lease_ttl_s, lease_wait_s=lease_wait_s, config=config, language=language,
                     checkpointer=cp, agent=agent)
        holder.append(eng)
        return eng

    # ---- helpers for approvals ----
    def pending(self, res: c.InvestigationResource) -> list[str]:
        return res.pending_approval_action_hashes

    def action(self, res: c.InvestigationResource, name: str) -> c.ProposedAction:
        return next(a for a in res.proposal.proposed_actions if a.action == name)

    def resume_request(self, action_hash: str, decision="approved", reason="", override_action=None,
                       approval_id="A1", version=None, expires_in_s=7200, put=True, incident_id="I17") -> c.ResumeRequest:
        version = version or self.request.incident.incident_version
        if put:
            self.approvals.put(c.ApprovalRecord(
                approval_id=approval_id, incident_id=incident_id, incident_version=version, action_hash=action_hash,
                decision=decision, operator_id="op-1", reason=reason, override_action=override_action,
                decided_at=self.clock.now(), expires_at=self.clock.now() + timedelta(seconds=expires_in_s)))
        return c.ResumeRequest(approval_id=approval_id, action_hash=action_hash, expected_incident_version=version,
                               decision=decision, reason=reason, override_action=override_action)

    def effects(self) -> list[str]:
        return list(self.executor.effects)


def effect_actions(env: Env) -> set[str]:
    """Names of the actions whose effect was applied (keys are '<hash>:v<n>')."""
    res = env.engine().resource(env.thread)
    hashes = {k.rsplit(":v", 1)[0] for k in env.effects()}
    return {a.action for a in res.proposal.proposed_actions if a.action_hash in hashes} if res.proposal else set()


def planner_agent(engine_ref, audit, config=None, llm=None):
    """An AgentRuntime with the real loop, tools and prompt, and a test LLM (default: the rules-planner double)."""
    from doubles import PlannerLLM
    from energymind_agent.engine.agentic import AgentRuntime
    from energymind_agent.harness.loop import AgentLoop
    from energymind_agent.harness.spec import load_specs
    from energymind_agent.harness.toolset import build_registry
    from energymind_agent.infra.runtime_config import default_config
    cfg = config or default_config()
    agent_dir = Path(__file__).resolve().parents[1]
    spec = load_specs(agent_dir / "configs" / "agents.yaml", llm_cfg=cfg.llm.model_dump())["investigator"]
    loop = AgentLoop(spec, llm or PlannerLLM(engine_ref), build_registry(), audit,
                     prompts_dir=agent_dir / "energymind_agent" / "llm" / "prompts")
    return AgentRuntime(loop=loop, spec=spec)
