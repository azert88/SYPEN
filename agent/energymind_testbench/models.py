"""The structured inputs of the test bench (plan §4). Inputs describe a SITUATION, never an outcome; `expect` is graded
after the run against what the system did and the revealed truth, so it is a test, not a script.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

import energymind_contracts as c


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Fault(_In):
    type: str = Field(description="none, a report Table 7 subtype (bias, drift, scale, noise, frozen, dropout, delay, "
                                  "replay, falsified, voltage_sag, outage, demand_step, duty_cycle, phase_imbalance, "
                                  "benign_new_load, benign_pv_ramp) or service_connection_fault")
    severity: float = Field(default=1.0, description="0.3, 0.6 or 1.0")
    duration_min: int = Field(default=45, ge=15, le=240)
    channel: str | None = Field(default=None, description="v, i or p for bias / drift / noise / scale")


class Topology(_In):
    neighbours_offline: list[str] = Field(default_factory=list, description="meters that stop reporting")
    upstream_meter: bool = True


class Chaos(_In):
    kill: list[Literal["feeder", "cases", "approvals"]] = Field(default_factory=list)
    llm: Literal["on", "off", "revoked_key"] = "on"


class Expect(_In):
    no_auto_repair: bool | None = Field(default=None, description="no data repair applied unless the truth is a "
                                                                   "measurement problem")
    true_family_kept: bool | None = Field(default=None, description="the true cause's family is still open or supported")
    max_checks: int | None = Field(default=None, ge=0, le=3)
    status: str | None = Field(default=None, description="expected proposal status, e.g. unresolved")
    human_needed: bool | None = None


class ScenarioSpec(_In):
    kind: Literal["scenario"] = "scenario"
    house: str = "house_07"
    at: datetime = Field(default_factory=lambda: datetime.fromisoformat("2018-07-14T18:15:00+01:00"),
                         description="an instant of the published 2018 dataset (Africa/Tunis)")
    fault: Fault
    topology: Topology = Topology()
    detector: Literal["reference"] = "reference"
    chaos: Chaos = Chaos()
    language: Literal["fr", "en", "ar"] = "en"
    seed: int = 7
    expect: Expect = Expect()


class VerdictInput(_In):
    """Exactly what the detection teammate sends (MESSAGES.md §A), validated with the contract before submission."""
    kind: Literal["verdict"] = "verdict"
    verdict: dict
    feeder_id: str | None = None
    source_tz: str = "UTC"
    chaos: Chaos = Chaos()
    language: Literal["fr", "en", "ar"] = "en"
    expect: Expect = Expect()


class DecisionInput(_In):
    kind: Literal["decision"] = "decision"
    run_id: str
    action_hash: str = Field(pattern="^sha256:[0-9a-f]{64}$")
    decision: Literal["approved", "rejected", "overridden", "more_evidence"]
    reason: str = ""
    override_action: dict | None = None


class SuiteSpec(_In):
    kind: Literal["suite"] = "suite"
    seed: int = 7
    items: list[ScenarioSpec | VerdictInput] = Field(min_length=1, max_length=50)


def schemas() -> dict:
    return {m.__name__: m.model_json_schema() for m in (ScenarioSpec, VerdictInput, DecisionInput, SuiteSpec)}
