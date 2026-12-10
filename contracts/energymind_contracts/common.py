"""Shared vocabulary for every EnergyMind agent-layer contract.

Rules that apply to every model in this package:
- Unknown fields are rejected (extra="forbid"): a typo is an error, never silent data.
- Timestamps are timezone-aware ISO 8601 strings (UTC recommended).
- Enumerations below are the ONLY accepted values. Adding a value is a contract
  change: bump CONTRACT_VERSION and tell every consumer.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

CONTRACT_VERSION = "2.7.0"


class ContractModel(BaseModel):
    """Base class: strict, immutable, JSON-friendly."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        use_enum_values=True,
        populate_by_name=True,
    )


def _require_tz(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (e.g. 2026-07-14T17:15:00Z)")
    return value


AwareDatetime = Annotated[datetime, AfterValidator(_require_tz)]
Identifier = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:\-]+$")]
Sha256 = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class VerdictLabel(str, Enum):
    """Output of the detector. `unresolved` is a routing outcome, not a model class."""

    NORMAL = "normal"
    MEASUREMENT_PROBLEM = "measurement_problem"
    PHYSICAL_EVENT = "physical_event"
    UNRESOLVED = "unresolved"


class ActionType(str, Enum):
    """Mirror of configs/policy.yaml `actions`. policy.yaml is the source of truth."""

    FLAG_SAMPLE = "flag_sample"
    ADVISORY_ESTIMATE = "advisory_estimate"
    QUARANTINE_CHANNEL = "quarantine_channel"
    REQUEST_INSPECTION = "request_inspection"
    RECALIBRATE_METER = "recalibrate_meter"
    ISOLATE_LOAD = "isolate_load"
    # 2.7.0: field-useful actions (all human authority); approving one opens a work order
    DISPATCH_CREW = "dispatch_crew"
    NOTIFY_CUSTOMERS = "notify_customers"
    BILLING_REVIEW = "billing_review"
    SECURITY_CHECK = "security_check"
    RELIEF_PLAN = "relief_plan"
    REMOTE_METER_RESTART = "remote_meter_restart"


#: Actions that change a physical asset: always human, never proposed without evidence.
MUTATING_ACTIONS = frozenset({ActionType.RECALIBRATE_METER.value, ActionType.ISOLATE_LOAD.value,
                              ActionType.REMOTE_METER_RESTART.value})

#: 2.7.0: actions whose effect is a person doing something (a work order); the agent itself changes nothing.
FIELD_ACTIONS = frozenset({ActionType.DISPATCH_CREW.value, ActionType.NOTIFY_CUSTOMERS.value,
                           ActionType.BILLING_REVIEW.value, ActionType.SECURITY_CHECK.value,
                           ActionType.RELIEF_PLAN.value, ActionType.REMOTE_METER_RESTART.value})

#: Actions that "repair" or replace reported data. Repairing a real grid event hides it (report 1.2),
#: so these may never be proposed while a grid-family hypothesis is still open.
DATA_REPAIR_ACTIONS = frozenset({ActionType.QUARANTINE_CHANNEL.value, ActionType.ADVISORY_ESTIMATE.value})


class HypothesisKind(str, Enum):
    """Closed list of causes the investigation can reason about."""

    # real grid events (the data are good)
    GRID_VOLTAGE_EVENT = "grid_voltage_event"
    OUTAGE = "outage"
    DEMAND_CHANGE = "demand_change"
    SERVICE_CONNECTION_FAULT = "service_connection_fault"
    PHASE_IMBALANCE = "phase_imbalance"
    # measurement problems (the grid is fine)
    SENSOR_BIAS = "sensor_bias"
    SENSOR_DRIFT = "sensor_drift"
    SENSOR_SCALE = "sensor_scale"
    SENSOR_NOISE = "sensor_noise"
    FROZEN_OR_DROPOUT = "frozen_or_dropout"
    DELAY_OR_REPLAY = "delay_or_replay"
    FALSIFIED_REPORTING = "falsified_reporting"
    # benign
    BENIGN_NEW_LOAD = "benign_new_load"
    BENIGN_PV_RAMP = "benign_pv_ramp"
    # 2.4.0: the grid's own equipment and the customer's (the data are good)
    TRANSFORMER_OVERLOAD = "transformer_overload"
    PV_UNDERPERFORMANCE = "pv_underperformance"
    BATTERY_CHARGE_FAILURE = "battery_charge_failure"
    BATTERY_DISCHARGE_FAILURE = "battery_discharge_failure"
    # our own model may be wrong
    MODEL_MISMATCH = "model_mismatch"


class HypothesisStatus(str, Enum):
    OPEN = "open"
    SUPPORTED = "supported"
    ELIMINATED = "eliminated"


class Channel(str, Enum):
    """Canonical frame channels (CONTRACT.md). Per-phase channels use the *_l1.. suffix."""

    V = "v"
    I = "i"
    P = "p"
    Q = "q"
    S = "s"
    PF = "pf"
    E = "e"
    V_L1 = "v_l1"
    V_L2 = "v_l2"
    V_L3 = "v_l3"
    I_L1 = "i_l1"
    I_L2 = "i_l2"
    I_L3 = "i_l3"
    P_L1 = "p_l1"
    P_L2 = "p_l2"
    P_L3 = "p_l3"


#: Family of each hypothesis. Investigation separates FAMILIES with independent evidence;
#: inside one family only a local check is needed.
HYPOTHESIS_FAMILY: dict[str, str] = {
    "grid_voltage_event": "grid", "outage": "grid", "demand_change": "grid",
    "service_connection_fault": "grid", "phase_imbalance": "grid",
    "sensor_bias": "measurement", "sensor_drift": "measurement", "sensor_scale": "measurement",
    "sensor_noise": "measurement", "frozen_or_dropout": "measurement", "delay_or_replay": "measurement",
    "falsified_reporting": "measurement",
    "benign_new_load": "benign", "benign_pv_ramp": "benign",
    "transformer_overload": "grid",
    # 2.4.0 `asset`: a real fault of the customer's own equipment (PV array, battery, inverter); the data are good
    "pv_underperformance": "asset", "battery_charge_failure": "asset", "battery_discharge_failure": "asset",
    "model_mismatch": "model",
}

#: The 16 injected anomaly subtypes (report Table 7) -> the hypothesis that explains them.
SUBTYPE_TO_KIND: dict[str, str] = {
    "bias": "sensor_bias", "drift": "sensor_drift", "scale": "sensor_scale", "noise": "sensor_noise",
    "frozen": "frozen_or_dropout", "dropout": "frozen_or_dropout", "delay": "delay_or_replay",
    "replay": "delay_or_replay", "falsified": "falsified_reporting",
    "voltage_sag": "grid_voltage_event", "outage": "outage", "demand_step": "demand_change",
    "duty_cycle": "demand_change", "phase_imbalance": "phase_imbalance",
    "benign_new_load": "benign_new_load", "benign_pv_ramp": "benign_pv_ramp",
}


def kind_of(hypothesis: str) -> str:
    """'sensor_bias:v' -> 'sensor_bias'."""
    return hypothesis.split(":", 1)[0]


def families_of(hypotheses) -> set[str]:
    """Families of 'kind' or 'kind:channel' strings."""
    return {HYPOTHESIS_FAMILY[kind_of(h)] for h in hypotheses}


class ConfidenceComponents(ContractModel):
    """The four separate quantities of report Table 12. None = unknown, NEVER a reassuring 1.0."""

    surprise: Probability | None = None
    cause: Probability | None = None
    localisation: Probability | None = None
    inputs: Probability | None = None
