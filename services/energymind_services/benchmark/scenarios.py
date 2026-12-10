"""Physically consistent fault generator on the published dataset (FINISH_PLAN Task 4, report 4.3).

- A MEASUREMENT problem changes only what one meter reports (Phase 1 formulas): the grid and every other meter, the
  upstream meter included, are untouched, so physical relations across meters break.
- A REAL or BENIGN event changes the GRID (slack voltage, a load, PV, a line) and the power flow is re-solved for the
  affected steps; every meter then follows the new state: U_event = U_measured_clean * vm_event / vm_base, which keeps
  each meter's own noise and gain. The upstream meter moves by the change of the transformer's power flow.

Labels are written apart from the measured view and never reach a check, the detector, or the agent.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import energymind_contracts as c

from ..data.feeder_data import FeederData
from ..data.scenario_view import load_measured  # noqa: F401  (re-export)
from .grid import GridModel
from .truth import TruthData

MEASUREMENT = ["bias", "drift", "scale", "noise", "frozen", "dropout", "delay", "replay", "falsified"]
PHYSICAL = ["voltage_sag", "outage", "demand_step", "duty_cycle", "phase_imbalance", "service_connection_fault"]
BENIGN = ["benign_new_load", "benign_pv_ramp"]
FAMILY = {**{s: "measurement" for s in MEASUREMENT}, **{s: "physical" for s in PHYSICAL}, **{s: "benign" for s in BENIGN}}
SUBTYPES = MEASUREMENT + PHYSICAL + BENIGN
KIND = {**c.SUBTYPE_TO_KIND, "service_connection_fault": "service_connection_fault"}
PHASES = ("l1", "l2", "l3")


@dataclass
class Incident:
    incident_id: str
    subtype: str
    node: str
    start: str               # ISO local time, inclusive
    end: str                 # ISO, exclusive
    severity: float
    seed: int
    kind: str = ""
    family: str = ""
    channels: list[str] = field(default_factory=list)
    affected_nodes: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    clipped_from_min: int | None = None
    dropped: str | None = None


@dataclass
class Applied:
    frames: dict[str, pd.DataFrame]          # faulted measured view of every node it touched
    upstream: dict[str, pd.Series]           # faulted upstream meter channels


def _recompute(f: pd.DataFrame, rows) -> None:
    """Re-derive totals from the per-phase registers, as the meter's own computation does."""
    for q in ("p", "q", "s"):
        f.loc[rows, q] = f.loc[rows, [f"{q}_{ph}" for ph in PHASES]].sum(axis=1, min_count=1)
    f.loc[rows, "v"] = f.loc[rows, [f"v_{ph}" for ph in PHASES]].mean(axis=1)
    f.loc[rows, "i"] = f.loc[rows, [f"i_{ph}" for ph in PHASES]].sum(axis=1, min_count=1)
    with np.errstate(all="ignore"):
        f.loc[rows, "pf"] = (f.loc[rows, "p"].abs() / f.loc[rows, "s"].where(f.loc[rows, "s"] > 0)).clip(0, 1)


def _cols(q: str) -> list[str]:
    return [f"{q}_{ph}" for ph in PHASES]


class Generator:
    def __init__(self, data: FeederData, cfg: dict, *, grid: GridModel | None = None, truth: TruthData | None = None):
        self.data, self.cfg = data, cfg
        self.m = cfg["magnitudes"]
        self.grid = grid or GridModel(data.cfg["grid"]["simbench_code"], data.inventory)
        self.truth = truth or TruthData(data.cfg)
        self.step = timedelta(minutes=data.cfg["grid"]["step_minutes"])

    # ------------------------------------------------------------------ one incident
    def apply(self, inc: Incident, frames: dict[str, pd.DataFrame] | None = None,
              upstream: dict[str, pd.Series] | None = None) -> Applied:
        """Apply one incident on top of `frames`/`upstream` (default: the clean measured view)."""
        frames = dict(frames or {})
        upstream = dict(upstream or {})
        def get(n: str) -> pd.DataFrame:      # copy a node's clean frame once, then edit that copy
            if n not in frames:
                frames[n] = self.data.frame(n).copy()
            return frames[n]
        for ch in ("v", "p", "q"):
            if ch in self.data.boundary_channels:
                upstream.setdefault(ch, self.data.upstream(ch).copy())
        rng = np.random.default_rng(inc.seed)
        start, end = pd.Timestamp(inc.start), pd.Timestamp(inc.end)
        inc.kind, inc.family = KIND[inc.subtype], FAMILY[inc.subtype]
        sev = inc.severity
        if inc.family == "measurement":
            f = get(inc.node)
            rows = (f.index >= start) & (f.index < end)
            inc.channels = self._measurement(inc, f, rows, rng, sev)
            inc.affected_nodes = [inc.node]
        else:
            inc.channels = self._event(inc, frames, upstream, get, start, end, rng, sev)
        return Applied(frames, upstream)

    # ---- measurement problems: only the suspect meter's reports change
    def _measurement(self, inc, f, rows, rng, sev) -> list[str]:
        st, m = inc.subtype, self.m
        n = int(rows.sum())
        if st in ("bias", "drift", "noise", "scale"):
            choices = ["v", "i", "p"] if st != "scale" else ["i", "p"]
            q = inc.params.get("channel") or str(rng.choice(choices))
            sign = float(rng.choice([-1, 1]))
            for col in _cols(q):
                med = float(np.nanmedian(np.abs(f[col])))
                if st == "bias":
                    f.loc[rows, col] += sign * m["bias_frac"] * sev * med
                elif st == "drift":
                    f.loc[rows, col] += np.linspace(0, sign * m["drift_frac"] * sev * med, n)
                elif st == "noise":
                    f.loc[rows, col] += rng.normal(0, m["noise_frac"] * sev * med, n)
                else:
                    f.loc[rows, col] *= 1 + sign * m["scale_frac"] * sev
            _recompute(f, rows)
            inc.params.update(channel=q, sign=sign)
            return [q]
        if st in ("frozen", "dropout"):
            qs = ["p", "q", "s", "i"] if sev >= 0.5 else [str(rng.choice(["v", "p", "i"]))]
            if sev >= 0.9:
                qs = ["v", "i", "p", "q", "s", "pf"]
            first = np.argmax(rows)
            for q in qs:
                for col in _cols(q):
                    f.loc[rows, col] = f[col].iloc[first - 1] if st == "frozen" else np.nan
            _recompute(f, rows)
            if st == "dropout":
                for q in qs:
                    f.loc[rows, q] = np.nan
            inc.params.update(channels=qs)
            return qs
        if st in ("delay", "replay"):
            qs = ["i", "p", "q", "s"]
            if st == "delay":
                k = int(m["delay_steps"][sev])
            else:
                lo, hi = m["replay_days"]
                k = int(rng.integers(lo, hi + 1)) * int(timedelta(days=1) / self.step)
            idx = np.flatnonzero(rows)
            for q in qs:
                for col in _cols(q):
                    f.iloc[idx, f.columns.get_loc(col)] = f[col].to_numpy()[idx - k]
            _recompute(f, rows)
            inc.params.update(shift_steps=k)
            return qs
        if st == "falsified":
            mag = float(rng.choice([-1, 1])) * m["falsified_frac"] * sev
            g = 1 + mag * np.linspace(0, 1, n)
            for q in ("i", "p", "q", "s"):
                for col in _cols(q):
                    f.loc[rows, col] = f.loc[rows, col].to_numpy() * g
            _recompute(f, rows)
            inc.params.update(final_scale=1 + mag)
            return ["i", "p", "q", "s"]
        raise ValueError(st)

    # ---- real and benign events: the grid changes, the power flow is re-solved, every meter follows
    def _event(self, inc, frames, upstream, get, start, end, rng, sev) -> list[str]:
        st, m, nodes = inc.subtype, self.m, self.data.nodes
        f0 = self.data.frame(inc.node)
        steps = f0.index[(f0.index >= start) & (f0.index < end)]
        if st == "phase_imbalance":          # a house-internal redistribution: no feeder effect at 15-min balance
            f = get(inc.node)
            rows = (f.index >= start) & (f.index < end)
            k = 0.4 * sev
            for q in ("p", "i", "q", "s"):
                f.loc[rows, f"{q}_l1"] *= 1 + k
                f.loc[rows, f"{q}_l3"] *= 1 - k
            _recompute(f, rows)
            inc.affected_nodes, inc.params["shift"] = [inc.node], k
            return ["p_l1", "p_l3", "i_l1", "i_l3"]
        if st == "service_connection_fault":  # a voltage drop on the house's own service cable
            f = get(inc.node)
            rows = (f.index >= start) & (f.index < end)
            d = m["service_drop_frac"] * sev
            for ph in PHASES:
                f.loc[rows, f"v_{ph}"] *= 1 - d
                f.loc[rows, f"i_{ph}"] /= 1 - d      # constant-power appliances draw more current
            _recompute(f, rows)
            inc.affected_nodes, inc.params["drop"] = [inc.node], d
            return ["v", "i"]

        # grid change per subtype
        factor = None
        ext, open_lines, pv_scale = None, (), None
        if st == "voltage_sag":
            ext = self.grid.base_ext_vm * (1 - m["sag_depth"] * sev)
        elif st == "outage":
            line = int(rng.choice(self.grid.lines_downstream(inc.node)))
            open_lines = (line,)
            inc.params["open_line"] = line
        elif st in ("demand_step", "benign_new_load"):
            frac = m["demand_step_frac"] if st == "demand_step" else m["benign_load_frac"]
            up = True if st == "benign_new_load" else bool(rng.integers(2))
            factor = np.full(len(steps), 1 + frac * sev if up else max(1 - frac * sev, 0.2))
        elif st == "duty_cycle":
            period = int(rng.integers(2, 5))
            on = (np.arange(len(steps)) % period) < max(1, period // 2)
            factor = 1 + m["demand_step_frac"] * sev * on
        elif st == "benign_pv_ramp":
            depth = min(m["pv_ramp_depth"] * sev, 0.8)
            pv_scale = 1 - depth * np.sin(np.pi * (np.arange(len(steps)) + 0.5) / len(steps))
        inc.params.update(ext_vm_pu=ext, factor=None if factor is None else [round(float(x), 4) for x in factor])

        touched: set[str] = set()
        residual = None
        for k, ts in enumerate(steps):
            p, q, pv = self.truth.loads_at(ts, nodes)
            base = self.grid.solve(p, q, pv)
            p2, q2, pv2 = dict(p), dict(q), dict(pv)
            if factor is not None:
                p2[inc.node] *= factor[k]
                q2[inc.node] *= factor[k]
            if pv_scale is not None:
                pv2 = {h: w * pv_scale[k] for h, w in pv.items()}
            ev = self.grid.solve(p2, q2, pv2, ext_vm_pu=ext, open_lines=open_lines)
            if not (base.converged and ev.converged):
                inc.dropped = "power flow did not converge"     # a system condition, never a label
                return []
            for h in nodes:
                f = get(h)
                if not ev.energised.get(h, True):          # disconnected: the meter sees the residual voltage only
                    a, b = m["outage_residual"]
                    residual = a - b * sev
                    for ph in PHASES:
                        f.loc[ts, f"v_{ph}"] *= residual
                        for qq in ("i", "p", "q", "s"):
                            f.loc[ts, f"{qq}_{ph}"] *= residual * residual
                    _recompute(f, f.index == ts)
                    touched.add(h)
                    continue
                ratio = ev.vm_pu[h] / base.vm_pu[h] if base.vm_pu[h] else 1.0
                own = 1.0
                if h == inc.node and factor is not None:
                    own = factor[k]
                pv_delta = 0.0
                if pv_scale is not None and pv.get(h, 0) > 0:
                    pv_delta = pv[h] - pv2[h]                # less PV: more net consumption at this meter
                    f.loc[ts, "pv"] = f.loc[ts, "pv"] * pv_scale[k]
                for ph in PHASES:
                    f.loc[ts, f"v_{ph}"] *= ratio
                    f.loc[ts, f"p_{ph}"] = f.loc[ts, f"p_{ph}"] * own + pv_delta / 3
                    f.loc[ts, f"q_{ph}"] *= own
                    s_new = float(np.hypot(f.loc[ts, f"p_{ph}"], f.loc[ts, f"q_{ph}"]))
                    f.loc[ts, f"s_{ph}"] = s_new
                    f.loc[ts, f"i_{ph}"] = s_new / f.loc[ts, f"v_{ph}"] if f.loc[ts, f"v_{ph}"] > 0 else np.nan
                _recompute(f, f.index == ts)
                if abs(ratio - 1) > 1e-6 or own != 1.0 or pv_delta:
                    touched.add(h)
            upstream["v"].loc[ts] *= ev.trafo_vm_pu / base.trafo_vm_pu if base.trafo_vm_pu else 1.0
            upstream["p"].loc[ts] += ev.trafo_p_w - base.trafo_p_w
            upstream["q"].loc[ts] += ev.trafo_q_var - base.trafo_q_var
        if residual is not None:
            inc.params["residual"] = residual
        inc.affected_nodes = sorted(touched) or [inc.node]
        return {"voltage_sag": ["v", "i"], "outage": ["v", "i", "p", "q", "s"]}.get(st, ["p", "i", "q", "s"])

    # ------------------------------------------------------------------ placement
    def plan(self, seed: int, *, start: pd.Timestamp, end: pd.Timestamp, n: int | None = None,
             subtypes=None, nodes=None) -> list[Incident]:
        """Non-overlapping incidents (one at a time on the feeder, so events of one never hide another)."""
        rng = np.random.default_rng(seed)
        cfg = self.cfg
        subs = list(subtypes or SUBTYPES)
        fams = {s: FAMILY[s] for s in subs}
        w = np.array([cfg["family_weights"][fams[s]] / sum(1 for x in subs if fams[x] == fams[s]) for s in subs])
        w /= w.sum()
        index = self.data.frame(self.data.nodes[0]).index
        index = index[(index >= start + timedelta(days=cfg["history_days"])) & (index < end)]
        if n is None:
            n = int(round(cfg["rate_per_day"] * len(index) * self.step / timedelta(days=1)))
        occupied = np.zeros(len(index), bool)
        out = []
        for i in range(n):
            for _ in range(200):
                sub = str(rng.choice(subs, p=w))
                lo, hi = cfg["durations_min"][sub]
                minutes = int(rng.integers(lo, hi + 1))
                steps = max(cfg["min_steps"], int(np.ceil(minutes / (self.step.total_seconds() / 60))))
                a = int(rng.integers(0, len(index) - steps - cfg["guard_steps"]))
                b = a + steps
                if occupied[max(0, a - cfg["guard_steps"]):b + cfg["guard_steps"]].any():
                    continue
                occupied[a:b] = True
                node = str(rng.choice(nodes or self.data.nodes))
                sev = float(rng.choice(cfg["severities"]))
                out.append(Incident(
                    incident_id=f"X{seed:03d}-{i:04d}", subtype=sub, node=node, start=index[a].isoformat(),
                    end=(index[b - 1] + self.step).isoformat(), severity=sev, seed=int(rng.integers(2**31)),
                    clipped_from_min=minutes if steps * self.step.total_seconds() / 60 != minutes else None))
                break
        return sorted(out, key=lambda x: x.start)

    def generate(self, incidents: list[Incident]) -> tuple[Applied, list[Incident]]:
        frames: dict[str, pd.DataFrame] = {}
        upstream: dict[str, pd.Series] = {}
        kept = []
        for inc in incidents:
            applied = self.apply(inc, frames, upstream)
            frames, upstream = applied.frames, applied.upstream
            kept.append(inc)
        return Applied(frames, upstream), kept


# ---------------------------------------------------------------------- scenario sets on disk
def write_set(out_dir: Path, applied: Applied, incidents: list[Incident], meta: dict) -> dict:
    """measured/ (what services may read) and labels/ (benchmark scorer only) are separate trees."""
    out_dir = Path(out_dir)
    (out_dir / "measured").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    for node, f in applied.frames.items():
        f.to_parquet(out_dir / "measured" / f"{node}.parquet")
    pd.DataFrame(applied.upstream).to_parquet(out_dir / "measured" / "upstream.parquet")
    with open(out_dir / "labels" / "labels.jsonl", "w", encoding="utf-8") as fh:
        for inc in incidents:
            fh.write(json.dumps(asdict(inc), default=str) + "\n")
    digest = hashlib.sha256()
    for p in sorted((out_dir / "measured").glob("*.parquet")):
        digest.update(p.read_bytes())
    manifest = {**meta, "measured_sha256": "sha256:" + digest.hexdigest(), "incidents": len(incidents),
                "dropped": sum(1 for i in incidents if i.dropped)}
    (out_dir / "measured" / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def read_labels(set_dir: Path) -> list[Incident]:
    """SCORER ONLY."""
    with open(Path(set_dir) / "labels" / "labels.jsonl", encoding="utf-8") as fh:
        return [Incident(**json.loads(line)) for line in fh if line.strip()]
