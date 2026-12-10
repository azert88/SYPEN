"""Physics sandbox: does a hypothesised grid event explain what the OTHER meters saw? (report 8.2 "simulate a bounded
hypothesis"). Real pandapower runs from the MEASURED loads (never the ground truth); one bounded parameter is fitted on
half of the observations and judged on the other half. A non-converged run proves nothing and says so.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import energymind_contracts as c

from ..benchmark.grid import GridModel
from ..settings import load_yaml


class SimulationRefused(ValueError):
    pass


_GRID: dict[str, GridModel] = {}


def _grid(service) -> GridModel:
    code = service.clean.cfg["grid"]["simbench_code"]
    if code not in _GRID:
        _GRID[code] = GridModel(code, service.clean.inventory)
    return _GRID[code]


def _rel(w: pd.Series, b: pd.Series) -> float | None:
    w, b = w.dropna(), b.dropna()
    if len(w) == 0 or len(b) == 0 or float(b.median()) == 0:
        return None
    return (float(w.median()) - float(b.median())) / abs(float(b.median()))


def evaluate(service, req: c.SimulationRequest) -> c.SimulationResult:
    cfg = load_yaml("simulation_templates.yaml")
    tpl = cfg["templates"].get(req.template_id)
    if tpl is None:
        raise SimulationRefused(f"template {req.template_id!r} is not approved")
    if req.hypothesis != tpl["hypothesis"]:
        raise SimulationRefused(f"template {req.template_id} tests {tpl['hypothesis']}, not {req.hypothesis}")
    lo, hi = tpl["bounds"]
    fixed = req.bounded_parameters.get(tpl["parameter"])
    if fixed is not None and not lo <= fixed <= hi:
        raise SimulationRefused(f"{tpl['parameter']}={fixed} outside the approved bounds [{lo}, {hi}]")
    try:
        start = datetime.fromtimestamp(float(req.bounded_parameters["window_start_ts"]), tz=timezone.utc)
        end = datetime.fromtimestamp(float(req.bounded_parameters["window_end_ts"]), tz=timezone.utc)
    except KeyError:
        raise SimulationRefused("window_start_ts and window_end_ts are required") from None

    tz = service.clean.cfg["grid"]["timezone"]
    s = pd.Timestamp(service.timeline.to_data(start)).tz_convert(tz)
    e = pd.Timestamp(service.timeline.to_data(end)).tz_convert(tz)
    data, node = service.data, req.target_asset_id
    n_base = int(service.calib["params"]["baseline_steps"])
    step = pd.Timedelta(minutes=service.clean.cfg["grid"]["step_minutes"])
    bs, be = s - n_base * step, s
    grid = _grid(service)

    # observed relative voltage changes of every OTHER meter (+ upstream)
    obs: dict[str, float] = {}
    for h in data.nodes:
        if h == node:
            continue
        r = _rel(data.window(h, s, e)["v"], data.window(h, bs, be)["v"])
        if r is not None:
            obs[h] = r
    if "v" in data.boundary_channels:          # a source without a transformer voltage simply has one observation fewer
        up = data.upstream("v")
        r_up = _rel(up[(up.index >= s) & (up.index < e)], up[(up.index >= bs) & (up.index < be)])
        if r_up is not None:
            obs["upstream"] = r_up
    eid = "E-" + hashlib.sha256(f"sim:{req.template_id}:{node}:{start}:{end}".encode()).hexdigest()[:12]
    if len(obs) < cfg["fit"]["min_observations"]:
        return c.SimulationResult(evidence_id=eid, hypothesis=req.hypothesis, fit_residual=float("inf"),
                                  unexplained_observations=sorted(obs), solver_status="insufficient_observations")

    # loads from the MEASURED view, median over the window (representative operating point)
    p_load, q_load, pv = {}, {}, {}
    for h in data.nodes:
        w = data.window(h, s, e)
        pv[h] = float(np.nan_to_num(w["pv"].median())) if "pv" in w else 0.0
        p_load[h] = float(np.nan_to_num(w["p"].median())) + pv[h]
        q_load[h] = float(np.nan_to_num(w["q"].median()))
    base = grid.solve(p_load, q_load, pv)
    if not base.converged:
        return c.SimulationResult(evidence_id=eid, hypothesis=req.hypothesis, fit_residual=float("inf"),
                                  solver_status="not_converged")

    def predict(x: float) -> dict[str, float] | None:
        p2, pv2, ext = dict(p_load), dict(pv), None
        if req.template_id == "upstream_sag":
            ext = grid.base_ext_vm * (1 - x)
        elif req.template_id == "demand_step_at_node":
            p2[node] = p_load[node] + x * 1000
        elif req.template_id == "pv_ramp":
            pv2 = {h: w * (1 - x) for h, w in pv.items()}
            p2 = {h: p_load[h] for h in p_load}
        st = grid.solve(p2, q_load, pv2, ext_vm_pu=ext)
        if not st.converged:
            return None
        out = {h: st.vm_pu[h] / base.vm_pu[h] - 1 for h in data.nodes if h != node and base.vm_pu.get(h)}
        out["upstream"] = st.trafo_vm_pu / base.trafo_vm_pu - 1 if base.trafo_vm_pu else 0.0
        return out

    keys = sorted(obs)
    fit_keys, held = keys[0::2], keys[1::2]
    grid_x = [fixed] if fixed is not None else list(np.linspace(lo, hi, int(tpl["grid_points"])))
    best, best_x, best_pred = np.inf, None, None
    for x in grid_x:
        pred = predict(float(x))
        if pred is None:
            continue
        err = float(np.sqrt(np.mean([(pred[k] - obs[k]) ** 2 for k in fit_keys if k in pred])))
        if err < best:
            best, best_x, best_pred = err, float(x), pred
    if best_pred is None:
        return c.SimulationResult(evidence_id=eid, hypothesis=req.hypothesis, fit_residual=float("inf"),
                                  solver_status="not_converged")
    floor = cfg["fit"]["noise_floor_rel"]
    held_err = [abs(best_pred[k] - obs[k]) / max(abs(obs[k]), floor) for k in held if k in best_pred]
    tol = cfg["fit"]["explained_tolerance"]
    explained = [k for k in keys if k in best_pred and abs(best_pred[k] - obs[k]) <= tol * max(abs(obs[k]), floor)]
    return c.SimulationResult(
        evidence_id=eid, hypothesis=req.hypothesis, fit_residual=round(float(np.median(held_err)), 4) if held_err else float("inf"),
        explained_observations=[f"{k}:v" for k in explained],
        unexplained_observations=[f"{k}:v" for k in keys if k not in explained],
        solver_status=f"ok:{tpl['parameter']}={best_x:.4g}", sandbox=True)
