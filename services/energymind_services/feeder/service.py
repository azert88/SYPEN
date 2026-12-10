"""Feeder, grid and check service (stand-in for teammates C and D). Answers the contract messages from the measured
view of the published dataset (or a mounted scenario set), with thresholds learned on clean data.
"""
from __future__ import annotations

import hashlib
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import energymind_contracts as c
from energymind_physics import load_law_params
from energymind_physics.engine import evaluate as evaluate_laws
from energymind_physics.http_source import HttpSeriesSource

from ..common import KV
from ..data.feeder_data import FeederData
from ..data.timeline import ReplayTimeline
from ..data.windows import WindowStore
from .context_levels import ContextLevels
from .store_view import ContextTopology, StoreData, step_minutes_of
from ..lawdata.adapters import DatasetSeriesSource, SimbenchContextSource
from ..lawdata.calibrate import load_tolerances
from ..settings import calibration_dir, load_yaml
from .calibrate import build_topology
from .checks import NO_CALENDAR, STATS, Ctx, run_check
from .topology import Topology

NORMAL_OUTCOMES = {"neighbours_normal", "upstream_normal", "balance_ok", "pv_not_shared", "within_known_pattern",
                   "phase_balanced", "not_frozen", "no_replay", "noise_normal", "meters_agree",
                   "no_planned_maintenance"}
LOCAL_CHECKS = ("load_context", "phase_balance", "frozen_run", "replay_match", "noise_level", "check_meter_agreement",
                "maintenance_window")


# What each check READS (feeder/checks.py), so store mode fetches only that: the meters beyond the node's own, and the
# parameter that sets how far back the node's history goes (absent = the baseline only).
CHECK_READS = {
    "neighbour_voltage_consistency": {"meters": ("neighbours",)},
    "neighbour_pv_consistency": {"meters": ("pv_neighbours",), "history": "pv_typical_days"},
    "upstream_voltage_consistency": {"meters": ("boundary",)},
    "feeder_power_balance": {"meters": ("zone", "boundary")},
    "load_context": {"history": "history_days"},
    "replay_match": {"history": "history_days"},
}


def _meters_read(check: str, ctx: c.NodeContext) -> set[str]:
    own = {m.meter_id for m in ctx.meters if m.location.asset_id == ctx.asset.asset_id}
    by_asset = {m.location.asset_id: m.meter_id for m in ctx.meters if m.location.asset_id}
    out = set(own)
    for kind in CHECK_READS.get(check, {}).get("meters", ()):
        if kind == "neighbours":
            out |= {n.meter_id for n in ctx.neighbours if n.meter_id}
        elif kind == "pv_neighbours":
            out |= {n.meter_id for n in ctx.neighbours if n.meter_id and n.has_pv}
        elif kind == "boundary" and ctx.boundary:
            out.add(ctx.boundary.meter_id)
        elif kind == "zone" and ctx.boundary:
            out |= {by_asset[a] for a in ctx.boundary.zone_members if a in by_asset}
    return out


class ServiceError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _h(obj) -> str:
    return c.sha256_of(obj)


class FeederService:
    def __init__(self, clean: FeederData, calib: dict, state_dir: Path, *, topo: Topology | None = None,
                 timeline: ReplayTimeline | None = None):
        self.clean, self.data, self.calib = clean, clean, calib
        self.topo = topo or build_topology(clean)
        self.state_dir = Path(state_dir)
        self.kv = KV(self.state_dir / "feeder.db")
        self.windows = WindowStore(self.state_dir / "windows")
        self.upstream_enabled = clean.has_upstream
        self.mount_id = "clean"
        self.timeline = timeline or ReplayTimeline(
            data_t0=pd.Timestamp(clean.cfg["replay"]["anchor"]).to_pydatetime(),
            live_t0=datetime.now(timezone.utc).replace(microsecond=0))
        self.snapshot_id = "G-" + _h({"net": self.topo.code, "inv": clean.inventory.to_dict()})[7:17]
        self.snapshot_hash = _h({"snapshot": self.snapshot_id})
        # physical laws (contract 2.2.0): node context + measurements services, our law engine, learned tolerances
        self.ctx_source = SimbenchContextSource(clean, clean.cfg)
        self.law_params = load_law_params()
        self.law_tolerances = load_tolerances(calibration_dir(clean.cfg) / "laws.json")
        self.context_levels = ContextLevels(load_yaml("context_levels.yaml"))
        self.context_level = self.context_levels.default
        self.store_client = None        # tests inject an httpx client; production builds one per request

    # ------------------------------------------------------------------ store mode (batch 2, A2): any topology
    @property
    def store_mode(self) -> bool:
        """EMS_MEASUREMENTS_URL set = checks and laws read the measurement store named in the contract and the node
        context (EMS_NODE_CONTEXT_URL, else ours) instead of the SimBench files."""
        return bool(os.environ.get("EMS_MEASUREMENTS_URL"))

    def _http(self):
        """ONE pooled client for the store and the graph: building an httpx client per call reloads the certificate
        store each time (~0.6 s per call on Windows, measured 2026-11-11), which made every check take seconds."""
        if self.store_client is None:
            import httpx
            self.store_client = httpx.Client(timeout=self.law_params["store_timeout_s"])
        return self.store_client

    def _store_source(self, scope_token: str) -> HttpSeriesSource:
        return HttpSeriesSource(os.environ["EMS_MEASUREMENTS_URL"], scope_token=scope_token, client=self._http())

    def _context_for(self, asset_id: str, scope_token: str | None) -> c.NodeContext:
        url = os.environ.get("EMS_NODE_CONTEXT_URL")
        if not url:
            return self.node_context(asset_id)
        r = self._http().get(f"{url.rstrip('/')}/v1/nodes/{asset_id}/context", params={"scope_token": scope_token or ""})
        if r.status_code == 404:
            raise KeyError(asset_id)
        if r.status_code in (401, 403):            # the caller's token does not cover this asset: say so, as is
            raise ServiceError("UNAUTHORIZED_SCOPE", f"node context refused the token for {asset_id}")
        if r.status_code >= 400:
            raise ServiceError("DEPENDENCY_UNAVAILABLE", f"node context answered {r.status_code}")
        return c.NodeContext.model_validate(r.json())

    # ------------------------------------------------------------------ contract 2.2.0
    def node_context(self, asset_id: str) -> c.NodeContext:
        ctx = self.ctx_source.context(asset_id)          # KeyError for an unknown asset: never an invented context
        ctx = self.context_levels.apply(self.context_level, ctx)
        if ctx is None:                                   # benchmark level "absent": the graph has nothing
            raise KeyError(asset_id)
        return ctx.model_copy(update={"valid_from": self.timeline.to_live(ctx.valid_from) if ctx.valid_from else None})

    def _series_source(self) -> DatasetSeriesSource:
        return DatasetSeriesSource(self.data, self.clean.cfg, offset=self.timeline.offset, upstream=self.upstream_enabled)

    def measurements(self, query: c.MeasurementQuery) -> c.MeasurementBatch:
        return self._series_source().batch(query)

    def _law_series_source(self, *, scope_token: str):
        """The measurement store named in the contract when EMS_MEASUREMENTS_URL is set (the backbone's store, or our
        stand-in over HTTP); otherwise the local dataset (benchmark, offline studies)."""
        url = os.environ.get("EMS_MEASUREMENTS_URL")
        return self._store_source(scope_token) if url else self._series_source()

    def laws(self, req: c.LawRequest) -> c.LawReport:
        replay = 0.0 if self.store_mode else self.timeline.offset.total_seconds()      # a real store speaks live time
        return evaluate_laws(req, self._law_series_source(scope_token=req.scope_token), self.law_tolerances,
                             {**self.law_params, "replay_offset_s": replay})

    # ------------------------------------------------------------------ mounting (benchmark / test bench only)
    def mount(self, data: FeederData, *, mount_id: str, timeline: ReplayTimeline, upstream: bool = True,
              context_level: str | None = None) -> None:
        level = self.context_levels.check(context_level or self.context_levels.default)
        self.data, self.mount_id, self.timeline = data, mount_id, timeline
        self.upstream_enabled = upstream and self.clean.has_upstream      # a mount never invents a meter the source lacks
        self.context_level = level

    # ------------------------------------------------------------------ grid context and capabilities
    def grid_context(self, asset_id: str) -> c.GridContext:
        try:
            hc = self.topo.context(asset_id)
        except KeyError:
            raise ServiceError("NOT_FOUND", f"unknown asset {asset_id}") from None
        # a mounted scenario is its own world: its feeder id keeps its incidents apart from any other run's
        feeder = hc.feeder_id if self.mount_id == "clean" else f"{hc.feeder_id}.{self.mount_id}"
        return c.GridContext(
            asset_id=asset_id, asset_type="house", feeder_id=feeder, section_id=f"{feeder}:{hc.section_id}",
            transformer_id=hc.transformer_id, bus_id=hc.bus_id, phases=["L1", "L2", "L3"], meter_ids=[hc.meter_id],
            pv_kwp=hc.pv_kwp, equipment_class="smart-3ph",
            upstream=c.UpstreamRef(meter_id=hc.upstream_meter_id if self.upstream_enabled else None,
                                   transformer_id=hc.transformer_id),
            neighbours=[c.GridNeighbour(asset_id=n.asset_id, meter_id=n.meter_id, relation=n.relation,
                                        electrical_distance_ohm=n.electrical_distance_ohm, phase=n.phase,
                                        has_independent_meter=n.has_independent_meter, has_pv=n.has_pv,
                                        inferred=n.inferred) for n in hc.neighbours],
            topology_snapshot_id=self.snapshot_id if self.mount_id == "clean" else f"{self.snapshot_id}.{self.mount_id}",
            snapshot_hash=self.snapshot_hash,
            valid_from=self.timeline.to_live(pd.Timestamp(self.clean.frame(self.clean.nodes[0]).index[0]).to_pydatetime()))

    def capabilities(self, asset_id: str, scope_token: str | None = None) -> c.CheckCapabilities:
        if self.store_mode:
            ctx = self._context_for(asset_id, scope_token)
            bm = next((m for m in ctx.meters if ctx.boundary and m.meter_id == ctx.boundary.meter_id), None)
            upstream = bm is not None and any(ch.channel == "v" for ch in bm.channels)
            fully = bool(ctx.boundary and ctx.boundary.fully_metered)
            return self._capabilities(asset_id, ContextTopology(ctx).context(asset_id), upstream=upstream,
                                      every_house_metered=fully, snapshot=ctx.topology_snapshot_id)
        return self._capabilities(asset_id, self.topo.context(asset_id), upstream=self.upstream_enabled,
                                  every_house_metered=True, snapshot=self.snapshot_id)

    def _capabilities(self, asset_id: str, hc, *, upstream: bool, every_house_metered: bool,
                      snapshot: str | None) -> c.CheckCapabilities:
        meters = [n for n in hc.neighbours if n.has_independent_meter]
        pv = [n for n in meters if n.has_pv]
        need_n = int(self.calib["params"]["min_reporting_neighbours"])
        rows = []

        def add(cid, needs, missing):
            rows.append(c.CheckCapability(check_id=cid, runnable=not missing, needs=needs, missing=missing))

        add("neighbour_voltage_consistency", [f"{need_n} neighbour meters"],
            [] if len(meters) >= need_n else [f"{need_n} neighbour meters"])
        add("upstream_voltage_consistency", ["upstream meter"], [] if upstream else ["upstream meter"])
        add("feeder_power_balance", ["upstream meter", "every house metered"],
            [x for x, ok in (("upstream meter", upstream), ("every house metered", every_house_metered)) if not ok])
        add("neighbour_pv_consistency", [f"{need_n} PV neighbours", "daylight (checked at run time)"],
            [] if len(pv) >= need_n else [f"{need_n} PV neighbours"])
        for cid in LOCAL_CHECKS:
            if cid == "check_meter_agreement":          # v4: only where the house has a second, check meter
                has = not self.store_mode and "meter2" in self.data.frame(asset_id).columns
                add(cid, ["a second meter at the house"], [] if has else ["a second meter at the house"])
                continue
            if cid == "maintenance_window":             # only where the site keeps a planned-work calendar
                has = not self.store_mode and self.data.calendar is not None
                add(cid, ["a planned-maintenance calendar"], [] if has else ["a planned-maintenance calendar"])
                continue
            add(cid, ["the house's own three-phase meter"], [])
        return c.CheckCapabilities(asset_id=asset_id, topology_snapshot_id=snapshot,
                                   calibration_version=self.calib["version"], checks=rows)

    def asset_context(self, asset_id: str, scope_token: str | None = None) -> c.AssetContext:
        g = self.grid_context(asset_id)
        caps = self.capabilities(asset_id, scope_token=scope_token)
        return c.AssetContext(
            asset_id=asset_id, asset_type="house", feeder_id=g.feeder_id, phase=None, meter_class=g.equipment_class,
            upstream_meter_id=g.upstream.meter_id,
            neighbours=[c.Neighbour(asset_id=n.asset_id, relation=n.relation, phase=n.phase,
                                    has_independent_meter=n.has_independent_meter, inferred=n.inferred)
                        for n in g.neighbours],
            topology_snapshot_id=g.topology_snapshot_id,
            supported_checks=[x.check_id for x in caps.checks if x.runnable])

    # ------------------------------------------------------------------ windows
    def commit_window(self, node: str, start_live: datetime, end_live: datetime) -> c.WindowManifest:
        s, e = self.timeline.to_data(start_live), self.timeline.to_data(end_live)
        m = self.windows.commit(self.data, node, s, e)
        self.kv.put("window_span", m.window_id, {"node": node, "start": start_live.isoformat(), "end": end_live.isoformat(),
                                                 "content_hash": m.content_hash})
        return c.WindowManifest(window_id=m.window_id, node_id=node, start=start_live, end=end_live, rows=m.rows,
                                channels=m.channels, content_hash=m.content_hash, dataset=m.dataset)

    def _span(self, req: c.CheckRequest) -> tuple[pd.Timestamp, pd.Timestamp, str | None]:
        known = self.kv.get("window_span", req.window_id)
        if known:
            s, e = datetime.fromisoformat(known["start"]), datetime.fromisoformat(known["end"])
            wh = known["content_hash"]
        elif "start" in req.parameters and "end" in req.parameters:
            s, e = datetime.fromisoformat(str(req.parameters["start"])), datetime.fromisoformat(str(req.parameters["end"]))
            wh = None
        else:
            raise ServiceError("MALFORMED_INPUT", f"unknown window {req.window_id} and no start/end parameters")
        tz = self.clean.cfg["grid"]["timezone"]
        if self.store_mode:          # the store speaks live time: no replay mapping
            return pd.Timestamp(s).tz_convert(tz), pd.Timestamp(e).tz_convert(tz), wh
        return (pd.Timestamp(self.timeline.to_data(s)).tz_convert(tz), pd.Timestamp(self.timeline.to_data(e)).tz_convert(tz),
                wh)

    # ------------------------------------------------------------------ checks and evidence
    def run(self, req: c.CheckRequest) -> c.CheckResult:
        if req.check_id not in STATS:
            raise ServiceError("MALFORMED_INPUT", f"unknown check {req.check_id}")
        return c.CheckResult.model_validate(self.kv.once("checks", req.idempotency_key, lambda: self._run(req)))

    def _run(self, req: c.CheckRequest) -> dict:
        t0 = time.perf_counter()
        start, end, window_hash = self._span(req)
        node = req.target_asset_id
        try:
            caps = {x.check_id: x for x in self.capabilities(node, scope_token=req.scope_token).checks}
        except KeyError:
            raise ServiceError("NOT_FOUND", f"unknown asset {node}") from None
        if not self.store_mode and node not in self.data.nodes:
            raise ServiceError("NOT_FOUND", f"unknown asset {node}")
        if not caps[req.check_id].runnable:
            o = None
            calendar = req.check_id == "maintenance_window"
            check = c.PhysicsCheckV1(check_id=req.check_id, supported=False,
                                     note=NO_CALENDAR if calendar else
                                     "instrumentation missing: " + ", ".join(caps[req.check_id].missing))
            outcome, lineage = "unsupported", [f"calendar:{node}" if calendar else f"meter:{node}"]
        else:
            data, topo = self.data, self.topo
            if self.store_mode:
                nctx = self._context_for(node, req.scope_token)
                p, step = self.calib["params"], timedelta(minutes=self.clean.cfg["grid"]["step_minutes"])
                step_min = step_minutes_of(nctx) or step.total_seconds() / 60
                step = timedelta(minutes=step_min)
                base = max(int(p["baseline_steps"]), int((end - start) / step)) * step + (end - start)
                reads = CHECK_READS.get(req.check_id, {})
                own_back = timedelta(days=int(p[reads["history"]])) + base if "history" in reads else base
                data = StoreData(self._store_source(req.scope_token), nctx, start=start, end=end, step_minutes=step_min,
                                 history=own_back, others=base,
                                 pv_neighbours=(timedelta(days=int(p["pv_typical_days"])) + base
                                                if "pv_neighbours" in reads.get("meters", ()) else None),
                                 tz=self.clean.cfg["grid"]["timezone"], meters=_meters_read(req.check_id, nctx))
                topo = ContextTopology(nctx)
            ctx = Ctx(data, topo, node, start, end, [str(x) for x in [req.parameters.get("channel", "v")]])
            o = run_check(req.check_id, ctx, self.calib)
            check = c.PhysicsCheckV1(
                check_id=req.check_id, supported=o.supported,
                passed=(o.outcome in NORMAL_OUTCOMES) if o.supported else None,
                observed=None if o.observed is None or not np.isfinite(o.observed) else round(float(o.observed), 4),
                expected_lo=o.expected_lo, expected_hi=o.expected_hi,
                normalized_residual=None if o.normalized_residual is None or not np.isfinite(o.normalized_residual)
                else round(float(o.normalized_residual), 4), note=o.note[:300])
            outcome, lineage = o.outcome, o.lineage
        eid = "E-" + hashlib.sha256(req.idempotency_key.encode()).hexdigest()[:12]
        lineage = sorted(set(lineage) | {f"window:{req.window_id}"})
        result = c.CheckResult(request_check_id=req.check_id, evidence_id=eid, check=check, outcome=outcome,
                               source_lineage=lineage, duration_ms=int((time.perf_counter() - t0) * 1000))
        record = c.EvidenceRecord(
            evidence_id=eid, kind="feeder_check" if any(t.startswith("meter:") and t != f"meter:{node}" for t in lineage)
            else "physics_check", produced_by=f"{req.check_id}:{self.calib['version'][7:19]}",
            source_lineage=lineage, window_id=req.window_id,
            content_hash=_h({"result": result.model_dump(mode="json"), "window": window_hash, "mount": self.mount_id}),
            created_at=datetime.now(timezone.utc),
            summary={k: v for k, v in {"outcome": outcome, "observed": check.observed}.items() if v is not None})
        self.kv.put("evidence", eid, record.model_dump(mode="json"))
        return result.model_dump(mode="json")

    def evidence(self, ids: list[str]) -> list[c.EvidenceRecord]:
        out = []
        for eid in ids:
            rec = self.kv.get("evidence", eid)
            if rec is None:
                raise ServiceError("NOT_FOUND", f"unknown evidence {eid}")
            out.append(c.EvidenceRecord.model_validate(rec))
        return out

    def register_evidence(self, record: c.EvidenceRecord) -> None:
        """Detector-produced evidence (model runs) is declared here so the agent can read it back."""
        self.kv.put("evidence", record.evidence_id, record.model_dump(mode="json"))

    # ------------------------------------------------------------------ estimates (report Table 15)
    def estimate(self, req: c.EstimateRequest) -> c.EstimateResult:
        return c.EstimateResult.model_validate(self.kv.once("estimates", req.idempotency_key, lambda: self._estimate(req)))

    def _estimate(self, req: c.EstimateRequest) -> dict:
        tz = self.clean.cfg["grid"]["timezone"]
        node, ch = req.asset_id, req.channel
        data, topo, to_live = self.data, self.topo, self.timeline.to_live
        if self.store_mode:          # any topology: the store and the node context, in live time
            s, e = pd.Timestamp(req.start).tz_convert(tz), pd.Timestamp(req.end).tz_convert(tz)
            nctx = self._context_for(node, req.scope_token)
            step = timedelta(minutes=step_minutes_of(nctx) or self.clean.cfg["grid"]["step_minutes"])
            data = StoreData(self._store_source(req.scope_token), nctx, start=s, end=e,
                             step_minutes=step.total_seconds() / 60, others=e - s + step,
                             history=timedelta(days=int(self.calib["params"]["history_days"])) + (e - s) + step, tz=tz)
            topo, to_live = ContextTopology(nctx), (lambda t: t)
        else:
            s = pd.Timestamp(self.timeline.to_data(req.start)).tz_convert(tz)
            e = pd.Timestamp(self.timeline.to_data(req.end)).tz_convert(tz)
        idx = data.window(node, s, e).index
        if len(idx) == 0:
            raise ServiceError("INCOMPATIBLE_INPUT", "no samples in the requested window")
        base = ch.split("_")[0]
        if base == "v":
            nbs = [n.asset_id for n in topo.context(node).neighbours][:4]
            mat = np.array([data.window(n, s, e)[ch].to_numpy(float) for n in nbs])
            vals = np.nanmedian(mat, axis=0)
            unc = float(np.nanmedian(np.nanstd(mat, axis=0)))
            method, lineage = "neighbour_median", [f"meter:{n}" for n in nbs]
        else:
            f = data.frame(node)[ch]
            days = int(self.calib["params"]["history_days"])
            vals, spreads = [], []
            for t in idx:
                past = [f.get(t - timedelta(days=d)) for d in range(1, days + 1)]
                past = np.array([x for x in past if x is not None and np.isfinite(x)])
                vals.append(float(np.median(past)) if len(past) else np.nan)
                spreads.append(float(np.std(past)) if len(past) else np.nan)
            vals, unc = np.array(vals), float(np.nanmedian(spreads)) if spreads else None
            method, lineage = "own_profile", [f"meter:{node}"]
        if np.isnan(vals).all():
            raise ServiceError("INCOMPATIBLE_INPUT", "not enough data to estimate")
        eid = "E-" + hashlib.sha256(("est:" + req.idempotency_key).encode()).hexdigest()[:12]
        res = c.EstimateResult(
            evidence_id=eid, asset_id=node, channel=f"estimate:{ch}", method=method,
            values=[None if not np.isfinite(v) else round(float(v), 4) for v in vals],
            timestamps=[to_live(t.to_pydatetime()) for t in idx],
            uncertainty=None if unc is None or not np.isfinite(unc) else round(unc, 4), source_lineage=lineage,
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1))
        return res.model_dump(mode="json")
