"""Measured series for the charts, read from the measurement store the agent already uses (ports.measurements, the
contract's MeasurementQuery). Nothing is invented: a channel the store does not hold is null, with the reason in
`missing`. The window ends at the live replay clock (the stream's position), else at the wall clock."""
from __future__ import annotations

from datetime import datetime, timedelta

import httpx
from fastapi import HTTPException

import energymind_contracts as c


def window_end(settings, clock) -> tuple[datetime, str]:
    """(end, where it came from): the replay service's position when it runs and has one, else the clock."""
    if settings.replay_url and settings.replay_admin_key is not None:
        try:
            r = httpx.get(settings.replay_url.rstrip("/") + "/v1/replay", timeout=settings.http_timeout_s,
                          headers={"X-API-Key": settings.replay_admin_key.get_secret_value()})
            pos = r.json().get("position") if r.is_success else None
            if pos:
                return datetime.fromisoformat(pos), "replay position"
        except (httpx.TransportError, ValueError):
            pass
    return clock.now(), "clock"


def store_offset(settings) -> timedelta:
    """live time - dataset time of the measurement store (the feeder maps its dataset anchor to its own start; it
    reports the shift on /readyz). The replay position is dataset time, the store answers in live time."""
    url = settings.feeder_url
    if not url:
        return timedelta(0)
    try:
        r = httpx.get(url.rstrip("/") + "/readyz", timeout=settings.http_timeout_s)
        return timedelta(seconds=float(r.json().get("replay_offset_s") or 0)) if r.is_success else timedelta(0)
    except (httpx.TransportError, ValueError):
        return timedelta(0)


def hours_of(hours: int | None, scfg: dict) -> int:
    return max(1, min(hours or scfg["hours_default"], scfg["hours_max"]))


def fetch(ports, scope, settings, clock, scfg, live, meter: str, node: str, channels: list[str], hours: int):
    """(MeasurementBatch, start, end, end_source, shift) for one meter over the window ending at the replay clock.
    On the replay clock the store is asked in live time and `shift` brings its timestamps back to dataset time."""
    port = getattr(ports, "measurements", None)
    if port is None:
        raise HTTPException(503, "no measurement store configured (EM_FEEDER_URL)")
    end, src = window_end(settings, clock)
    start = end - timedelta(hours=hours)
    shift = store_offset(settings) if src == "replay position" else timedelta(0)
    token = scope.issue("platform-series", 1, [node], None, ttl_s=live["scope_ttl_s"]) if scope else ""
    try:
        batch = port.measurements(c.MeasurementQuery(meter_ids=[meter], channels=channels, start=start + shift, end=end + shift,
                                                     scope_token=token))
    except Exception as exc:  # noqa: BLE001 - the store's own words, not a stack trace
        raise HTTPException(503, f"measurement store unavailable ({type(exc).__name__}: "
                                 f"{str(getattr(exc, 'message', exc))[:160]})") from None
    return batch, start, end, src, shift


class Grid:
    """The series of one batch on one time axis (the union of their timestamps); a missing value stays None."""

    def __init__(self, batch: c.MeasurementBatch, shift: timedelta = timedelta(0)):
        self.by = {(s.channel, s.phase): {t - shift: v for t, v in zip(s.timestamps, s.values)} for s in batch.series}
        self.unit = {(s.channel, s.phase): s.unit for s in batch.series}
        self.cadence_s = next((s.cadence_s for s in batch.series if s.cadence_s), None)
        self.axis = sorted({t for d in self.by.values() for t in d})
        self.unavailable = list(batch.unavailable)

    def has(self, channel: str, phase: str) -> bool:
        return (channel, phase) in self.by

    def col(self, channel: str, phase: str, factor: float = 1.0) -> list[float | None] | None:
        d = self.by.get((channel, phase))
        return None if d is None else [None if d.get(t) is None else d[t] * factor for t in self.axis]

    def why(self, channel: str, node: str) -> str:
        hit = next((u for u in self.unavailable if u.split("/", 1)[-1].startswith(channel)), None)
        return hit or f"the measurement store holds no '{channel}' channel for {node}"


def house_payload(grid: Grid, house: str, scfg: dict, window: dict) -> dict:
    ch, k, phases = scfg["house_channels"], scfg["w_to_kw"], scfg["phases"]
    missing: dict = {}

    def power(name: str):
        col = grid.col(ch[name], "total", k) if grid.unit.get((ch[name], "total")) == "W" else None
        if col is None:
            missing[name] = grid.why(ch[name], house)
        return col

    main, check = power("main"), power("check")
    pv = power("pv")
    per_phase_v = {ph: grid.col(ch["voltage"], ph) for ph in phases}
    per_phase_v = per_phase_v if all(v is not None for v in per_phase_v.values()) else None
    volts = grid.col(ch["voltage"], "total")
    if volts is None and per_phase_v:
        volts = [sum(x) / len(x) if all(y is not None for y in x) else None for x in zip(*per_phase_v.values())]
    if volts is None:
        missing["voltage"] = grid.why(ch["voltage"], house)
    ph_kw = {ph: grid.col(ch["main"], ph, k) for ph in phases}
    ph_kw = ph_kw if all(v is not None for v in ph_kw.values()) else None
    if ph_kw is None:
        missing["phases"] = "the meter does not report power per phase"
    soc = grid.col(ch["soc"], "total")
    return {"house": house, "t": [t.isoformat() for t in grid.axis], "main_kw": main, "check_kw": check,
            "voltage_v": volts, "phases": ph_kw, "phase_voltage_v": per_phase_v, "pv_kw": pv, "battery_soc": soc,
            "band": scfg["voltage_band_v"], "cadence_s": grid.cadence_s, "window": window, "missing": missing}


def house_series(ports, scope, settings, clock, pcfg: dict, house: str, hours: int | None) -> dict:
    scfg = pcfg["series"]
    h = hours_of(hours, scfg)
    channels = sorted(set(scfg["house_channels"].values()))
    batch, start, end, src, shift = fetch(ports, scope, settings, clock, scfg, pcfg["live"], f"meter:{house}", house,
                                          channels, h)
    return house_payload(Grid(batch, shift), house, scfg,
                         {"start": start.isoformat(), "end": end.isoformat(), "end_source": src, "hours": h})


def transformer_series(ports, scope, settings, clock, pcfg: dict, probe: str, hours: int | None) -> dict:
    """The boundary (transformer) meter named by the node context of any house of the feeder."""
    scfg = pcfg["series"]
    nc = getattr(ports, "node_context", None)
    if nc is None:
        raise HTTPException(503, "no node context configured (EM_NODE_CONTEXT_URL): the transformer meter is unknown")
    token = scope.issue("platform-series", 1, [probe], None, ttl_s=pcfg["live"]["scope_ttl_s"]) if scope else ""
    try:
        d = nc.get_node_context(probe, token) or {}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"node context unavailable ({type(exc).__name__})") from None
    meter = (d.get("boundary") or {}).get("meter_id")
    if not meter:
        raise HTTPException(503, "the node context names no boundary (transformer) meter")
    bm = next((m for m in d.get("meters", []) if m.get("meter_id") == meter), None) or {}
    trafos = [b for b in (d.get("zone") or {}).get("branches", []) if b.get("type") == "trafo" and b.get("sn_kva")]
    on = next((b for b in trafos if b["branch_id"] == (bm.get("location") or {}).get("branch_id")), None)
    rating = (on or (trafos[0] if trafos else None) or {}).get("sn_kva")
    ch = scfg["boundary_channels"]
    h = hours_of(hours, scfg)
    batch, start, end, src, shift = fetch(ports, scope, settings, clock, scfg, pcfg["live"], meter, probe,
                                          sorted(set(ch.values())), h)
    g = Grid(batch, shift)
    missing = {}
    loading = g.col(ch["loading"], "total", scfg["loading_fraction_to_pct"])
    volts = g.col(ch["voltage"], "total")
    for name, col in (("loading", loading), ("voltage", volts)):
        if col is None:
            missing[name] = g.why(ch[name], meter)
    if rating is None:
        missing["rating"] = "the node context states no rating (sn_kva) for the transformer"
    return {"meter": meter, "t": [t.isoformat() for t in g.axis], "loading_pct": loading, "voltage_v": volts,
            "rating_kva": rating, "band": scfg["voltage_band_v"], "cadence_s": g.cadence_s,
            "window": {"start": start.isoformat(), "end": end.isoformat(), "end_source": src, "hours": h},
            "missing": missing}
