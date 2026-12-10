"""Integration smoke test (batch 2, B2): one asset and one window through EVERY service the agent depends on, in the
order an investigation uses them. One line per step, PASS or FAIL with the reason; exit code 1 if anything failed.

Run it on integration day after each teammate's conformance suite is green:

    .venv\\Scripts\\python scripts\\integration_smoke.py --asset H12 --start 2026-12-11T09:00:00+00:00 \\
        --end 2026-12-11T09:45:00+00:00

URLs and keys come from the same variables the agent uses (EM_NODE_CONTEXT_URL, EM_GRID_URL, EM_CASES_URL,
EM_PHYSICS_URL, EMS_MEASUREMENTS_URL or --measurements-url, EM_AGENT_URL, EM_DETECTOR_API_KEY, EM_OPS_API_KEY) and the
shared scope secret (EM_HMAC_SECRET): the token is minted exactly as the agent mints it, so a secret that differs between
teams fails the first step, visibly. The agent step posts one clearly labelled smoke verdict ("SMOKE-..." incident).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import httpx

import energymind_contracts as c
from energymind_contracts.law_catalog import law_requirements


class Smoke:
    def __init__(self, client: httpx.Client):
        self.http, self.rows, self.ok = client, [], True

    def step(self, name: str, fn):
        t0 = time.perf_counter()
        try:
            detail = fn() or ""
            self.rows.append(("PASS", name, detail, time.perf_counter() - t0))
            return True
        except Exception as exc:  # noqa: BLE001 - every failure is a line in the report, never a crash
            self.ok = False
            self.rows.append(("FAIL", name, f"{type(exc).__name__}: {exc}"[:300], time.perf_counter() - t0))
            return False

    def expect(self, r: httpx.Response, *ok: int):
        if r.status_code not in (ok or (200,)):
            raise RuntimeError(f"{r.request.method} {r.request.url.path} answered {r.status_code}: {r.text[:200]}")
        return r


def mint_token(secret: str, asset: str, ttl_s: int = 900) -> str:
    from energymind_agent.infra.clock import SystemClock
    from energymind_agent.coordination.scope import HmacScope
    return HmacScope(secret.encode(), SystemClock(), default_ttl_s=ttl_s).issue("SMOKE", 1, [asset], None)


def run(*, asset: str, start: datetime, end: datetime, urls: dict, keys: dict, token: str,
        client: httpx.Client | None = None, poll_s: float = 1.0, timeout_s: float = 240) -> Smoke:
    s = Smoke(client or httpx.Client(timeout=60))
    state: dict = {}

    def node_context():
        r = s.expect(s.http.get(f"{urls['node_context']}/v1/nodes/{asset}/context", params={"scope_token": token}))
        ctx = c.NodeContext.model_validate(r.json())
        state["ctx"] = ctx
        reqs = law_requirements(ctx)
        ok = sorted(k for k, (m, _) in reqs.items() if not m)
        return f"{len(ctx.meters)} meters, {len(ctx.neighbours)} neighbours, snapshot {ctx.topology_snapshot_id}; " \
               f"laws checkable: {', '.join(ok) or 'none'}"

    def measurements():
        meters = [m.meter_id for m in state["ctx"].meters][:20] if "ctx" in state else [f"meter:{asset}"]
        q = c.MeasurementQuery(meter_ids=meters, start=start, end=end, scope_token=token)
        r = s.expect(s.http.post(f"{urls['measurements']}/v1/measurements:query", json=q.model_dump(mode="json")))
        b = c.MeasurementBatch.model_validate(r.json())
        measured = sum(q_ == "measured" for ser in b.series for q_ in ser.quality)
        if not measured:
            raise RuntimeError(f"no measured value in the window ({len(b.unavailable)} unavailable)")
        return f"{len(b.series)} series, {measured} measured values, {len(b.unavailable)} unavailable"

    def grid_context():
        r = s.expect(s.http.get(f"{urls['grid']}/v1/grid/assets/{asset}", params={"scope_token": token}))
        g = c.GridContext.model_validate(r.json())
        return f"feeder {g.feeder_id}, {len(g.neighbours)} neighbours"

    def retrieval():
        q = c.CaseQuery(incident_id="SMOKE", incident_version=1, signature={"duration_bucket": 0.0},
                        scope_token=token, top_k=1)
        r = s.expect(s.http.post(f"{urls['cases']}/v1/retrieval/evidence", json=q.model_dump(mode="json")))
        cert = c.EvidenceCertificate.model_validate(r.json())
        return f"{len(cert.hits)} case(s)"

    def laws():
        if "ctx" not in state:
            raise RuntimeError("needs the node context (first step)")
        req = c.LawRequest(asset_id=asset, window_id="W-SMOKE", start=start, end=end, context=state["ctx"],
                           scope_token=token, idempotency_key=f"smoke-{start.isoformat()}")
        r = s.expect(s.http.post(f"{urls['physics']}/v1/laws/evaluate", json=req.model_dump(mode="json")))
        rep = c.LawReport.model_validate(r.json())
        by = {st: sorted(x.law_id for x in rep.results if x.status == st) for st in ("verified", "violated")}
        na = [x for x in rep.results if x.status == "not_applicable"]
        return f"verified {by['verified'] or '-'}, violated {by['violated'] or '-'}, {len(na)} not applicable"

    def agent():
        conf = 0.45
        verdict = c.VerdictV1(incident_id=f"SMOKE-{int(time.time())}", node_id=asset, start=start, end=end,
                              probs=[(1 - conf) / 2, conf, (1 - conf) / 2], label="unresolved", confidence=conf,
                              channels=["v"], model_version="integration-smoke", model_run_id="SMOKE",
                              hypotheses=["sensor_bias:v", "grid_voltage_event"])
        r = s.expect(s.http.post(f"{urls['agent']}/v1/verdicts", json={"verdict": verdict.model_dump(mode="json")},
                                 headers={"X-API-Key": keys["detector"]}), 202)
        inv = r.json()["investigation_id"]
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            res = s.expect(s.http.get(f"{urls['agent']}/v1/investigations/{inv}", headers={"X-API-Key": keys["ops"]})).json()
            if res.get("proposal") and res["state"] not in ("evidence_received", "investigating", "retrieving",
                                                            "proposing", "policy_evaluated"):
                p = res["proposal"]
                return (f"{inv}: {res['state']}, {p['status']}, actions "
                        f"{[a['action'] for a in p['proposed_actions']]}, missing {len(p['missing'])}")
            time.sleep(poll_s)
        raise TimeoutError(f"{inv}: no proposal within {timeout_s} s")

    for name, fn in (("node context (graph)", node_context), ("measurements (store)", measurements),
                     ("grid context (graph)", grid_context), ("case retrieval (RAG)", retrieval),
                     ("physical laws (ours)", laws), ("agent end to end", agent)):
        if urls.get(_url_key(name)) or name == "agent end to end" and urls.get("agent"):
            s.step(name, fn)
        else:
            s.rows.append(("SKIP", name, "no URL configured", 0.0))
    return s


def _url_key(step: str) -> str:
    return {"node context (graph)": "node_context", "measurements (store)": "measurements",
            "grid context (graph)": "grid", "case retrieval (RAG)": "cases", "physical laws (ours)": "physics",
            "agent end to end": "agent"}[step]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--asset", required=True)
    ap.add_argument("--start", required=True, help="ISO 8601 with timezone: a window with data")
    ap.add_argument("--end", required=True)
    ap.add_argument("--measurements-url", default=os.environ.get("EMS_MEASUREMENTS_URL"))
    ap.add_argument("--agent-url", default=os.environ.get("EM_AGENT_URL", "http://127.0.0.1:8000"))
    a = ap.parse_args()
    feeder = os.environ.get("EM_FEEDER_URL")
    urls = {"node_context": os.environ.get("EM_NODE_CONTEXT_URL") or os.environ.get("EM_GRID_URL") or feeder,
            "grid": os.environ.get("EM_GRID_URL") or feeder, "cases": os.environ.get("EM_CASES_URL"),
            "physics": os.environ.get("EM_PHYSICS_URL") or feeder, "measurements": a.measurements_url,
            "agent": a.agent_url}
    urls = {k: v.rstrip("/") if v else v for k, v in urls.items()}
    secret = os.environ.get("EM_HMAC_SECRET")
    if not secret:
        sys.exit("EM_HMAC_SECRET (the shared scope secret) is required to mint the smoke token")
    keys = {"detector": os.environ.get("EM_DETECTOR_API_KEY", ""), "ops": os.environ.get("EM_OPS_API_KEY", "")}
    s = run(asset=a.asset, start=datetime.fromisoformat(a.start), end=datetime.fromisoformat(a.end), urls=urls,
            keys=keys, token=mint_token(secret, a.asset))
    width = max(len(r[1]) for r in s.rows)
    for status, name, detail, secs in s.rows:
        print(f"{status:<4}  {name:<{width}}  {secs:5.1f} s  {detail}")
    print("\nINTEGRATION SMOKE:", "GREEN" if s.ok else "RED")
    sys.exit(0 if s.ok else 1)


if __name__ == "__main__":
    main()
