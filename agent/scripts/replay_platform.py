r"""Play a recorded live run back in the platform, for recording the demo video. Never linked from the live platform.

    .venv\Scripts\python agent\scripts\replay_platform.py [--state agent\data\stack\agent] [--speed 1] [--port 8200]

It copies the recorded run's folder (store, checkpoints, audit log) so the original is never touched, takes the
feeder drawing, the agent card and the integrations once from the live stack (--live-url, key from .stack.env) or
from what an earlier replay saved in the copy, and serves http://127.0.0.1:<port>/platform-classic. The replay starts when
the page opens; the footer names the recorded run and its date.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import httpx
import uvicorn

from energymind_agent.service.replay_app import create_replay_app

AGENT = Path(__file__).resolve().parents[1]
ROOT = AGENT.parent


def stack_key() -> str | None:
    env = AGENT / ".stack.env"
    if not env.exists():
        return None
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("OPERATOR_KEY="):
            return line.split("=", 1)[1].strip()
    return None


def snapshot_from_live(url: str, key: str, into: Path) -> None:
    """What the page needs that a recorded store does not hold: saved beside the copy, reused next time."""
    for name, path in (("feeder", "/v1/platform/feeder"), ("agent", "/v1/platform/agent"),
                       ("integrations", "/v1/platform/integrations")):
        r = httpx.get(url.rstrip("/") + path, headers={"X-API-Key": key}, timeout=15)
        r.raise_for_status()
        (into / f"replay_{name}.json").write_text(r.text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--state", default=str(AGENT / "data" / "stack" / "agent"), help="the recorded agent folder")
    ap.add_argument("--speed", type=float, default=1.0, help="2 = twice as fast as recorded")
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--max-gap", type=float, default=20.0, help="idle gaps longer than this (s) are shortened to it")
    ap.add_argument("--live-url", default="http://127.0.0.1:8000", help="the live stack, read once for the drawing")
    ap.add_argument("--results", default=str(ROOT / "results" / "agent" / "ml_impact_agent.json"))
    a = ap.parse_args()
    src = Path(a.state)
    if not (src / "audit.jsonl").exists():
        raise SystemExit(f"no recorded run in {src} (audit.jsonl missing)")
    copy = Path(tempfile.mkdtemp(prefix="em-replay-")) / src.name
    shutil.copytree(src, copy)
    if not (copy / "replay_feeder.json").exists():
        key = stack_key()
        if not key:
            raise SystemExit("no OPERATOR_KEY in agent/.stack.env: start the live stack once (run_stack.py)")
        try:
            snapshot_from_live(a.live_url, key, copy)
            for name in ("feeder", "agent", "integrations"):            # keep them with the recording for next time
                shutil.copy(copy / f"replay_{name}.json", src / f"replay_{name}.json")
        except httpx.HTTPError as exc:
            raise SystemExit(f"the live stack did not answer at {a.live_url} ({type(exc).__name__}): start it once") from exc
    load = lambda n: json.loads((copy / f"replay_{n}.json").read_text(encoding="utf-8"))      # noqa: E731
    app = create_replay_app(copy, speed=a.speed, max_gap_s=a.max_gap, feeder=load("feeder"), agent=load("agent"),
                            integrations=load("integrations"), results_path=a.results)
    print(f"recorded run {src} at x{a.speed}: http://127.0.0.1:{a.port}/platform-classic (any key signs in; read-only)")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
