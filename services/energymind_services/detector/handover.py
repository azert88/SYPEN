"""SUPERSEDED by energymind_services.detector.runtime (plugin manifest, any feature source, streaming over any range;
configs/detector_runtime.yaml). Kept for its sample-row workflow and tests until they move to the runtime.

Bridge to the ML owner's detector (the `energymind_detector/` hand-over folder), run UNCHANGED.

Their code scores rows of 86 engineered features and writes `VerdictV1` and SHAP/LIME `ExplanationArtifact` JSON. Their
README leaves three things to us, and this module adds exactly those, nothing else:

1. the dataset's timezone (their timestamps are naive; ours is declared in configs/dataset.yaml);
2. the replay onto today's clock (a 2018 verdict would be refused as stale evidence), event by event;
3. a measured view holding the very rows their model scored (their rows carry the raw meter channels, whose names are
   our `data.channels.CANONICAL` columns), so the agent investigates what the detector saw, not our clean copy.

Nothing of the verdict's content is changed: label, probabilities, confidence, hashes and ids are theirs. With
--explain, the verdict also carries THEIR most faithful explanation artifact (contract 2.3.0 `attribution`).

    python -m energymind_services.detector.handover --features ../detector/legacy_lgbm/examples/sample_inputs.csv \
        --limit 3 --explain shap,lime            # needs EMS_FEEDER_URL, EMS_ADMIN_KEY, EMS_AGENT_URL, EMS_DETECTOR_KEY
    python -m energymind_services.detector.handover --features rows.parquet --dry-run out/    # files only, no network
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd

from ..data.channels import CANONICAL, canonical_frame
from ..data.feeder_data import FeederData
from ..settings import ROOT, load_dataset_config

DEFAULT_DIR = ROOT.parent / "detector" / "legacy_lgbm"


@dataclass
class Event:
    """Consecutive non-normal windows of one house: replayed together, they form one incident."""
    node: str
    verdicts: list[dict] = field(default_factory=list)
    rows: list[int] = field(default_factory=list)        # positions of those verdicts in the scored input


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_rows(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


class Handover:
    def __init__(self, detector_dir: Path | str | None = None, dataset_cfg: dict | None = None):
        self.dir = Path(detector_dir or os.environ.get("EMS_DETECTOR_DIR") or DEFAULT_DIR)
        if not (self.dir / "to_verdict.py").exists():
            raise FileNotFoundError(f"no detector hand-over in {self.dir} (to_verdict.py): set EMS_DETECTOR_DIR")
        self.cfg = dataset_cfg or load_dataset_config()
        self.tz_name = self.cfg["grid"]["timezone"]
        self.step = pd.Timedelta(minutes=self.cfg["grid"]["step_minutes"])
        self._scorer = self._explainer = None

    # ------------------------------------------------------------------ their code, unchanged
    def verdicts(self, rows: pd.DataFrame) -> list[dict]:
        """One verdict per row, by their `to_verdict.build`, tagged with the dataset's timezone."""
        if self._scorer is None:
            self._scorer = _load(self.dir / "to_verdict.py", "energymind_detector_to_verdict")
        return self._scorer.build(rows, ZoneInfo(self.tz_name))

    def explanations(self, rows: pd.DataFrame, methods=("shap", "lime")) -> list[dict]:
        """Their `explain.run` (needs the `shap` and `lime` packages of their requirements.txt)."""
        if self._explainer is None:
            self._explainer = _load(self.dir / "explain.py", "energymind_detector_explain")
        return self._explainer.run(rows, tuple(methods))

    # ------------------------------------------------------------------ what we add
    def events(self, verdicts: list[dict]) -> list[Event]:
        out: list[Event] = []
        order = sorted((i for i, v in enumerate(verdicts) if v["label"] != "normal"),
                       key=lambda i: (verdicts[i]["node_id"], datetime.fromisoformat(verdicts[i]["start"])))
        for i in order:
            v, last = verdicts[i], out[-1] if out else None
            follows = last is not None and last.node == v["node_id"] and                 datetime.fromisoformat(v["start"]) <= datetime.fromisoformat(last.verdicts[-1]["end"])
            if not follows:
                out.append(last := Event(v["node_id"]))
            last.verdicts.append(v)
            last.rows.append(i)
        return out

    def write_view(self, rows: pd.DataFrame, data: FeederData, set_dir: Path) -> Path:
        """A measured tree (the feeder's mount format) = our published data with `rows` written over it. Only raw meter
        channels are taken from the rows; engineered features, labels and anything else are never written."""
        mdir = Path(set_dir) / "measured"
        mdir.mkdir(parents=True, exist_ok=True)
        tz = data.frame(data.nodes[0]).index.tz
        digest = hashlib.sha256()
        for node, part in rows.groupby("house_id"):
            raw = part.set_index(pd.DatetimeIndex(pd.to_datetime(part["timestamp"])).tz_localize(tz))
            seen = canonical_frame(raw[[col for col in CANONICAL.values() if col in raw.columns]])
            frame = data.frame(str(node)).copy()
            at = seen.index.intersection(frame.index)
            cols = [col for col in seen.columns if col in frame.columns]
            frame.loc[at, cols] = seen.loc[at, cols].to_numpy()
            frame.to_parquet(mdir / f"{node}.parquet")
            digest.update((mdir / f"{node}.parquet").read_bytes())
        pd.DataFrame({ch: data.upstream(ch) for ch in ("v", "p", "q") if ch in data.boundary_channels}).to_parquet(
            mdir / "upstream.parquet")
        (mdir / "manifest.json").write_text(json.dumps(
            {"source": "detector hand-over rows over the published data", "rows": int(len(rows)),
             "measured_sha256": "sha256:" + digest.hexdigest()}, indent=1), encoding="utf-8")
        return Path(set_dir)

    def replay(self, rows: pd.DataFrame, data: FeederData, *, state_dir: Path, limit: int, skip: int = 0,
               mount: Callable[[dict], object], post_verdict: Callable[[dict], dict | None],
               post_artifact: Callable[[dict], object], explain: Callable[[pd.DataFrame], list[dict]] | None,
               now: Callable[[], datetime] = lambda: datetime.now(timezone.utc).replace(microsecond=0)) -> list[dict]:
        """Score `rows`, then for each of the first `limit` events: mount the view that contains its rows with the
        event's end mapped onto now, send its verdicts (oldest first), then their explanations (never before: an
        explanation of a verdict the agent does not hold is refused)."""
        rows = rows.reset_index(drop=True)
        report = []
        for ev in self.events(self.verdicts(rows))[skip:skip + limit]:
            part = rows.iloc[ev.rows]
            end_data = datetime.fromisoformat(ev.verdicts[-1]["end"])
            name = f"ml-{ev.node}-{end_data:%Y%m%dT%H%M}"
            live = now()
            offset = live - end_data
            mount({"set_dir": str(self.write_view(part, data, Path(state_dir) / "sets" / name)), "mount_id": name,
                   "data_t0": end_data.isoformat(), "live_t0": live.isoformat()})
            # the agent holds ONE verdict per house in an incident, the newest: only that window is explained. Their
            # explanations are computed first, so the newest verdict can carry the one its producer rates most
            # faithful (contract 2.3.0 `attribution`): the first proposal then shows it. All are still sent after.
            artifacts = explain(part.iloc[[-1]]) if explain else []
            rated = [x for x in artifacts if x.get("fidelity") is not None]
            answer = None
            for k, v in enumerate(ev.verdicts):
                shifted = {**v, "start": (datetime.fromisoformat(v["start"]) + offset).isoformat(),
                           "end": (datetime.fromisoformat(v["end"]) + offset).isoformat()}
                if rated and k == len(ev.verdicts) - 1:
                    shifted["attribution"] = max(rated, key=lambda x: x["fidelity"])
                answer = post_verdict({"verdict": shifted, "source_tz": self.tz_name}) or answer
            for a in artifacts:
                post_artifact(a)
            report.append({"node": ev.node, "windows": len(ev.verdicts), "label": ev.verdicts[-1]["label"],
                           "data_end": end_data.isoformat(), "mount": name, "artifacts": len(artifacts),
                           "incident_id": (answer or {}).get("incident_id"),
                           "investigation_id": (answer or {}).get("investigation_id")})
        return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", required=True, help="csv/parquet of feature rows (timestamp, house_id, 86 features)")
    ap.add_argument("--detector-dir", default=None, help="the hand-over folder (default: EMS_DETECTOR_DIR or ../detector/legacy_lgbm)")
    ap.add_argument("--limit", type=int, default=3, help="events to send (each one is an investigation: mind the LLM quota)")
    ap.add_argument("--skip", type=int, default=0, help="events to pass over first (send one at a time: --skip k --limit 1)")
    ap.add_argument("--explain", default="", help="e.g. shap,lime: also send their explanation artifacts")
    ap.add_argument("--dry-run", metavar="DIR", default=None, help="write verdicts/artifacts/views to DIR, send nothing")
    a = ap.parse_args(argv)

    bridge = Handover(a.detector_dir)
    rows = read_rows(a.features)
    data = FeederData.load(bridge.cfg)
    methods = [m for m in a.explain.split(",") if m]
    explain = (lambda part: bridge.explanations(part, methods)) if methods else None

    if a.dry_run:
        out = Path(a.dry_run)
        out.mkdir(parents=True, exist_ok=True)
        sent: dict[str, list] = {"verdicts": [], "artifacts": []}
        report = bridge.replay(rows, data, state_dir=out, limit=a.limit, skip=a.skip, mount=lambda b: None,
                               post_verdict=lambda b: sent["verdicts"].append(b), post_artifact=sent["artifacts"].append,
                               explain=explain)
        for name, items in sent.items():
            (out / f"{name}.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    else:
        import httpx
        need = ("EMS_FEEDER_URL", "EMS_ADMIN_KEY", "EMS_AGENT_URL", "EMS_DETECTOR_KEY")
        missing = [k for k in need if not os.environ.get(k)]
        if missing:
            ap.error(f"set {', '.join(missing)} (or use --dry-run DIR)")
        feeder, agent = os.environ["EMS_FEEDER_URL"].rstrip("/"), os.environ["EMS_AGENT_URL"].rstrip("/")
        http = httpx.Client(timeout=120)

        def call(url: str, key: str, body: dict) -> dict:
            r = http.post(url, json=body, headers={"X-API-Key": key})
            if r.status_code >= 300:
                raise SystemExit(f"{url} answered {r.status_code}: {r.text[:300]}")
            return r.json()

        state = Path(os.environ.get("EMS_STATE_DIR") or ROOT / "data" / "work") / "handover"
        report = bridge.replay(
            rows, data, state_dir=state, limit=a.limit, skip=a.skip, explain=explain,
            mount=lambda b: call(f"{feeder}/v1/admin/mount", os.environ["EMS_ADMIN_KEY"], b),
            post_verdict=lambda b: call(f"{agent}/v1/verdicts", os.environ["EMS_DETECTOR_KEY"], b),
            post_artifact=lambda b: call(f"{agent}/v1/attributions", os.environ["EMS_DETECTOR_KEY"], b))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
