"""Committed measurement windows (report 5: "keeps the raw bytes by content hash; a window builder writes a versioned
manifest"). A window's content hash is the sha256 of its canonical bytes, so the agent's evidence hashes are real.
"""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from .feeder_data import FeederData


@dataclass(frozen=True)
class WindowManifest:
    window_id: str
    node_id: str
    start: str           # ISO, inclusive
    end: str             # ISO, exclusive
    rows: int
    channels: list[str]
    content_hash: str    # sha256:<hex> of the canonical bytes
    dataset: str         # dataset config name + archive hash prefix


def canonical_bytes(frame: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    frame.sort_index(axis=1).to_csv(buf, float_format="%.6f", date_format="%Y-%m-%dT%H:%M:%S%z", lineterminator="\n")
    return buf.getvalue().encode("utf-8")


class WindowStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def window_id(node: str, start: datetime, end: datetime) -> str:
        key = f"{node}|{pd.Timestamp(start).isoformat()}|{pd.Timestamp(end).isoformat()}"
        return "W-" + hashlib.sha256(key.encode()).hexdigest()[:12]

    def commit(self, data: FeederData, node: str, start: datetime, end: datetime) -> WindowManifest:
        frame = data.window(node, start, end)
        body = canonical_bytes(frame)
        digest = "sha256:" + hashlib.sha256(body).hexdigest()
        wid = self.window_id(node, start, end)
        src = data.cfg["source"]["archive_sha256"][:12]
        m = WindowManifest(window_id=wid, node_id=node, start=pd.Timestamp(start).isoformat(),
                           end=pd.Timestamp(end).isoformat(), rows=len(frame), channels=sorted(frame.columns),
                           content_hash=digest, dataset=f"{data.cfg['name']}:{src}")
        # a new content for the same window is a NEW version, never an overwrite (report 5: late data)
        version_dir = self.root / wid / digest.split(":")[1][:16]
        version_dir.mkdir(parents=True, exist_ok=True)
        (version_dir / "data.csv").write_bytes(body)
        (version_dir / "manifest.json").write_text(json.dumps(asdict(m), indent=1), encoding="utf-8")
        return m

    def versions(self, window_id: str) -> list[WindowManifest]:
        out = []
        for d in sorted((self.root / window_id).glob("*/manifest.json"), key=lambda p: p.stat().st_mtime_ns):
            out.append(WindowManifest(**json.loads(d.read_text(encoding="utf-8"))))
        return out

    def read(self, window_id: str, content_hash: str | None = None) -> pd.DataFrame:
        vs = self.versions(window_id)
        if not vs:
            raise KeyError(window_id)
        m = next(v for v in vs if v.content_hash == content_hash) if content_hash else vs[-1]
        path = self.root / window_id / m.content_hash.split(":")[1][:16] / "data.csv"
        body = path.read_bytes()
        if "sha256:" + hashlib.sha256(body).hexdigest() != m.content_hash:
            raise ValueError(f"window {window_id}: stored bytes do not match their hash")
        return pd.read_csv(io.BytesIO(body), index_col=0)
