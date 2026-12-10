"""Download the published dataset once and verify it against the pinned hash (configs/dataset.yaml).

    python -m energymind_services.data.fetch
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import httpx

from ..settings import ROOT, load_dataset_config


def fetch_dataset(dest: Path | None = None, expected_sha256: str | None = None) -> Path:
    cfg = load_dataset_config()
    root = Path(cfg["layout"]["root_abs"])
    if (root / cfg["layout"]["inventory"]).exists():
        return root
    dest = Path(dest or ROOT / "data" / "raw")
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "pes-test.zip"
    if not archive.exists():
        with httpx.stream("GET", cfg["source"]["url"], follow_redirects=True, timeout=600) as r:
            r.raise_for_status()
            with open(archive, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    want = expected_sha256 or cfg["source"]["archive_sha256"]
    if digest != want:
        archive.unlink()
        raise ValueError(f"dataset archive hash {digest} differs from the pinned {want}: refused")
    with zipfile.ZipFile(archive) as z:
        z.extractall(dest / "pes-test")
    return root


if __name__ == "__main__":
    print(fetch_dataset())
