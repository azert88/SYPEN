"""EM_DATASET (testbed | v4 | upload:<slug>) -> the dataset config a stack serves: the one mapping behind `up.ps1 -Dataset` / `up.sh`.

    python -m energymind_services.data.datasets testbed     ->  configs/dataset_testbed.yaml
    python -m energymind_services.data.datasets v4 --clean  ->  configs/dataset_v4_clean.yaml   (calibration view)
    python -m energymind_services.data.datasets upload:acme ->  configs/dataset_upload_acme.yaml (written by scripts/db/load_upload.py)
"""
from __future__ import annotations

import sys

from ..settings import CONFIGS

DATASETS = ("v4", "testbed")


def config_name(dataset: str, *, clean: bool = False) -> str:
    """The config's path as the services take it (relative to the services package root)."""
    if dataset.startswith("upload:"):          # the same site, new readings: its config is the owner loader's output
        from .upload import check_slug
        name = f"configs/dataset_upload_{check_slug(dataset.removeprefix('upload:'))}.yaml"
        if not (CONFIGS.parent / name).exists():
            raise ValueError(f"{name} does not exist: load the data first (python scripts/db/load_upload.py --id <slug> --csv-dir <folder>)")
        return name
    if dataset not in DATASETS:
        raise ValueError(f"EM_DATASET {dataset!r} is not one of {', '.join(DATASETS)} or upload:<slug>")
    name = f"configs/dataset_{dataset}{'_clean' if clean else ''}.yaml"
    if not (CONFIGS.parent / name).exists():
        raise ValueError(f"{name} does not exist")
    return name


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    try:
        print(config_name(args[0] if args else "v4", clean="--clean" in sys.argv))
    except ValueError as exc:
        sys.exit(str(exc))
