"""Load the published feeder into Neo4j: one topology snapshot, every house's node context.

    python -m energymind_services.graph.load [--dataset configs/dataset.yaml] [--wipe]
"""
from __future__ import annotations

import argparse

from energymind_knowledge.graph import load_contexts

from ..data.feeder_data import FeederData
from ..lawdata.adapters import SimbenchContextSource
from ..settings import load_dataset_config
from .app import driver_from_env


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=None, help="dataset config (default: EMS_DATASET_CONFIG or dataset.yaml)")
    ap.add_argument("--wipe", action="store_true", help="delete this snapshot's nodes first")
    a = ap.parse_args(argv)
    cfg = load_dataset_config(a.dataset)
    data = FeederData.load(cfg)
    src = SimbenchContextSource(data, cfg)
    contexts = [src.context(h) for h in src.topo.houses]
    with driver_from_env() as driver:
        snap = load_contexts(driver, contexts, wipe=a.wipe)
    print(f"loaded snapshot {snap}: {len(contexts)} assets, {len(src.zone.buses)} buses, {len(src.zone.branches)} branches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
