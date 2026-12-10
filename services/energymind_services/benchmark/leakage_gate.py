"""Run the ML teammate's leakage audit on the detector bundle and leave its result in the bundle (v3 spec 5.5, G5).

    set EMS_DATASET_CONFIG=configs\\dataset_v3.yaml
    python -m energymind_services.benchmark.leakage_gate

Their `leakage_lib.audit` (detector/training/scripts) is run as they wrote it, with its EXPECTED list extended for v4
(the duration and PV-reference features; each extension states its reason in leakage_lib.py) on every validation-block step of the 13 houses:
the bundle's own feature code over the whole year of raw readings (as the runtime computes them), then the validation
rows. A single feature that separates an anomaly type with ROC-AUC >= 0.99 is 'expected' by definition of the anomaly
or SUSPECT. The runtime refuses a bundle with a SUSPECT feature (detector/runtime/gate.py). Labels are read HERE ONLY.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pandas as pd

from ..detector.runtime.gate import audit_record, write_audit_file
from ..detector.runtime.open import bundle_folder, runtime_config
from ..detector.runtime.raw_stream import align_transformer, open_raw_stream
from ..settings import ROOT, load_dataset_config

LEAKAGE_LIB = ROOT.parent / "detector" / "training" / "scripts" / "leakage_lib.py"


def _leakage_lib():
    spec = importlib.util.spec_from_file_location("em_leakage_lib", LEAKAGE_LIB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def validation_labels(cfg: dict) -> pd.DataFrame:
    p = Path(cfg["layout"]["root_abs"]) / "2_labels" / "labels_validation.csv"
    return pd.read_csv(p, parse_dates=["timestamp"])


def run(cfg: dict, rt: dict) -> dict:
    folder = bundle_folder(rt["plugin"])
    plugin, source = open_raw_stream({**rt["plugin"], "leakage_gate": "skip"}, cfg, folder)
    b = source.b
    feats = []
    for node in source.nodes():
        house = source._house(node)
        kw = {"refs": source._references(node, house)} if b.needs_refs else {}
        F = b.features_mod.build_single_house_features(house, align_transformer(house, source._trafo), node,
                                                        pv_kwp=source.pv_kwp.get(node), **kw)
        feats.append(F)
    F = pd.concat(feats, ignore_index=True)
    Y = validation_labels(cfg)
    rows = F.merge(Y[["timestamp", "house_id", *b.labels]], on=["timestamp", "house_id"], how="inner")
    table = _leakage_lib().audit(rows[b.features], rows[b.labels], b.features, b.labels)
    rec = audit_record(folder, table, n_rows=len(rows),
                       note="the teammate's leakage_lib.audit on every validation-block step of the dataset's houses")
    write_audit_file(folder, rec)
    return rec


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    rec = run(load_dataset_config(), runtime_config())
    print(f"{rec['rows']} validation rows: {rec['expected']} expected pairs, {rec['low_coverage']} low coverage, "
          f"{rec['suspect']} SUSPECT")
    for p in rec["pairs"]:
        if p["verdict"] == "SUSPECT":
            print(f"  SUSPECT {p['label']:<26} {p['feature']:<32} AUC {p['auc']}")


if __name__ == "__main__":
    main()
