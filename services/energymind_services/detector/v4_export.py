"""Export the ML teammate's improve_xgb final model into the v4 detector bundle (v4 plan Task 2), once per delivery.

    python -m energymind_services.detector.v4_export --from "<improve_xgb>" --bundle ../detector/bundle_v4

Their models/final.joblib is a pickle (their own file, opened once here, never at run time). It holds the XGBoost
classifier, the 148 feature names, the 14 thresholds, the temperature and the review band. This writes the weights in
xgboost's own JSON format (model/model.json) and everything else in model/model_config.json, then a LIME background:
2000 feature rows of the TRAIN blocks of a few houses of the v4 dataset (dataset_v4.yaml), featurized by the bundle.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BACKGROUND_HOUSES = ("house_02", "house_05", "house_09", "house_12")
BACKGROUND_ROWS = 2000


def export_model(final_joblib: Path, bundle: Path) -> dict:
    import joblib
    import xgboost as xgb
    b = joblib.load(final_joblib)
    model = b["model"]
    best = getattr(model, "best_iteration", None)
    n_trees = int(best) + 1 if best is not None else int(model.get_booster().num_boosted_rounds())
    (bundle / "model").mkdir(parents=True, exist_ok=True)
    model.get_booster().save_model(str(bundle / "model" / "model.json"))
    cfg = {"model": "EnergyMind single-house xgboost (improve_xgb final)", "framework": "xgboost",
           "framework_version": xgb.__version__, "weights_file": "model/model.json", "n_trees_used": n_trees,
           "objective": b["objective"], "n_classes": len(b["labels"]) + 1, "class_order": ["normal", *b["labels"]],
           "labels": list(b["labels"]), "features": list(b["features"]),
           "thresholds": [round(float(t), 6) for t in b["thresholds"]], "temperature": b.get("temperature"),
           "abstention_delta": b.get("abstention_delta"), "duration_features": bool(b.get("duration_features")),
           "validation_macro_f1": b.get("validation_macro_f1"),
           "validation_false_alarms_per_house_day": b.get("validation_false_alarms_per_house_day"),
           "note": b.get("note", "")}
    (bundle / "model" / "model_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return cfg


def house_inputs(dcfg: dict, house: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A whole year of one house as the teammate's code takes it: meter, transformer, references (offline only)."""
    root, lay = Path(dcfg["layout"]["root_abs"]), dcfg["layout"]
    m = pd.read_csv(root / lay["measured_dir"] / f"{house}.csv", parse_dates=["timestamp"])
    tm = pd.read_csv(root / lay["boundary_file"], parse_dates=["timestamp"])
    refs = pd.read_csv(root / lay["references_dir"] / f"{house}.csv", parse_dates=["timestamp"])
    return m, tm, refs


def export_background(bundle: Path, dcfg: dict, houses=BACKGROUND_HOUSES, rows=BACKGROUND_ROWS, seed=0) -> Path:
    from ..data.v3_setup import V3_EQUIPMENT
    sys.path.insert(0, str(bundle))
    import v4_features
    cfg = json.loads((bundle / "model" / "model_config.json").read_text(encoding="utf-8"))
    cal = pd.read_csv(Path(dcfg["layout"]["root_abs"]) / "2_labels" / "split_calendar.csv", parse_dates=["start", "end"])
    train = cal[cal["split"] == "train"]
    parts = []
    for h in houses:
        m, tm, refs = house_inputs(dcfg, h)
        kwp = V3_EQUIPMENT.get(h, (None, None))[0]                     # the runtime's inventory value, as live
        F = v4_features.build_single_house_features(m, tm, h, pv_kwp=kwp, refs=refs)
        keep = np.zeros(len(F), bool)
        for r in train.itertuples():
            keep |= ((F["timestamp"] >= r.start) & (F["timestamp"] <= r.end)).to_numpy()
        parts.append(F.loc[keep].reindex(columns=cfg["features"]))     # grid-only: PV columns NaN, as in training
    allf = pd.concat(parts, ignore_index=True)
    out = bundle / "model" / "lime_background.csv.gz"
    allf.sample(n=min(rows, len(allf)), random_state=seed).to_csv(out, index=False)
    return out


def main() -> None:
    from ..settings import CONFIGS, load_dataset_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="source", required=True, help="the improve_xgb folder")
    ap.add_argument("--bundle", default=str(Path(__file__).resolve().parents[3] / "detector" / "bundle_v4"))
    a = ap.parse_args()
    bundle = Path(a.bundle)
    cfg = export_model(Path(a.source) / "models" / "final.joblib", bundle)
    print(f"model: {len(cfg['features'])} features, {cfg['n_trees_used']} trees -> {bundle / 'model'}")
    print(f"LIME background -> {export_background(bundle, load_dataset_config(str(CONFIGS / 'dataset_v4.yaml')))}")


if __name__ == "__main__":
    main()
