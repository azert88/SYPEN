"""Step 23a - Rebuild the inputs of step 5b from the exported dataset (CSV), for a machine that does not hold data/02_injected.

Reads the dataset folder (1_data_with_anomalies/, 2_labels/), writes data/02_injected/{measured/<house>.parquet,
transformer_meter.parquet, labels.parquet}, builds the single-house features (no reference inputs, as in models/single_house)
and caches them. With the saved models/single_house/{lightgbm,xgboost}.joblib it also writes their validation and test
probabilities (<model>_P_val.npy, <model>_P_test.npy) and checks that the saved macro F1 is reproduced.
Nothing is retrained and no model file is changed.

Usage: python 23a_rebuild_inputs_from_csv.py --dataset <dataset folder>
"""
import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from common import D_FEAT, D_INJ, HOUSES, LABELS, MODELS
from features_lib import build_single_house_features
from ml_common import decide, point_metrics

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
from pathlib import Path
ds = Path(ap.parse_args().dataset)

(D_INJ / "measured").mkdir(parents=True, exist_ok=True)
for h in HOUSES:
    pd.read_csv(ds / "1_data_with_anomalies" / "houses" / f"{h}.csv", parse_dates=["timestamp"]).to_parquet(D_INJ / "measured" / f"{h}.parquet", index=False)
tm = pd.read_csv(ds / "1_data_with_anomalies" / "transformer.csv", parse_dates=["timestamp"])
tm.to_parquet(D_INJ / "transformer_meter.parquet", index=False)

lab = pd.concat([pd.read_csv(ds / "2_labels" / f"labels_{s}.csv", parse_dates=["timestamp"]) for s in ("train", "validation", "test")])
lab["split"] = lab["split"].replace({"validation": "val"})
lab["house_id"] = pd.Categorical(lab["house_id"], HOUSES, ordered=True)
lab = lab.sort_values(["house_id", "timestamp"]).reset_index(drop=True)
lab["house_id"] = lab["house_id"].astype(str)
for c in ("event_id_1", "event_id_2"):
    lab[c] = lab[c].fillna(-1).astype(int)
lab.to_parquet(D_INJ / "labels.parquet", index=False)

X = pd.concat([build_single_house_features(pd.read_parquet(D_INJ / "measured" / f"{h}.parquet"), tm, h, refs=None) for h in HOUSES], ignore_index=True)
assert (X.timestamp.values == lab.timestamp.values).all() and (X.house_id.values == lab.house_id.values).all()
X.to_parquet(D_FEAT / "single_house_features_no_refs.parquet", index=False)
print("features", X.shape)

out = MODELS / "single_house"
for name in ("lightgbm", "xgboost"):
    art = joblib.load(out / f"{name}.joblib")
    for split in ("val", "test"):
        m = (lab.split == split).to_numpy()
        np.save(out / f"{name}_P_{split}.npy", art["model"].predict_proba(X.loc[m, art["features"]].to_numpy(np.float32))[:, 1:])
    th = np.array(json.loads((out / f"{name}_results.json").read_text())["thresholds"])
    Y = lab.loc[lab.split == "test", LABELS].to_numpy(np.int8)
    pm, _ = point_metrics(Y, decide(np.load(out / f"{name}_P_test.npy"), th))
    saved = json.loads((out / f"{name}_results.json").read_text())["overall"]["macro_f1"]
    print(f"{name}: macro F1 {pm['macro_f1']:.4f} (saved {saved:.4f})")
    assert abs(pm["macro_f1"] - saved) < 1e-6, "the rebuilt inputs do not reproduce the saved model"
