"""Step 23b - Re-fit the four scikit-learn models of step 5b when their files are not available, with the SAME data, features,
balancing, weights, settings and seeds (05b_single_house_model.py), and write their validation and test probabilities.

Reproduction check printed per model (test macro F1 against models/single_house/<model>_results.json). On our run Random Forest
and Extra Trees reproduce exactly; HistGradientBoosting and MLP differ by up to 0.003 (library versions), so step 23 re-tunes their
thresholds on validation, as the pipeline does for any new fit.

Usage: python 23b_refit_sklearn_models.py random_forest extra_trees hist_gb mlp     (needs 23a first)
"""
import importlib
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

from common import D_FEAT, D_INJ, LABELS, MODELS
from ml_common import Prep, copy_transform, decide, point_metrics

warnings.filterwarnings("ignore")
bench = importlib.import_module("05_benchmark_single_models")      # same make() and PREP as step 5
X = pd.read_parquet(D_FEAT / "single_house_features_no_refs.parquet")
lab = pd.read_parquet(D_INJ / "labels.parquet")
feats = [c for c in X.columns if c not in ("timestamp", "house_id")]
X[feats] = X[feats].astype(np.float32)
D = pd.concat([X, lab[LABELS + ["n_labels", "event_id_1", "event_id_2", "split"]].reset_index(drop=True)], axis=1)
D["is_anomaly"] = (D.n_labels > 0).astype(np.int8)
tr = D[D.split == "train"]
an, no = tr[tr.is_anomaly == 1], tr[tr.is_anomaly == 0]
keep = [g.sample(n=min(len(g), max(int((an.house_type_A == t).sum()), 8000)), random_state=11) for t, g in no.groupby(no.house_type_A)]
train = pd.concat([an] + keep).sort_values(["house_id", "timestamp"]).reset_index(drop=True)
cnt = train[LABELS].sum()
wl = np.clip(cnt.median() / cnt.clip(lower=1), 1, 25)
W = train[LABELS].to_numpy() * wl.to_numpy()[None, :]
train["weight"] = np.where(train.is_anomaly == 1, W.max(axis=1), 1.0).astype(np.float32)
va, te = D[D.split == "val"].reset_index(drop=True), D[D.split == "test"].reset_index(drop=True)
Xtr, Ytr, wtr = train[feats].to_numpy(np.float32), train[LABELS].to_numpy(np.int8), train.weight.to_numpy(np.float32)
Xva, Xte, Yte = va[feats].to_numpy(np.float32), te[feats].to_numpy(np.float32), te[LABELS].to_numpy(np.int8)
Xc, yc, wc = copy_transform(Xtr, Ytr, wtr)
out = MODELS / "single_house"
for name in sys.argv[1:]:
    t0 = time.time()
    prep = Prep(bench.PREP[name])
    if bench.PREP[name] == "scale":
        prep.fit(Xc)
        prep.keep = np.isnan(Xc).mean(0) > 0.001
    A, Av, At = prep.transform(Xc), prep.transform(Xva), prep.transform(Xte)
    mdl = bench.make(name)
    if name == "mlp":                               # no sample_weight in MLP: oversample by weight
        ii = np.random.default_rng(0).choice(len(A), size=len(A), p=wc / wc.sum())
        mdl.fit(A[ii], yc[ii])
    else:
        mdl.fit(A, yc, sample_weight=wc)
    Pva, Pte = mdl.predict_proba(Av)[:, 1:], mdl.predict_proba(At)[:, 1:]
    R = json.loads((out / f"{name}_results.json").read_text())
    pm, _ = point_metrics(Yte, decide(Pte, np.array(R["thresholds"])), Pte)
    print(f"{name}: {time.time() - t0:.0f}s, test macro F1 {pm['macro_f1']:.4f} (saved {R['overall']['macro_f1']:.4f})", flush=True)
    np.save(out / f"{name}_P_val.npy", Pva)
    np.save(out / f"{name}_P_test.npy", Pte)
