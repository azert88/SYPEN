"""FINAL TEST on the physical bench: recordings from firmware/logger, never used for training.

    python ml/eval_bench.py data/real

Loads the exported models (results/model_ref.json, model_floor.json) and the threshold
(results/metrics.json), replays each honest recording through the same detector as the ESP32, then
injects frauds (the meter reports a fraction of the truth for 10 s) and counts what is caught.
"""
import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

from features import DT_S, FEATURES
from train import ROOT, detection_table, false_alarms, load_real, prepare

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "real"
res = ROOT / "results"
t = json.loads((res / "metrics.json").read_text())["threshold"]
thr = (t["ratio"], t["ratio_high"])
models = {k: xgb.Booster(model_file=str(res / f"model_{k}.json")) for k in ("ref", "floor", "ceiling")}

data = prepare(load_real(folder))
sessions = [g for _, g in data.groupby("session")]
if not sessions:
    sys.exit(f"no usable recording in {folder}")
preds = [tuple(models[k].inplace_predict(g[FEATURES].to_numpy(np.float32)) for k in ("ref", "floor", "ceiling"))
         for g in sessions]

ev, hours = false_alarms(sessions, preds, thr)
print(f"bench: {len(sessions)} recordings, {sum(len(g) for g in sessions) * DT_S / 60:.1f} min")
for g, p in zip(sessions, preds):
    m = (g["t_on"] >= 5).to_numpy() & (g["k"] > g["cal_end"]).to_numpy()
    err = np.abs(np.maximum(p[0], 0) * g["i_cal"].to_numpy() - g["i"].to_numpy())[m]
    print(f"  {g['source'].iloc[0]}: i_cal {g['i_cal'].iloc[0]:.1f} mA, reference error "
          f"{err.mean():.1f} mA ({np.mean(err / np.clip(g['i'].to_numpy()[m], 1, None)) * 100:.1f} %)")
print(f"honest: {ev} false alarm(s) in {hours * 60:.1f} min")
out = {"recordings": len(sessions), "false_alarms": ev, "minutes": hours * 60, "threshold": thr,
       "detection": detection_table(sessions, preds, thr, [0.8, 0.7, 0.6, 0.4, 0.0, 1.2, 1.3, 1.5, 2.0, 2.5, 3.0])}
for r in out["detection"]:
    print(f"  meter reports {round(r['reported_fraction'] * 100):3d} % -> detected {r['detected']}/{r['windows']}")
(res / "bench_test.json").write_text(json.dumps(out, indent=2))
print(f"wrote {res / 'bench_test.json'}")
