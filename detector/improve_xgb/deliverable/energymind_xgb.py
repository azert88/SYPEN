"""EnergyMind - improved XGBoost detector (improve_xgb), ready to use.

Input  : ONE house's smart-meter data + the transformer meter + the two reference inputs (second meter, roof
         sensor) - exactly v4's single-house input. Output: for every 15-min step, the probability of each of the
         14 anomaly types and the alarm decision (probability >= the threshold chosen on VALIDATION).

Library use (for the teammate):
    from energymind_xgb import Detector
    det = Detector()                                   # loads ../models/final.joblib
    out = det.run_house("house_05")                    # DataFrame: timestamp, P_<label>, ALARM_<label>, review
    out = det.run_house("house_05", edits=my_df)       # same, after overwriting some meter values by hand

Command line (manual tests, see README_TEAMMATE.md):
    python energymind_xgb.py events  --split test --label meter_dropout
    python energymind_xgb.py check   --event 412
    python energymind_xgb.py check   --house house_05 --start "2018-05-12" --end "2018-05-13"
    python energymind_xgb.py inject  --house house_05 --start "2018-05-12 10:00" --hours 4 --fault dropout
    python energymind_xgb.py hardneg --kind hn_overload_transient --n 5

Nothing here writes into energymind_v3 / energymind_v4: their data are read only, results go to ./out/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import D_INJ, D_REF, LABELS, METER_CH  # noqa: E402
from dur_features import add_duration_features  # noqa: E402
from features_lib import build_single_house_features  # noqa: E402

BUNDLE = HERE.parent / "models" / "final.joblib"
OUT = HERE / "out"
SHORT = {"localized_grid_outage": "outage", "sustained_undervoltage": "undervolt", "transformer_overload": "overload",
         "battery_charge_failure": "batt_chg", "battery_discharge_failure": "batt_dis", "pv_partial_shading": "shading",
         "meter_frozen": "frozen", "meter_dropout": "dropout", "meter_drift": "drift", "meter_noise": "noise",
         "meter_bias_current": "bias", "voltage_sensor_fault": "Vsensor", "falsified_under_report": "under_rep",
         "falsified_replay": "replay"}


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class Detector:
    def __init__(self, bundle_path: Path = BUNDLE):
        if not Path(bundle_path).exists():
            raise FileNotFoundError(f"{bundle_path} not found - run improve_xgb/scripts/08_export_single_model.py first")
        b = joblib.load(bundle_path)
        self.model, self.features, self.objective = b["model"], b["features"], b["objective"]
        self.T = b["temperature"] or 1.0
        self.th = np.asarray(b["thresholds"], np.float64)
        self.delta = float(b.get("abstention_delta") or 0.0)
        self.labels = b["labels"]
        self.duration = b["duration_features"]
        assert self.labels == LABELS

    # ------------------------------------------------------------------ data
    @staticmethod
    def load_house(house: str):
        m = pd.read_parquet(D_INJ / "measured" / f"{house}.parquet")
        tm = pd.read_parquet(D_INJ / "transformer_meter.parquet")
        refs = pd.read_csv(D_REF / f"{house}.csv", parse_dates=["timestamp"])
        return m, tm, refs

    def featurize(self, house, m, tm, refs):
        X = build_single_house_features(m, tm, house, refs=refs)
        if self.duration:
            X = add_duration_features(X)                 # causal: past steps of the same house only
        return X

    # ------------------------------------------------------------------ inference
    def predict_X(self, X: pd.DataFrame) -> pd.DataFrame:
        import xgboost as xgb
        A = X.reindex(columns=self.features).to_numpy(np.float32)   # type-B houses: PV/battery columns = NaN, as in training
        if self.objective == "softprob":
            z = self.model.predict(A, output_margin=True)
        else:
            z = self.model.predict(xgb.DMatrix(A), output_margin=True,
                                   iteration_range=(0, int(self.model.best_iteration) + 1)).reshape(len(A), -1)
        P = _softmax(np.asarray(z, np.float64) / self.T)[:, 1:]
        s = (P / self.th[None, :]).max(1)
        out = pd.DataFrame({"timestamp": pd.to_datetime(X.timestamp).to_numpy()})
        for j, l in enumerate(self.labels):
            out[f"P_{l}"] = P[:, j]
        for j, l in enumerate(self.labels):
            out[f"ALARM_{l}"] = (P[:, j] >= self.th[j]).astype(np.int8)
        out["any_alarm"] = out[[f"ALARM_{l}" for l in self.labels]].max(1)
        out["review"] = ((s >= 1 / (1 + self.delta)) & (s < 1 + self.delta)).astype(np.int8) if self.delta else 0
        return out

    def run_house(self, house: str, edits: pd.DataFrame | None = None) -> pd.DataFrame:
        """edits: rows of (timestamp, <meter columns>) that overwrite the house's data - a fault made by hand.
        Features are computed on the WHOLE year (they use up to 20 days of history), then any window is read."""
        m, tm, refs = self.load_house(house)
        if edits is not None:
            m = m.set_index("timestamp")
            e = edits.copy()
            e["timestamp"] = pd.to_datetime(e.timestamp)
            e = e.set_index("timestamp")
            cols = [c for c in e.columns if c in m.columns]
            m.loc[e.index, cols] = e[cols].to_numpy()
            m = m.reset_index()
        return self.predict_X(self.featurize(house, m, tm, refs))


# ====================================================================== manual-test helpers
def episodes(ts, flags, names):
    """runs of consecutive alarms per label -> list of (label, start, end, steps)."""
    out = []
    for j, n in enumerate(names):
        f = flags[:, j].astype(bool)
        d = np.diff(np.r_[0, f.astype(np.int8), 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            out.append((n, ts[a], ts[b - 1], int(b - a)))
    return sorted(out, key=lambda r: r[1])


def truth_for(house, start, end):
    lab = pd.read_parquet(D_INJ / "labels.parquet")
    lab = lab[(lab.house_id == house) & (lab.timestamp >= start) & (lab.timestamp <= end)]
    return lab


def show_window(det, house, start, end, edits=None, title=""):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    out = det.run_house(house, edits)
    w = out[(out.timestamp >= start) & (out.timestamp <= end)].reset_index(drop=True)
    lab = truth_for(house, start, end).reset_index(drop=True)
    ts = w.timestamp.to_numpy()
    print(f"\n=== {title or house}  {house}  {start} -> {end}  ({len(w)} steps of 15 min)")
    print("\nTRUE labels in the data (labels.parquet):")
    tr = episodes(ts, lab[LABELS].to_numpy(), LABELS) if len(lab) == len(w) else []
    for n, a, b, k in tr:
        print(f"   {n:28s} {pd.Timestamp(a)} -> {pd.Timestamp(b)}  ({k} steps)")
    if not tr:
        print("   (none)")
    if len(lab) == len(w) and lab.hard_negative.fillna(0).max() > 0:
        kinds = lab.hn_kind.dropna().unique().tolist()
        print(f"   hard negative present (NORMAL behaviour, must NOT alarm): {kinds}")
    print("\nMODEL alarms:")
    al = episodes(ts, w[[f"ALARM_{l}" for l in LABELS]].to_numpy(), LABELS)
    for n, a, b, k in al:
        seg = w[(w.timestamp >= a) & (w.timestamp <= b)]
        print(f"   {n:28s} {pd.Timestamp(a)} -> {pd.Timestamp(b)}  ({k} steps, max P {seg[f'P_{n}'].max():.2f})")
    if not al:
        print("   (no alarm)")
    if int(w.review.sum()):
        print(f"\n{int(w.review.sum())} steps are close to a threshold -> flagged 'review' (human check advised)")
    OUT.mkdir(exist_ok=True)
    f = OUT / f"{house}_{start:%Y%m%d%H%M}_{end:%Y%m%d%H%M}{'_edited' if edits is not None else ''}.csv"
    w.to_csv(f, index=False)
    print(f"\nfull per-step probabilities written to {f}")
    return w


FAULTS = {
    "dropout": "all 22 meter channels set to NaN (the meter stops sending)",
    "frozen": "every meter channel stuck at its value at the start of the window",
    "under_report": "P, Q, S of every phase and the totals multiplied by --alpha (default 0.6): energy theft",
    "bias": "every current, P, Q, S multiplied by (1 + --alpha) (default alpha 0.15): a gain error",
    "zero": "P, Q, S, I set to 0 while the voltage stays present (CT bypassed)",
}


def make_edit(house, start, hours, fault, alpha):
    m, _, _ = Detector.load_house(house)
    start = pd.Timestamp(start)
    win = m[(m.timestamp >= start) & (m.timestamp < start + pd.Timedelta(hours=hours))].copy()
    if win.empty:
        raise SystemExit("window outside 2018")
    pqs = [c for c in METER_CH if c[0] in "PQS" and not c.startswith("PF")]
    if fault == "dropout":
        win[METER_CH] = np.nan
    elif fault == "frozen":
        win[METER_CH] = win[METER_CH].iloc[0].to_numpy()
    elif fault == "under_report":
        win[pqs] = win[pqs] * (alpha if alpha else 0.6)
    elif fault == "bias":
        cur = pqs + [c for c in METER_CH if c.startswith("I_")]
        win[cur] = win[cur] * (1 + (alpha if alpha else 0.15))
    elif fault == "zero":
        win[pqs + [c for c in METER_CH if c.startswith("I_")]] = 0.0
    return win[["timestamp"] + METER_CH]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("events", help="list injected events to test")
    e.add_argument("--split", default="test"); e.add_argument("--label"); e.add_argument("--n", type=int, default=15)
    c = sub.add_parser("check", help="run the model on one event or one window and compare with the truth")
    c.add_argument("--event", type=int); c.add_argument("--house"); c.add_argument("--start"); c.add_argument("--end")
    c.add_argument("--edits", help="CSV of timestamp + meter columns overwriting the data (a fault made by hand)")
    i = sub.add_parser("inject", help="make a fault by hand on a clean window and run the model")
    i.add_argument("--house", required=True); i.add_argument("--start", required=True)
    i.add_argument("--hours", type=float, default=4); i.add_argument("--fault", choices=list(FAULTS), required=True)
    i.add_argument("--alpha", type=float)
    h = sub.add_parser("hardneg", help="list normal-but-suspicious situations (must NOT alarm)")
    h.add_argument("--kind"); h.add_argument("--split", default="test"); h.add_argument("--n", type=int, default=10)
    a = ap.parse_args()

    ev = pd.read_csv(D_INJ / "events.csv", parse_dates=["start", "end"])
    if a.cmd in ("events", "hardneg"):
        q = ev[(ev.split == a.split) & (ev.is_hard_negative == (a.cmd == "hardneg"))]
        if a.cmd == "events" and a.label:
            q = q[q.label == a.label]
        if a.cmd == "hardneg" and a.kind:
            q = q[q.label == a.kind]
        cols = ["event_id", "label", "houses", "start", "end", "duration_h", "difficulty", "snr_est"]
        with pd.option_context("display.width", 200, "display.max_colwidth", 40):
            print(q[cols].head(a.n).to_string(index=False))
        print(f"\n{len(q)} rows. Then:  python energymind_xgb.py check --event <event_id>")
        return
    det = Detector()
    if a.cmd == "check":
        if a.event is not None:
            r = ev[ev.event_id == a.event].iloc[0]
            house = r.houses.split(";")[0]
            pad = pd.Timedelta(hours=6)
            show_window(det, house, r.start - pad, r.end + pad,
                        title=f"event {a.event}: {r.label} ({r.split}, {r.difficulty}, SNR {r.snr_est})")
        else:
            ed = pd.read_csv(a.edits) if a.edits else None
            show_window(det, a.house, a.start, a.end, ed)
    elif a.cmd == "inject":
        ed = make_edit(a.house, a.start, a.hours, a.fault, a.alpha)
        OUT.mkdir(exist_ok=True)
        ed.to_csv(OUT / f"edit_{a.house}_{a.fault}.csv", index=False)
        print(f"hand-made fault: {a.fault} = {FAULTS[a.fault]}  ({len(ed)} steps)")
        s = pd.Timestamp(a.start)
        show_window(det, a.house, s - pd.Timedelta(hours=6), s + pd.Timedelta(hours=a.hours + 6), ed,
                    title=f"HAND-MADE {a.fault}")
        print("note: 'TRUE labels' above are the ORIGINAL labels of that window; your edit is not in them.")


if __name__ == "__main__":
    main()
