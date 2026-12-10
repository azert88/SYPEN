"""Step 4 - recalibration (temperature scaling, Guo et al. 2017) then thresholds and an abstention band, all chosen on
VALIDATION only.

1. Temperature: one scalar T fitted on the validation logits by NLL. Retained iff the top-label expected
   calibration error (ECE, Guo et al.'s definition) drops AND validation macro F1 (thresholds re-tuned on the
   calibrated probabilities) does not fall by more than the noise margin eps.
2. Abstention: a row whose strongest label sits close to its own threshold is sent to human review instead of
   being decided. With s = max_j P_j / threshold_j (s >= 1 means "alarm"), the row abstains when
   1/(1+delta) <= s < 1+delta. The review budget was fixed BEFORE this ran: at most 2 % of validation house-steps.
   delta = the largest value on the grid whose abstention rate stays within that budget.
   Abstention changes what is being measured (fewer rows are decided), so it is reported as a DEPLOYMENT OPTION
   with its own coverage, never folded into the headline macro F1.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import LABELS, REPORTS  # noqa: E402
import harness as H  # noqa: E402
from dur_features import add_duration_features  # noqa: E402
from ml_common import decide, event_metrics, fit_temperature  # noqa: E402

REVIEW_BUDGET = 0.02                                   # fixed before running
DELTAS = np.round(np.arange(0.0, 3.01, 0.05), 2)


def top_label_ece(Pfull, yidx, bins=15):
    conf = Pfull.max(1)
    corr = (Pfull.argmax(1) == yidx).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)


def nll(Pfull, yidx):
    return float(-np.log(np.clip(Pfull[np.arange(len(yidx)), yidx], 1e-15, 1)).mean())


def abstain_mask(P, th, delta):
    s = (P / th[None, :]).max(1)
    return (s >= 1.0 / (1.0 + delta)) & (s < 1.0 + delta)


def abstention_report(D, P, th, ab):
    from sklearn.metrics import f1_score
    Y = D[LABELS].to_numpy(np.int8)
    Hd = decide(P, th)
    Hn = Hd.copy()
    Hn[ab] = 0                                           # an abstained row raises no alarm (it goes to review)
    em, _ = event_metrics(H.ev_frame(D), Hn)
    keep = ~ab
    hn = D.hard_negative.fillna(0).to_numpy() > 0
    return {"abstention_rate": float(ab.mean()),
            "abstained_truly_anomalous": float(Y[ab].max(1).mean()) if ab.any() else None,
            "abstained_hard_negative": float((hn & (Y.max(1) == 0))[ab].mean()) if ab.any() else None,
            "macro_f1_on_decided_rows": float(f1_score(Y[keep], Hd[keep], average="macro", zero_division=0)),
            "macro_f1_abstained_as_no_alarm": float(f1_score(Y, Hn, average="macro", zero_division=0)),
            "false_alarms_per_house_day_abstained_as_no_alarm": em["false_alarms_per_house_day"]}


def main():
    proto, state = H.load_protocol(), H.load_state()
    feats, train, va, te = H.build_data(extra=add_duration_features if state["duration_features"] else None)
    del te
    r = H.train_xgb(train, va, feats, params=state["params"], weights=state["weights"], objective=state["objective"], drop=state.get("drop", ()),
                    gamma=state["gamma"] or 2.0)
    Y = va[LABELS].to_numpy(np.int8)
    yidx = np.where(Y.sum(1) > 0, np.argmax(Y, 1) + 1, 0)
    z = r["logits_val"].astype(np.float64)
    P0full = H._softmax(z)
    T = fit_temperature(z, yidx)
    P1full = H._softmax(z / T)
    m0, _ = H.evaluate(va, P0full[:, 1:].astype(np.float32))
    m1, _ = H.evaluate(va, P1full[:, 1:].astype(np.float32))
    cal = {"temperature": T, "ece_top_before": top_label_ece(P0full, yidx), "ece_top_after": top_label_ece(P1full, yidx),
           "nll_before": nll(P0full, yidx), "nll_after": nll(P1full, yidx),
           "val_macro_f1_before": m0["macro_f1"], "val_macro_f1_after": m1["macro_f1"],
           "val_fa_before": m0["false_alarms_per_house_day"], "val_fa_after": m1["false_alarms_per_house_day"]}
    eps = proto["macro_f1_noise_eps"]
    keep_T = cal["ece_top_after"] < cal["ece_top_before"] and m1["macro_f1"] >= m0["macro_f1"] - eps
    why = (f"top-label ECE {cal['ece_top_before']:.4f} -> {cal['ece_top_after']:.4f}, NLL {cal['nll_before']:.4f} -> "
           f"{cal['nll_after']:.4f}, val macro F1 {m0['macro_f1']:.4f} -> {m1['macro_f1']:.4f}")
    print(f"temperature T = {T:.3f}: {why} -> {'RETAINED' if keep_T else 'not retained'}")

    mU = m1 if keep_T else m0
    P = (P1full if keep_T else P0full)[:, 1:]
    th = np.array(mU["thresholds"])

    grid = []
    for d in DELTAS:
        ab = abstain_mask(P, th, d)
        grid.append((float(d), float(ab.mean())))
    within = [d for d, a in grid if a <= REVIEW_BUDGET]
    delta = max(within) if within else 0.0
    ab = abstain_mask(P, th, delta)
    rep = abstention_report(va, P, th, ab)
    print(f"abstention band delta = {delta} (largest within the {REVIEW_BUDGET:.0%} review budget): "
          f"{rep['abstention_rate']:.2%} of rows to review, of which {rep['abstained_truly_anomalous']:.0%} truly "
          f"anomalous and {rep['abstained_hard_negative']:.0%} hard negatives | macro F1 on decided rows "
          f"{rep['macro_f1_on_decided_rows']:.4f} vs {mU['macro_f1']:.4f} on all rows")

    H.log_rows([H.row(4, f"temperature scaling (T={T:.2f})", m1, keep_T, why)])
    state.update({"temperature": T if keep_T else None, "thresholds": mU["thresholds"], "abstention_delta": delta})
    if keep_T:
        state["best_val"] = {k: m1[k] for k in ("macro_f1", "false_alarms_per_house_day")}
    H.save_state(state)
    (REPORTS / "step4_detail.json").write_text(json.dumps(
        {"calibration": cal, "temperature_retained": keep_T, "decision": why, "review_budget": REVIEW_BUDGET,
         "abstention_delta": delta, "abstention_grid": grid, "abstention_val": rep, "metrics_used": mU},
        indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
