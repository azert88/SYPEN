"""Step 3 - Optuna hyper-parameter search (Akiba et al., KDD 2019), 40 trials, TPE sampler (seed 0).

Validation is BY BLOCK: every trial is early-stopped and scored on the 4 whole validation blocks (6, 12, 19, 24) -
never on a random split of steps, which would put neighbouring steps of the same episode on both sides.
Objective: maximise validation macro F1 (thresholds tuned on validation, as for every other step)
Constraint: validation false alarms per house-day <= the limit fixed at step 0 (protocol.json), passed to the
TPE sampler as a hard constraint (constraints_func), so infeasible trials are steered away from rather than mixed
into the objective. The best FEASIBLE trial is then judged by the same retention rule as every other step.

The study lives in cache/optuna.db and resumes where it stopped if the process is interrupted.
"""
import gc
import json
import sys
from pathlib import Path

import joblib
import optuna

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import CACHE, OWN_MODELS, REPORTS  # noqa: E402
import harness as H  # noqa: E402
from dur_features import add_duration_features  # noqa: E402

N_TRIALS = 40


def space(trial):
    return {"learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 30, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0)}


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    proto, state = H.load_protocol(), H.load_state()
    limit = proto["fa_per_house_day_limit"]
    feats, train, va, te = H.build_data(extra=add_duration_features if state["duration_features"] else None)
    del te

    def objective(trial):
        p = space(trial)
        r = H.train_xgb(train, va, feats, params=p, weights=state["weights"], objective=state["objective"], drop=state.get("drop", ()),
                        gamma=state["gamma"] or 2.0)
        m, _ = H.evaluate(va, r["P_val"])
        trial.set_user_attr("fa", m["false_alarms_per_house_day"])
        trial.set_user_attr("hn_fa", m["hn_false_alarm_rate"])
        trial.set_user_attr("trees", r["best_iteration"])
        trial.set_user_attr("fit_seconds", r["fit_seconds"])
        trial.set_user_attr("per_type_f1", m["per_type_f1"])
        print(f"trial {trial.number:2d}: val macro F1 {m['macro_f1']:.4f} | FA/house-day {m['false_alarms_per_house_day']:.3f}"
              f"{'' if m['false_alarms_per_house_day'] <= limit else '  (over the limit)'} | "
              f"{r['best_iteration']} trees {r['fit_seconds']:.0f}s", flush=True)
        del r
        gc.collect()
        return m["macro_f1"]

    def constraint(trial):
        return [trial.user_attrs["fa"] - limit]          # <= 0 means feasible

    sampler = optuna.samplers.TPESampler(seed=0, constraints_func=constraint)
    study = optuna.create_study(study_name="xgb_v4", storage=f"sqlite:///{(CACHE / 'optuna.db').as_posix()}",
                                direction="maximize", sampler=sampler, load_if_exists=True)
    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    print(f"FA limit {limit:.3f} / house-day (fixed at step 0) | {done} trials already done, running {N_TRIALS - done}")
    if done < N_TRIALS:
        study.optimize(objective, n_trials=N_TRIALS - done, gc_after_trial=True)

    trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    feas = [t for t in trials if t.user_attrs["fa"] <= limit]
    rows = [{"trial": t.number, "val_macro_f1": t.value, "fa": t.user_attrs["fa"], "feasible": t.user_attrs["fa"] <= limit,
             "trees": t.user_attrs["trees"], "fit_seconds": t.user_attrs["fit_seconds"], **t.params} for t in trials]
    import pandas as pd
    pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).to_csv(REPORTS / "step3_trials.csv", index=False)
    print(f"\n{len(trials)} trials, {len(feas)} feasible (FA <= {limit:.3f})")
    if not feas:
        H.log_rows([{"step": 3, "variant": "Optuna, 40 trials", "retained": False,
                     "note": "no trial met the false-alarm limit"}])
        return
    best_t = max(feas, key=lambda t: t.value)
    print(f"best feasible: trial {best_t.number} val macro F1 {best_t.value:.4f} FA {best_t.user_attrs['fa']:.3f}")
    print("params:", json.dumps(best_t.params, indent=1))

    # re-train the best feasible configuration once (deterministic, seed 0) to get its full measurement + model
    r = H.train_xgb(train, va, feats, params=best_t.params, weights=state["weights"], objective=state["objective"], drop=state.get("drop", ()),
                    gamma=state["gamma"] or 2.0)
    m, _ = H.evaluate(va, r["P_val"])
    ok, why = H.is_better(m, state["best_val"], proto)
    print(f"re-run of trial {best_t.number}: val macro F1 {m['macro_f1']:.4f} | FA {m['false_alarms_per_house_day']:.3f} "
          f"-> {'RETAINED' if ok else 'not retained'}: {why}")
    H.log_rows([H.row(3, f"Optuna best feasible (trial {best_t.number} of {len(trials)})", m, ok, why)])
    (REPORTS / "step3_detail.json").write_text(json.dumps(
        {"limit": limit, "n_trials": len(trials), "n_feasible": len(feas), "best_trial": best_t.number,
         "best_params": best_t.params, "metrics": m, "decision": why, "retained": ok,
         "fit_seconds": r["fit_seconds"], "best_iteration": r["best_iteration"]}, indent=1, default=float),
        encoding="utf-8")
    if ok:
        state.update({"step": 3, "params": best_t.params,
                      "best_val": {k: m[k] for k in ("macro_f1", "false_alarms_per_house_day")},
                      "best_label": f"Optuna trial {best_t.number}"})
        joblib.dump({"model": r["model"], "features": r["features"]}, OWN_MODELS / "step3.joblib", compress=3)
    H.save_state(state)


if __name__ == "__main__":
    main()
