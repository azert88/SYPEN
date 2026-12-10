"""The detector's measured results on v3 (v3 plan Task 8): per-step and per-event scores computed by our code from
the runtime's predictions, labels opened only afterwards."""
from __future__ import annotations

import pandas as pd
import pytest

from energymind_services.benchmark.detector_eval import score_steps

STEP = pd.Timedelta(minutes=15)

T = pd.date_range("2018-02-12", periods=96, freq="15min")


def _pred() -> pd.DataFrame:
    rows = [{"timestamp": t, "house_id": h, "anomalies": "normal"} for h in ("house_01", "house_02") for t in T]
    df = pd.DataFrame(rows)
    df.loc[(df.house_id == "house_01") & (df.timestamp == T[11]), "anomalies"] = "meter_frozen"     # finds event 1
    for k in (80, 81):                                                                              # a false alarm
        df.loc[(df.house_id == "house_02") & (df.timestamp == T[k]), "anomalies"] = "meter_noise"
    return df


def _truth() -> pd.DataFrame:
    rows = [(T[k], "house_01", "meter_frozen", 1) for k in range(10, 14)] + \
           [(T[k], "house_02", "meter_frozen", 2) for k in range(50, 53)]                           # event 2 missed
    return pd.DataFrame(rows, columns=["timestamp", "house_id", "anomaly_type", "event_id"]).assign(is_anomaly=1)


def test_score_steps_counts_events_and_false_alarms():
    s = score_steps(_pred(), _truth(), types=["meter_frozen", "meter_noise"], disabled=[])
    f = s["per_type"]["meter_frozen"]
    assert f["events"] == 2 and f["events_found"] == 1
    assert f["precision"] == 1.0 and f["recall"] == pytest.approx(1 / 7)
    assert s["false_alarms_per_house_day"] == pytest.approx(0.5)               # 1 run on 2 house-days
    assert s["detect"]["precision"] == pytest.approx(1 / 3)                    # 1 of 3 alarm steps is labelled


def test_disabled_types_are_named_not_scored_as_zero():
    s = score_steps(_pred(), _truth(), types=["meter_frozen", "meter_drift"], disabled=["meter_drift"])
    assert s["per_type"]["meter_drift"] == "disabled by the model"
    assert s["macro_f1"] == pytest.approx(s["per_type"]["meter_frozen"]["f1"])
    # the teammate's convention: every type of the model, a disabled one counting 0
    assert s["macro_f1_all_types"] == pytest.approx(s["per_type"]["meter_frozen"]["f1"] / 2)


def test_a_hard_negative_counts_as_alarmed_only_on_its_own_house_and_window():
    from energymind_services.benchmark.detector_eval import score_hard_negatives
    t = pd.Timestamp("2018-02-12 10:00")
    pred = pd.DataFrame({"timestamp": [t, t + STEP, t, t + 4 * STEP],
                         "house_id": ["house_01", "house_01", "house_02", "house_03"],
                         "anomalies": ["normal", "meter_frozen", "meter_drift", "meter_noise"]})
    hn = pd.DataFrame({"label": ["hn_cloud_passage", "hn_cloud_passage", "hn_meter_exchange"],
                       "houses": ["house_01", "house_03", "house_04"],
                       "start": [str(t)] * 3, "end": [str(t + 2 * STEP)] * 3})
    out = score_hard_negatives(pred, hn)
    assert out["windows"] == 3 and out["alarmed"] == 1
    assert out["per_kind"]["hn_cloud_passage"] == {"windows": 2, "alarmed": 1, "types": {"meter_frozen": 1}}


def test_the_report_file_is_named_after_the_dataset():
    from energymind_services.benchmark.detector_eval import out_path
    assert out_path({"name": "dataset-v4"}).name == "v4_test.json"
    assert out_path({"name": "dataset-v3"}).name == "v3_test.json"


def test_the_merged_result_is_written_beside_the_per_type_file_never_over_it():
    from energymind_services.benchmark.detector_eval import out_path, out_path_merged
    cfg = {"name": "dataset-v4"}
    assert out_path(cfg).name == "v4_test.json" and out_path_merged(cfg).name == "v4_test_merged.json"
    assert out_path_merged(cfg).parent == out_path(cfg).parent
