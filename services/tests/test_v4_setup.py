"""v4_setup lays the teammate's v4 dataset out like v3, so every reader of v3 reads v4 unchanged (v4 plan Task 1)."""
from __future__ import annotations

import copy

import pandas as pd

from energymind_services.benchmark.v3_labels import read_v3_labels, v3_events
from energymind_services.data import v4_setup
from energymind_services.detector.v3_verdict import TYPES
from energymind_services.settings import CONFIGS, load_dataset_config

TS = pd.date_range("2018-01-01", periods=8, freq="15min")


def _fake(tmp_path):
    data, clean = tmp_path / "data", tmp_path / "clean"
    inj = data / "02_injected"
    (inj / "measured").mkdir(parents=True)
    (data / "05_references").mkdir(parents=True)
    clean.mkdir()
    for h in ("house_01", "house_02"):
        m = pd.DataFrame({"timestamp": TS, "U_1": 230.0, "P_TOT": 500.0})
        m.to_parquet(inj / "measured" / f"{h}.parquet")
        m[["P_TOT", "timestamp", "U_1"]].assign(P_PV_W=0.0).to_csv(clean / f"{h}.csv", index=False)
        pd.DataFrame({"timestamp": TS, "check_meter_energy_kwh": 0.1}).to_csv(data / "05_references" / f"{h}.csv",
                                                                               index=False)
    pd.DataFrame({"timestamp": TS, "transformer_U_pu": 1.0, "transformer_P_kw": 50.0, "other_feeders_P_kw": 40.0,
                  "transformer_Q_kvar": 1.0, "transformer_loading_percent": 30.0}).to_parquet(inj / "transformer_meter.parquet")
    lab = pd.DataFrame({"timestamp": list(TS) * 2, "house_id": ["house_01"] * 8 + ["house_02"] * 8})
    for t in TYPES:
        lab[t] = 0
    lab.loc[2:3, "meter_frozen"] = 1
    lab["n_labels"] = lab[list(TYPES)].sum(axis=1)
    lab["n_active"] = lab["n_labels"]
    lab["event_id_1"] = [-1, -1, 7, 7] + [-1] * 12
    lab["event_id_2"] = -1
    lab["hard_negative"] = [0] * 12 + [1] * 4
    lab["hn_kind"] = [""] * 12 + ["hn_cloud_passage"] * 4
    lab["anomalies"] = ["normal", "normal", "meter_frozen", "meter_frozen"] + ["normal"] * 12
    lab["split"], lab["block"] = "train", 0
    lab.to_parquet(inj / "labels.parquet")
    ev = pd.DataFrame([
        {"event_id": 7, "label": "meter_frozen", "category": "sensor_problem", "houses": "house_01", "n_houses": 1,
         "start": "2018-01-01 00:30:00", "end": "2018-01-01 01:00:00", "duration_h": 0.5, "split": "train", "block": 0,
         "is_hard_negative": False, "mimics": None, "difficulty": "easy", "params": "{}", "cause_tunisia": "x"},
        {"event_id": 9, "label": "hn_cloud_passage", "category": "hard_negative", "houses": "house_02", "n_houses": 1,
         "start": "2018-01-01 01:00:00", "end": "2018-01-01 02:00:00", "duration_h": 1.0, "split": "train", "block": 0,
         "is_hard_negative": True, "mimics": "pv_partial_shading", "difficulty": "hard", "params": "{}",
         "cause_tunisia": "y"}])
    ev.to_csv(inj / "events.csv", index=False)
    return data, clean


def _cfg(tmp_path):
    cfg = copy.deepcopy(load_dataset_config(str(CONFIGS / "dataset_v4.yaml")))     # the loader caches it
    cfg["layout"]["root_abs"] = str(tmp_path / "v4")
    return cfg


def test_v4_is_laid_out_like_v3(tmp_path):
    data, clean = _fake(tmp_path)
    cfg = _cfg(tmp_path)
    dest = v4_setup.setup(data, clean, cfg)
    m = pd.read_csv(dest / cfg["layout"]["measured_dir"] / "house_01.csv")
    c = pd.read_csv(dest / "3_clean_data_without_anomalies" / "houses" / "house_01.csv")
    assert list(m.columns) == ["timestamp", "U_1", "P_TOT"] and m["timestamp"].iloc[0] == "2018-01-01 00:00:00"
    assert list(c.columns)[:3] == ["timestamp", "U_1", "P_TOT"]          # the measured order first
    assert (dest / cfg["layout"]["boundary_file"]).exists()
    assert (dest / "3_clean_data_without_anomalies" / "transformer.csv").exists()
    assert pd.read_csv(dest / "references" / "house_02.csv").columns[1] == "check_meter_energy_kwh"
    inv = pd.read_csv(dest / cfg["layout"]["inventory"])
    assert list(inv["house_id"]) == ["house_01", "house_02"] and (dest / "meter_calibration.json").exists()


def test_the_labels_read_as_v3_labels_and_hard_negatives_stay_apart(tmp_path):
    data, clean = _fake(tmp_path)
    cfg = _cfg(tmp_path)
    dest = v4_setup.setup(data, clean, cfg)
    evs = v3_events(cfg, None)
    assert [(e["event_id"], e["type"], e["house_id"]) for e in evs] == [(7, "meter_frozen", "house_01")]
    assert evs[0]["end"] == pd.Timestamp("2018-01-01 00:45:00", tz=cfg["grid"]["timezone"])
    lab = read_v3_labels(cfg)
    assert len(lab) == 2 and set(lab["event_id"]) == {7}
    hn = pd.read_csv(dest / "2_labels" / "hard_negatives.csv")
    assert list(hn["label"]) == ["hn_cloud_passage"] and hn["mimics"].iloc[0] == "pv_partial_shading"
    cal = pd.read_csv(dest / "2_labels" / "split_calendar.csv")
    assert list(cal.columns) == ["block", "split", "start", "end"]


def test_the_v4_configs_never_read_labels_and_extend_v3():
    v4 = load_dataset_config(str(CONFIGS / "dataset_v4.yaml"))
    clean = load_dataset_config(str(CONFIGS / "dataset_v4_clean.yaml"))
    assert v4["layout"]["root"] == "data/v4" and v4["labels"]["kind"] == "v3"
    assert any("2_labels" in p for p in v4["never_read"])
    assert clean["layout"]["measured_dir"] == "3_clean_data_without_anomalies/houses"
    assert v4["layout"]["references_dir"] == "references"


def test_each_source_names_its_own_detector(monkeypatch):
    from energymind_services.detector.runtime.open import runtime_config
    monkeypatch.delenv("EMS_DETECTOR_RUNTIME", raising=False)
    for cfg, bundle in (("dataset_v3.yaml", "detector/bundle"), ("dataset_v4.yaml", "detector/bundle_v4"),
                        ("dataset_v4_clean.yaml", "detector/bundle_v4")):
        monkeypatch.setenv("EMS_DATASET_CONFIG", str(CONFIGS / cfg))
        load_dataset_config.cache_clear()
        try:
            assert runtime_config()["plugin"]["dir"].endswith(bundle), cfg
        finally:
            load_dataset_config.cache_clear()


def test_hard_negatives_read_as_windows_on_their_houses(tmp_path):
    from energymind_services.benchmark.v3_labels import hard_negative_windows
    data, clean = _fake(tmp_path)
    cfg = _cfg(tmp_path)
    v4_setup.setup(data, clean, cfg)
    hn = hard_negative_windows(cfg, None)
    assert [(h["kind"], h["house_id"], h["mimics"]) for h in hn] == [("hn_cloud_passage", "house_02",
                                                                      "pv_partial_shading")]
    assert hn[0]["end"] == pd.Timestamp("2018-01-01 01:45:00", tz=cfg["grid"]["timezone"])
    assert hard_negative_windows(cfg, pd.Timestamp("2018-01-02", tz=cfg["grid"]["timezone"])) == []


def test_a_pv_house_keeps_its_measured_series_as_its_clean_view(tmp_path):
    data, clean = _fake(tmp_path)
    cfg = _cfg(tmp_path)
    dest = v4_setup.setup(data, clean, cfg)
    c02 = pd.read_csv(dest / "3_clean_data_without_anomalies" / "houses" / "house_02.csv")
    assert "P_PV_W" not in c02.columns and list(c02.columns) == ["timestamp", "U_1", "P_TOT"]   # the measured file
    c01 = pd.read_csv(dest / "3_clean_data_without_anomalies" / "houses" / "house_01.csv")
    assert "P_PV_W" in c01.columns                                                            # the clean folder's


def test_unclean_spans_cover_pv_faults_real_events_and_hard_negatives_only():
    from energymind_services.data.unclean import UncleanSpans
    from energymind_services.data.v4_setup import unclean_windows
    ev = pd.DataFrame([
        {"event_id": 1, "houses": "house_02", "category": "sensor_problem", "label": "meter_frozen", "start": "2018-03-01 10:00", "end": "2018-03-01 12:00"},
        {"event_id": 2, "houses": "house_05", "category": "sensor_problem", "label": "meter_frozen", "start": "2018-04-01 10:00", "end": "2018-04-01 12:00"},
        {"event_id": 3, "houses": "house_05;house_06", "category": "real_grid_event", "start": "2018-05-01 10:00",
         "end": "2018-05-01 11:00", "label": "sustained_undervoltage"},
        {"event_id": 4, "houses": "house_05", "category": "real_grid_event", "start": "2018-06-01 10:00",
         "end": "2018-06-01 11:00", "label": "localized_grid_outage"},
        {"event_id": 5, "houses": "house_07", "category": "hard_negative", "start": "2018-07-01 10:00",
         "end": "2018-07-01 11:00", "label": "hn_holiday_absence", "is_hard_negative": True}])
    u = unclean_windows(ev, {"house_02"})
    assert list(u["event_id"]) == [1, 3, 4, 5]          # not 2: a grid-only house's own meter fault is clean there
    tz = "Europe/Berlin"
    sp = UncleanSpans(pd.DatetimeIndex(u["start"]).tz_localize(tz).tz_convert("UTC").tz_localize(None).to_numpy("datetime64[ns]"),
                      pd.DatetimeIndex(u["end"]).tz_localize(tz).tz_convert("UTC").tz_localize(None).to_numpy("datetime64[ns]"))
    t = lambda s: pd.Timestamp(s, tz=tz)                                        # noqa: E731
    assert sp.overlaps(t("2018-03-01 11:00"), t("2018-03-01 11:45"))
    assert sp.overlaps(t("2018-03-01 08:00"), t("2018-03-01 08:30"))            # in the 3 hours before (baseline)
    assert not sp.overlaps(t("2018-02-28 12:00"), t("2018-02-28 13:00"))
    assert not sp.overlaps(t("2018-04-01 10:00"), t("2018-04-01 12:00"))        # a grid-only house's sensor fault
    assert not sp.overlaps(t("2018-03-01 13:30"), t("2018-03-01 14:00"))


def test_unclean_spans_read_from_the_config_in_the_grid_s_local_time(tmp_path):
    from energymind_services.data.unclean import UncleanSpans
    (tmp_path / "u.csv").write_text("\n".join(["start,end,event_id", "2018-03-01 10:00:00,2018-03-01 12:00:00,1", ""]))
    cfg = {"layout": {"root_abs": str(tmp_path), "unclean_windows": "u.csv"}, "grid": {"timezone": "Europe/Berlin"}}
    sp = UncleanSpans.of(cfg)
    t = lambda s: pd.Timestamp(s, tz="Europe/Berlin")                                    # noqa: E731
    assert sp.overlaps(t("2018-03-01 11:45"), t("2018-03-01 12:30"))
    assert not sp.overlaps(t("2018-03-01 12:00"), t("2018-03-01 13:00"))                # end is exclusive
    assert not sp.overlaps(t("2018-03-01 10:30") + pd.Timedelta(hours=2), t("2018-03-01 13:00"))
    assert len(UncleanSpans.of({"layout": {}, "grid": {"timezone": "Europe/Berlin"}})) == 0
