"""The replay service over the jury testbed: start a stream at a scenario, list scenarios and houses WITHOUT their truth,
keep the stream inside the test blocks. The default behaviour (no scenario) is unchanged and tested in test_replay_service."""
from __future__ import annotations

import json
import random
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from energymind_services.data.testbed import PUBLIC_KEYS, TRUTH_KEYS
from energymind_services.replay.app import Runner, StartIn, create_app

KEY = {"X-API-Key": "admin-k"}
LIVE = {"from": "2018-02-12T00:00", "to": "2018-11-19T00:00"}
BLOCKS = [{"block": 3, "from": "2018-02-12T00:00", "to": "2018-02-26T00:00"},
          {"block": 9, "from": "2018-05-07T00:00", "to": "2018-05-21T00:00"},
          {"block": 16, "from": "2018-08-13T00:00", "to": "2018-08-27T00:00"},
          {"block": 22, "from": "2018-11-05T00:00", "to": "2018-11-19T00:00"}]
# a catalogue entry as the manifest stores it, with extra keys a careless writer might add: none may reach the HTTP side
CATALOGUE = [{"id": "S1", "tier": "easy", "house": "house_01", "title": "Easy: x", "description": "d1",
              "stream_start": "2018-08-26T13:00:00+01:00", "expected_family": "physical_event",
              "expected_action_ids": ["dispatch_crew"], "window": {"start": "a", "end": "b"}, "labels": ["outage"]},
             {"id": "S2", "tier": "easy", "house": "house_02", "title": "Easy: y", "description": "d2",
              "stream_start": "2018-11-08T11:00:00+01:00"},
             {"id": "S4", "tier": "medium", "house": None, "title": "Medium: z", "description": "d4",
              "stream_start": "2018-08-25T14:00:00+01:00"}]
HOUSES = [{"house_id": "house_01", "type": "B", "tier": "easy", "primary_scenario": "S1"},
          {"house_id": "house_06", "type": "B", "tier": "control", "primary_scenario": None}]


class Recording:
    def __init__(self):
        self.starts, self.nodes = [], []

    def clock_mode(self, start, end, nodes=None, should_stop=None, on_progress=None, injections=None):
        self.starts.append((str(start), str(end)))
        self.nodes.append(nodes)
        while not should_stop():
            time.sleep(0.01)
        return []


def wait(cond, timeout=5.0):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        time.sleep(0.01)
    return cond()


def runner(d=None, seed=1, **kw) -> Runner:
    kw = {"blocks": BLOCKS, "catalogue": lambda: CATALOGUE, "houses": lambda: HOUSES, **kw}
    return Runner(lambda: d or Recording(), live_range=LIVE, rng=random.Random(seed), **kw)


def client(monkeypatch, d=None, **kw) -> TestClient:
    monkeypatch.setenv("EMS_ADMIN_KEY", "admin-k")
    return TestClient(create_app(driver_factory=lambda: d or Recording(), live_range=LIVE,
                                 **{"blocks": BLOCKS, "catalogue": lambda: CATALOGUE, "houses": lambda: HOUSES, **kw}))


# ------------------------------------------------------------------------------------- start at a scenario
def test_a_scenario_starts_a_few_steps_before_its_window_and_runs_to_the_end_of_its_block():
    d = Recording()
    r = runner(d)
    r.start(StartIn(scenario="S1"))
    assert wait(lambda: d.starts)
    start, end = (pd.Timestamp(x) for x in d.starts[0])
    assert start == pd.Timestamp("2018-08-26 13:00") and start.tz is None          # local wall time, as the stream's clock
    assert end == pd.Timestamp("2018-08-27 00:00")                                  # the block holding it (block 16)
    assert r.status()["range"]["scenario"] == "S1"
    r.stop()


def test_a_scenario_run_is_not_the_endless_live_stream():
    d = Recording()
    r = runner(d)
    r.start(StartIn(scenario="S2"))
    assert wait(lambda: d.starts)
    assert r._from_live_range is False                       # at the end of its block it ends: it does not restart at random
    assert pd.Timestamp(d.starts[0][1]) == pd.Timestamp("2018-11-19 00:00")
    r.stop()


def test_an_unknown_scenario_is_refused_by_name(monkeypatch):
    c = client(monkeypatch)
    r = c.post("/v1/replay/start", json={"scenario": "S99"}, headers=KEY)
    assert r.status_code == 404 and "S99" in r.json()["detail"]
    assert c.get("/v1/replay", headers=KEY).json()["state"] == "idle"


def test_a_scenario_and_a_range_together_are_refused(monkeypatch):
    c = client(monkeypatch)
    r = c.post("/v1/replay/start", json={"scenario": "S1", "from": "2018-02-12T00:00", "to": "2018-02-13T00:00"}, headers=KEY)
    assert r.status_code == 422 and "not both" in r.json()["detail"]


def test_a_dataset_without_scenarios_refuses_a_scenario_start(monkeypatch):
    c = client(monkeypatch, catalogue=lambda: [])
    assert c.post("/v1/replay/start", json={"scenario": "S1"}, headers=KEY).status_code == 422


def test_the_scenario_start_reads_only_the_catalogue_never_the_truth():
    seen = []

    def spy():
        seen.append("catalogue")
        return CATALOGUE
    d = Recording()
    r = runner(d, catalogue=spy)
    r.start(StartIn(scenario="S4"))
    assert wait(lambda: d.starts) and seen
    assert pd.Timestamp(d.starts[0][0]) == pd.Timestamp("2018-08-25 14:00")
    r.stop()


# ------------------------------------------------------------------------ default behaviour, now with blocks
def test_the_default_start_is_inside_one_block_and_ends_with_it():
    for seed in range(8):
        d = Recording()
        r = runner(d, seed=seed)
        r.start(StartIn())
        assert wait(lambda: d.starts)
        a, b = (pd.Timestamp(x) for x in d.starts[0])
        blk = next(x for x in BLOCKS if pd.Timestamp(x["from"]) <= a < pd.Timestamp(x["to"]))
        assert b == pd.Timestamp(blk["to"]) and (b - a) >= pd.Timedelta(hours=48) and r._from_live_range is True
        r.stop()
        assert wait(lambda: r.status()["state"] in ("stopped", "done"))


def test_random_starts_cover_more_than_one_block():
    r = runner(seed=3)
    starts = [pd.Timestamp(r.random_start()) for _ in range(40)]
    blocks = {next(x["block"] for x in BLOCKS if pd.Timestamp(x["from"]) <= a < pd.Timestamp(x["to"])) for a in starts}
    assert len(blocks) >= 3


def test_without_blocks_nothing_changes():
    r = Runner(lambda: Recording(), live_range={"from": "2018-02-12T00:00", "to": "2018-02-26T00:00"}, rng=random.Random(1))
    a = pd.Timestamp(r.random_start())
    assert pd.Timestamp("2018-02-12") <= a <= pd.Timestamp("2018-02-24")


# --------------------------------------------------------------------- the catalogue without its truth
def test_the_catalogue_endpoint_carries_only_the_public_keys_even_if_the_stored_entry_has_more(monkeypatch):
    c = client(monkeypatch)
    out = c.get("/v1/replay/scenarios", headers=KEY).json()
    assert [s["id"] for s in out] == ["S1", "S2", "S4"]
    for s in out:
        assert set(s) == set(PUBLIC_KEYS) and not (set(s) & TRUTH_KEYS)
    blob = json.dumps(out)
    for leak in ("expected", "dispatch_crew", "stream_start", "window", "labels", "outage", "physical_event"):
        assert leak not in blob
    assert out[2]["house"] is None                                                    # feeder-wide: no house


def test_the_houses_endpoint_gives_tier_and_type_only(monkeypatch):
    out = client(monkeypatch).get("/v1/replay/houses", headers=KEY).json()
    assert out == [{"house_id": "house_01", "tier": "easy", "type": "B"}, {"house_id": "house_06", "tier": "control", "type": "B"}]


def test_scenarios_and_houses_are_404_on_a_dataset_that_has_none(monkeypatch):
    c = client(monkeypatch, catalogue=lambda: [], houses=lambda: [])
    assert c.get("/v1/replay/scenarios", headers=KEY).status_code == 404
    assert c.get("/v1/replay/houses", headers=KEY).status_code == 404


def test_the_new_endpoints_need_the_admin_key(monkeypatch):
    c = client(monkeypatch)
    for path in ("/v1/replay/scenarios", "/v1/replay/houses"):
        assert c.get(path).status_code in (401, 403)
        assert c.get(path, headers={"X-API-Key": "wrong"}).status_code in (401, 403)


def test_the_default_app_without_a_database_reads_nothing_at_creation(monkeypatch):
    """create_app() with no injection must not touch PostgreSQL until a scenario endpoint is asked (the v4 stack has none)."""
    monkeypatch.setenv("EMS_ADMIN_KEY", "admin-k")
    monkeypatch.setenv("EMS_DATASET_CONFIG", "configs/dataset_v4.yaml")
    from energymind_services.settings import load_dataset_config
    load_dataset_config.cache_clear()
    try:
        c = TestClient(create_app())
        assert c.get("/healthz").status_code == 200
        assert c.get("/v1/replay/scenarios", headers=KEY).status_code == 404       # v4 declares no scenarios
        assert c.get("/v1/replay/houses", headers=KEY).status_code == 404
    finally:
        load_dataset_config.cache_clear()
