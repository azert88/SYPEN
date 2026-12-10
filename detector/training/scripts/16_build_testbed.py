"""Step 16 - Build the jury testbed: easy / medium / hard houses from the v4 TEST blocks, with its truth key.

    python detector/training/scripts/16_build_testbed.py [--v4 services/data/v4] [--ml-events <dtstfinal>/data/02_injected/events.csv]
                                                         [--out services/data/testbed] [--seed 1405]

What it does (the logic lives in services/energymind_services/data/testbed.py, so the services' tests cover it):
  * keeps ONLY the v4 test blocks (3, 9, 16, 22: data the detector never trained on) plus the 28 days of history
    before each, so every step can be judged from what came before it;
  * chooses eight scenarios (S1-S8) from v4's own events by their measured difficulty (the ML owner's events.csv:
    difficulty / amplitude / snr_est; without it, the amplitude is read from the event parameters, same picks), with
    no two windows starting less than testbed.MIN_SCENARIO_GAP apart: about ONE scenario a week over the 8 test weeks;
  * removes every other v4 FAULT by replacing the house's rows with v4's clean folder (same timestamps), so the rest of
    the time is normal life. Why one a week: meter faults are about 1 % of a fleet a year (Sensus, Duffner), STEG's
    illegal consumption is about 7 % of its production (7,741 fraud cases in 2015), LV transformer failures cluster in
    summer heat and the 21:00-midnight peak; for 13 houses the natural rate is far below one a week, so one a week is a
    compressed but plausible DEMO schedule, not a measured rate. Hard negatives (clouds, holidays) stay. Faults the
    clean folder cannot remove (PV houses, real grid / equipment events: its clean view there is the measured series)
    stay, marked in the truth, and are counted in the manifest (`cleaned_events`) and printed below;
  * injects what v4 does not hold into a COPY of the readings, with a fixed seed: S8's falsified replay inside a holiday
    absence. The clean calibration slice (v4's 3_clean_data_without_anomalies) is never touched;
  * writes readings / boundary / houses / events / scenarios / manifest (content hash) for scripts/db/load_testbed.py.

Why S6's shading is not injected: inject_lib.apply_events re-runs the physical dispatch and power flow, which needs
v4's physical baseline (01_physical_baseline), a build product that is not part of the v4 delivery. The measurement
faults do not need it: the replay re-sends recorded readings exactly as inject_lib's step 5 does (`src[t] = src[t - lag]`);
this script checks that the channel list it uses is inject_lib's own (METER_CH).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "services"))
sys.path.insert(0, str(HERE))

from energymind_services.data import testbed as tb          # noqa: E402


def default_v4() -> Path:
    for cand in (os.environ.get("EMS_DATA_ROOT"), REPO / "services" / "data" / "v4"):
        if cand and (Path(cand) / "house_inventory.csv").exists():
            return Path(cand)
    raise SystemExit("v4 dataset not found: pass --v4 <services/data/v4> (laid out by energymind_services.data.v4_setup)")


def default_ml_events() -> Path | None:
    root = os.environ.get("EM_V4_DATASET")           # up.ps1's dtstfinal\data
    p = Path(root) / "02_injected" / "events.csv" if root else None
    return p if p and p.exists() else None


def check_against_inject_lib() -> str:
    """The channels the replay re-sends are inject_lib's own. inject_lib is the injection engine of steps 02/03; importing
    it also runs common.py (it creates the build folders next to the scripts), which is how every script here starts."""
    try:
        import inject_lib
    except Exception as exc:                     # noqa: BLE001 - reported, not hidden: the parity check did not run
        return f"inject_lib not importable here ({type(exc).__name__}); channel parity NOT checked"
    if tuple(inject_lib.METER_CH) != tb.METER_CHANNELS:
        raise SystemExit("the testbed's meter channels differ from inject_lib.METER_CH: fix testbed.py before building")
    return "inject_lib METER_CH == testbed.METER_CHANNELS"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v4", type=Path, default=None)
    ap.add_argument("--ml-events", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=tb.SEED)
    a = ap.parse_args()
    v4 = a.v4 or default_v4()
    ml = a.ml_events or default_ml_events()
    out = a.out or v4.parent / "testbed"
    print(check_against_inject_lib())
    print(f"v4: {v4}\nML events (difficulty): {ml if ml else 'not found, amplitude read from the event parameters'}")
    bed = tb.build(v4, ml_events=ml, seed=a.seed)
    folder = tb.write(bed, out)
    print(f"wrote {folder}\n  rows {bed.manifest['rows']}  houses {len(bed.manifest['houses'])}  "
          f"steps/house {bed.manifest['steps_per_house']}  hash {bed.manifest['content_hash'][:16]}")
    print("\nscenario  tier    house(s)                 window (data time)")
    for s in bed.scenarios:
        print(f"{s['id']:9s} {s['tier']:7s} {','.join(s['houses']) or 'feeder':24s} {s['window']['start']} .. {s['window']['end']}")
    c, r = bed.manifest["cleaned_events"], bed.manifest["rate"]
    print(f"\nrate: {r['scenarios']} scenarios over {r['test_weeks']} test weeks = {r['scenarios_per_week']} a week; "
          f"windows start >= {r['min_gap_achieved_days']} days apart (rule {r['min_gap_rule_days']})")
    print(f"background faults: {len(c['removed_event_ids'])} events removed ({c['removed_event_house_pairs']} event-houses); "
          f"kept {len(c['kept_event_ids'])} events: {c['kept_event_house_pairs']}; scenario conflicts {c['kept_scenario_conflicts']}")
    print(f"boundary jumps (relative step across a replaced edge vs between ordinary steps): {c['boundary_jump']}")
    print("\nhouse     type tier     scenario\n" + "\n".join(
        f"{r.house_id:9s} {r.type:4s} {r.tier:8s} {r.primary_scenario or ''}" for r in bed.houses.itertuples()))


if __name__ == "__main__":
    main()
