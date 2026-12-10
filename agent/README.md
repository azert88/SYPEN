# energymind-agent

The agentic layer of EnergyMind Tunisia: a **bounded, durable, evidence-first investigator** between the detector and
the grid. It turns an uncertain verdict into a proposal backed by independent physical evidence, in at most 3 checks. It
never decides authority (the versioned policy does), never changes the detector's label or confidence, and logs every step
in a replayable hash chain.

```
verdict ─► validate ─► plan ⇄ act ─► simulate ─► retrieve ─► propose ─► policy ─► dispatch ─► (human) ─► done ─► outcome ─► case card
            scope,      ≤3 checks     supports    cases are    built in    per action,  idempotent,   approvals,          reviewed,
            grid ctx,   via gateway   only        hints only   code        deny default reversible    expiry              reduced
            hypotheses
```

| Read | For |
|---|---|
| [docs/layer/AGENT_LAYER_REPORT.md](../../docs/layer/AGENT_LAYER_REPORT.md) | what it guarantees, design decisions, safety case, threat model, measured results, limits |
| [docs/layer/GUIDE.md](../../docs/layer/GUIDE.md) | install, start, the console, the structured test inputs, the tests, the benchmark |
| [docs/layer/RUNBOOK.md](../../docs/layer/RUNBOOK.md) | probes, metrics, backup/restore, incidents |
| [docs/integration/DOCKER_SETUP.md](../../docs/integration/DOCKER_SETUP.md) | Docker on Windows from zero |

## Quick start

```powershell
python -m venv .venv; .venv\Scripts\pip install -e ..\..\contracts -e ".[dev]"
.venv\Scripts\python -m pytest tests -q -m "not live"
.venv\Scripts\python scripts\run_stack.py                       # whole layer on real data (services set up first: GUIDE §2)
# console: http://127.0.0.1:8000/console   key: TESTBENCH_KEY in .stack.env
```

## Measured on real data (2026-11-11, `../../results/stand-ins/agent_eval_real.json`)

One week of alerts from a stand-in detector on the published feeder, with physically consistent injected incidents:

| | Phase 1 rule | agent |
|---|---|---|
| automatic repairs that were wrong (real events, false alarms) | 40 | **0** |
| automatic repairs that were right | 7 | 0 |
| true cause family kept open | – | 100 % |
| human needed (real incidents / false alarms) | 56 % / 40 % | 94 % / 95 % |
| same, with partial, identity-only or no node context | – | 0 wrong repairs, 100 % kept, no alert without a proposal |

Safety bought with human workload; the reasons and the next steps are in the report §8.4 and §10 (measured cause: one transformer meter for 13 houses cannot separate a power-meter fault from a real load change). These are results on our
generators with a stand-in detector, not field performance.
