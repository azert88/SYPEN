# SYPEN (EnergyMind Tunisia): the trust layer (TSYP14 Phase 2)

An AI that stands between a smart-metered low-voltage feeder and any automated action on it. **Our detector** flags a
reading from the raw meter data; an **LLM agent** (Groq, `openai/gpt-oss-120b`) investigates it by choosing tools over
the grid graph, the readings, the physical laws of the feeder and reviewed past cases; a **versioned policy**, never the
model, decides what may run; an **operator** approves, rejects or questions the agent. Every step is in a hash-chained
audit log.

## Start it

You need **Windows with [Python 3.14](https://www.python.org/downloads/), [Docker Desktop](https://www.docker.com/products/docker-desktop/)
(running) and git**, about 5 GB of disk, and a free Groq API key (https://console.groq.com/keys).

```powershell
git clone https://github.com/azert88/SYPEN.git
cd SYPEN
powershell -ExecutionPolicy Bypass -File scripts\up.ps1
```

(Linux / macOS: `scripts/up.sh`.) The first run installs the packages, unpacks the dataset that ships with the repository
(`services/data-v4.tar.xz`, with the calibration learned on it), asks once for your Groq key (stored in `.env`, never
printed; press Enter to run without the model), starts the databases and every service, and opens
**http://127.0.0.1:8000/platform**. Later runs start in about a minute; Ctrl+C stops it. `scripts\demo.ps1` is the same
platform with a faster clock, for a demo.

**Sign in** with a key from `agent/.stack.env` (generated on your machine the first time): `OPERATOR_KEY` (STEG operator),
`CUSTOMER_KEY_1` to `_3` (clients: House 01, House 02 with solar and battery, House 03), `TECH_MANAGER_KEY` (technical manager).

More model capacity: list several Groq keys in `.env` as `GROQ_API_KEYS=key1,key2,...` (one per account you are
allowed to pool). The agent gives each call to a key with budget left; a key Groq reports as spent rests until its
retry-after while the call moves on. The budget bar shows the pooled budget; its tooltip lists each key by its last
four characters.

A fresh clone is never empty: finished investigations recorded on this platform (`demo/store`, 26 November 2026) are
copied in the first time, and the footer says so. The live stream then starts on a test block of the dataset (data the
detector never trained on), and **Try it** lets you break a meter yourself and watch the detector and the agent handle it.

## The four challenge goals, and where the platform answers them

| Goal | What we built | Where to see it |
|---|---|---|
| 1. Anomaly and bias detection | XGBoost on 148 leakage-audited causal features from raw meter, transformer and reference readings (a second meter, a roof sensor), 14 anomaly types reported as 11 ([why XGBoost](docs/report/why-xgboost.md)), scored live every 15 minutes; the agent tells a real grid event from a measurement problem with the feeder's physics (18 laws, 10 checks, one of them the house's second meter) | Live: the feeder and the detected queue; Results: the detector on held-out blocks |
| 2. Confidence and explainability | The model's probability and SHAP reasons on every verdict; the agent's explanation checked claim by claim against the evidence; a hash-chained audit trail | Live: the verdict, the agent's turns, the audit trail |
| 3. Human-AI escalation | The model proposes, the evidence confirms, people decide what matters: a meter fault confirmed by a check closes alone with a reversible flag; a physical cause, a disagreement between the model and the evidence, or causes still open go to a person, whose approved inspection comes back (simulated) and closes the case. A deny-by-default policy decides every action | Live: the scoreline, "How it was settled", "You decide"; Results: the live scorecard |
| 4. Shared learning | Reviewed cases become cards other sites retrieve as hints, never proof; raw readings never leave the house | Noosphere page |

Numbered markers on the platform open each goal's card; **Guide** walks through the page in five steps.

## The three spaces

- **STEG operator**: the live neighbourhood (Tunis, feeder FDR-1; other regions are drawn but carry no live data),
  cases with one *Your decision* panel (approve, reject, propose another cause, ask the agent), work orders (visits
  waiting for approval are approved there in one click), Noosphere (approve decided anomalies, then publish), client
  requests, history, test lab.
- **Technical manager**: the security and pipeline view.
- **Client** (a key bound to one house): alerts on their home with the agent's diagnosis, requests to STEG, declared
  equipment, a weekly report, and the authorisation that lets STEG view their consumption (a refusal is enforced on the
  server). See [the client space](docs/report/client-space.md).

**Which alarms open a case.** A house's alarm opens a case only once it is flagged for 2 steps (30 min) and its shown
confidence reaches 15 %; the case opens on its most confident step. Chosen on the validation blocks, checked once on the
test blocks: cases that are real 42 % -> 67 %, faults caught 82 -> 79 of 85 (`services/configs/detector_runtime.yaml`,
`stream:`). The model is untouched and still receives the 28 days before each step.

## Measured

- **Detector (v4)**, on the dataset's four test blocks (13 houses, 69,888 steps, labels opened after scoring, by our
  own streaming runtime): macro F1 0.67 over the 14 types (0.66 measured on validation while it was tuned), alarm
  precision 0.79, step recall 0.85, 87 % of events found, 0.89 false alarms per house-day. It raised an alarm on 181
  of the 404 hard-negative windows (normal events made to look like faults): the reason the trust layer exists.
  Leakage audit: 0 suspect features (the duration features and, for battery charge failures, the PV-against-roof-
  sensor ratio are expected by definition; the latter is a dataset assumption: v4 injects a charge failure as PV the
  inverter no longer harvests). `results/detector/v4_test.json`
- **The second meter** (`check_meter_agreement`, v4 study on labelled events): it disagreed with the main meter on 14 of
  18 definite tampering windows and 23 of 25 frozen or dropped-out ones, never under 48 outages; it also disagreed on
  33 of 339 definite no-fault windows, so it weighs the evidence and rules out only an outage.
  `results/services/check_power_v4.json`
- **Agent with policy vs the Phase 1 rule** (v3, 26 November), same verdicts (5 events, free model tier): wrong automatic repairs 0 vs 1,
  true cause never ruled out, kept open in every event, backed by evidence in 67 %. `results/agent/ml_impact_agent.json`
- **Cost**: about 33k model tokens and 8 calls per investigation; the free tier (200k tokens a day) allows about
  5 investigations a day. `results/agent/running_cost.json`

## What is where

| Folder | What it is |
|---|---|
| `agent/` | The agent: `harness/` (Groq client and rate limiter, tools, case file, agent loop), `engine/` (one checkpointed agent turn per step, policy, approvals, executor), `service/` (HTTP API and the platform), `configs/` (`agent.yaml`, `policy.yaml`, `reasoning.yaml`, the measured `law_power.yaml` / `check_power.yaml`) |
| `physics/` | The physical-law engine (L1-L18) on any node context |
| `knowledge/` | The Neo4j grid graph and the Qdrant case index (multilingual-e5) |
| `services/` | Measurement store, checks, case library, approvals, the detector runtime (`raw_stream`), Try it (`replay/tryit.py`, `detector/injector.py`), benchmarks |
| `contracts/` | The typed messages every part speaks |
| `detector/bundle_v4/` | Our detector (v4, the platform's): model exported without pickle, feature code, SHAP/LIME, leakage audit |
| `detector/bundle/` | The v3 detector, kept: `services/configs/dataset_v3.yaml` runs it |
| `detector/training/` | How the detector was trained and how the anomalies were injected (`scripts/02_inject.py`, `inject_lib.py`) |
| `docs/ml/` | Reports: injection method, injection validation, benchmark, explainability, leakage audit |
| `demo/store/` | Finished investigations recorded on this platform, copied into an empty stack |
| `results/` | Every measured number the platform shows |
| `compose.yaml` | Neo4j, Qdrant, PostgreSQL |

The dataset (v4: 13 houses of a SimBench rural feeder adapted to Tunisia, 2018 at 15 minutes, 544 injected faults and
454 hard negatives, i.e. normal events made to look like faults, a second meter on every house and a roof sensor on
the PV houses, train/validation/test by 14-day blocks) ships as `services/data-v4.tar.xz`; `scripts/up.ps1` unpacks it
into `services/data/v4` (built by `energymind_services.data.v4_setup`). The clean view the calibration learns on takes the clean
folder's 9 grid-only houses; its 4 PV houses come from another simulation (up to 14 kW of PV on a 5 kWp roof), so
those houses and the transformer use v4's measured series and calibration never samples the spans their injected
events touch. v3 stays loadable (`dataset_v3.yaml`, its own detector).

## How the agent works

Every house is scored by the detector at every step of the feeder clock; its verdict shows on the house, live.

1. A verdict (or a broken physical law) opens an incident; the engine validates it and reads the node's context.
   The detector's suspected fault (e.g. a frozen meter) is given to the agent as a **lead**, with the check that tests
   it (`frozen_run`, `replay_match`, `noise_level`, `phase_balance`). A lead is never evidence: the label rules
   nothing out. On v4 every house also has a second, independent meter: `check_meter_agreement` compares it with the
   main meter (a real event moves both, a fault of the main meter moves it alone).
2. **Investigate**: each step is one model turn. The model reads the case file (incident, causes with the evidence
   applied so far, tool results, budget) and calls a tool: `get_node_context`, `explore_grid`, `get_measurements`,
   `evaluate_laws`, `run_check`, `simulate_hypothesis`, `search_cases`, `get_explanation`, `note`, or
   `submit_proposal`. Tool results move causes only through study-backed rules (each measured on the dataset's
   labelled events); text never does.
   If the agent submits while a check it has could still rule out an open cause, it is sent back once to run it.
3. **Propose**: the explanation must pass the claim checker (every number and id from the evidence); one repair turn,
   else the template. A recommended action is kept only if the evidence allows it, and may only be more cautious.
4. **Policy** decides per action; **a person** decides the rest, or asks the agent a question. A meter fault the
   lead's check **confirmed** closes with the reversible flag alone and becomes a candidate card; a check that
   **contradicts** the model sends the case to a person.
5. **Inspection (simulated)**: an approved inspection is answered after a short delay by the inspection service, which
   plays the inspector: it finds what is really wrong with that house in that case's window (the visitor's injection
   for Try it, else the dataset's fault label). The finding closes the case, says whether it confirms the agent, and
   becomes a card marked "from a simulated inspection". **It can never reach the investigation**: the labels are read
   only by that service, the agent never calls it, the agent's conclusion is in the audit before the ticket opens, and
   a test (`agent/tests/test_truth_never_reaches_the_agent.py`) guards it. Because the live range replays the same two
   weeks, a published simulated-inspection card comes from the dataset's answer key; cards are hints, never evidence.
6. No model key, or the quota spent: the case ends "agent could not conclude", readings flagged and an inspection
   requested, the reason shown.

## Weighing the evidence, and where the idea comes from

Every case carries a probability per cause (shown on the case page as estimates): it starts from the detector's own
per-cause probabilities and is updated by every check and law answer with how often that answer was measured under
each cause in our studies on the dataset's labelled events (`agent/configs/check_power.yaml`, `law_power.yaml`). The
agent is told which check would tell it the most. A frozen or dropped-out meter, or replayed data, closes alone with
the reversible flag when the weighed evidence reaches the measured threshold and the check/law answers raised it above
the detector's own start; everything else goes to a person. The threshold is measured on events the detector never
trained on (`results/agent/belief_calibration.json`). On v3 it was 0.99 (21 closures, none wrong). On v4 the replay
includes the hard negatives, and at every threshold about 4 in 10 automatic closures would be wrong (14 at 0.99, 6
wrong): planned comms maintenance reads as a dropped-out meter, a cloud passage as replayed data; even counting comms
maintenance as a real dropout, 2 of 10 would be wrong. So on v4 nothing closes on the weighing
alone (close_min 1.0): the estimate is shown and a person decides. A check that confirms the model's suspect still
closes a meter fault with the reversible flag. Every rule that rules a cause out was re-audited on v4's labelled
events: `not_frozen` no longer rules a frozen meter out (seen 21 times under one), and the second meter's disagreement
now rules an outage out; `neighbours_moved` and `upstream_moved` no longer rule a frozen meter out.

### Inspiration (for the pitch)

- Sequential diagnosis by value of information: Kalagnanam and Henrion, *A Comparison of Decision Analysis and Expert
  Rules for Sequential Diagnosis*, https://arxiv.org/pdf/1304.2362
- Information-value fault diagnosis of a train door system, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7412218/
- Multistage decision optimisation for aircraft preflight dispatch (test sequencing and stopping),
  https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7209814
- Dayanik, Goulding and Poor, *Bayesian sequential change diagnosis*, https://arxiv.org/pdf/0710.4847
- Wahl and Sheppard, extracting decision trees from diagnostic Bayesian networks (stopping criteria),
  https://www.cs.montana.edu/sheppard/pubs/phm-2010.pdf
- Diagnosing root causes of anomalous AMI (smart-meter) information, routing by likelihood to automation or review,
  https://patents.google.com/patent/US11067618
- Analysis of smart meter data based on frequency content (confidence-gated human review),
  https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10690512
- Actionable alerting and diagnostics for water metering (human-in-the-loop learning),
  https://patents.google.com/patent/US11803778
- A review of smart meter data analytics, https://arxiv.org/pdf/1802.04117

## Tests

```powershell
.venv\Scripts\python -m pytest services\tests physics\tests -q
```

```powershell
cd agent; ..\.venv\Scripts\python -m pytest tests -q --ignore=tests/test_live_groq.py --ignore=tests/test_groq_live.py
```

## Credits

The detector, its training and injection code, the reports in `docs/ml` and the datasets were built by our ML
teammate (v4: the improved XGBoost `improve_xgb` and the `dtstfinal` dataset). The
platform runs their feature code unchanged, exports their model's weights to xgboost's own format, and measures it with
its own scripts (`services/tests/test_v4_bundle.py` pins that the exported model gives their probabilities).
