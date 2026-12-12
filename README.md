<div align="center">

<img src="docs/images/hero.jpg" alt="SYPEN: the model proposes, the evidence confirms, people decide." width="100%">

# SYPEN · EnergyMind Tunisia

### The trust layer between smart-meter data and automated action

**The model proposes. The evidence confirms. People decide what matters.**

![IEEE TSYP14](https://img.shields.io/badge/IEEE-TSYP14_Technical_Challenge-00629B)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-platform-000000?logo=nextdotjs)
![XGBoost](https://img.shields.io/badge/XGBoost-detector-EB5E28)
![LangGraph](https://img.shields.io/badge/LangGraph-AI_agent-1C3C3C)
![Docker](https://img.shields.io/badge/Docker-one_command-2496ED?logo=docker&logoColor=white)

[**Watch the 3-minute demo**](docs/video/sypen-4-goals.mp4) ·
[**Run it**](#run-it-in-one-command) ·
[**The four goals**](#the-four-challenge-goals) ·
[**Results**](#results-measured) ·
[**Reports**](#reports)

</div>

---

## The problem

A smart meter suddenly reads zero. **Is the house without power, or is the meter lying?**

- If it is a **real outage** and we ignore it, a family stays in the dark.
- If it is a **broken sensor** and we believe it, a crew drives out for nothing.
- If it is a **falsified reading** and we correct it automatically, the fraud disappears.

The same number calls for three opposite responses. As Tunisia's grid adds solar roofs, smart meters and connected devices,
the question is no longer only *"does the AI predict well?"* but **"can it be trusted, and who decides when it is wrong?"**

## Our answer

**SYPEN never acts on an alarm it has not checked.** It watches a smart-metered neighbourhood, and treats every alarm the
way a good engineer would: suspect it, test it against the physics of the grid, explain it, and ask a person when it matters.

```mermaid
flowchart LR
    A["<b>Meters</b><br/>13 houses,<br/>every 15 min"] --> B["<b>1 · Detect</b><br/>XGBoost flags<br/>and says why"]
    B --> C["<b>2 · Investigate</b><br/>AI agent tests it with<br/>physics, neighbours,<br/>second meter"]
    C --> D{"<b>3 · Policy</b><br/>who may<br/>decide?"}
    D -- "safe, reversible<br/>or a check" --> E["AI acts alone"]
    D -- "repairs, customers,<br/>equipment" --> F["A person decides"]
    E --> G["<b>4 · Noosphere</b><br/>the approved lesson is shared,<br/>never the readings"]
    F --> G
    G -. "a hint for the<br/>next case" .-> C
```

<p align="center"><img src="docs/images/live.jpg" alt="The operator's live view of the neighbourhood" width="90%"><br>
<em>The operator's live view: one transformer, 13 houses, and what the AI is checking right now.</em></p>

## Why it is different

| Usual anomaly detection | SYPEN |
|---|---|
| Raises an alarm and stops there | **Investigates each case**, using up to 11 checks and 16 physical laws of the grid |
| Gives a score | **Gives a reason** in plain words, plus the SHAP values behind the alarm |
| Lets the AI's text be believed | **Checks the AI's explanation**: a number or claim with no evidence behind it is rejected |
| Always answers | **Says "I don't know"**: when the evidence cannot decide, it does not guess |
| Trusts the model, or ignores it | **Guards against both**: over-trust and under-trust each have a rule |
| Keeps its knowledge, or centralises your data | **Shares the lesson, sealed and anonymous**. Readings never leave the site |

## The four challenge goals

### Goal 1 · Anomaly and bias detection

An **XGBoost** model reads voltage, current and power from every meter through 148 features that use only the past, and
reports **11 anomaly types**:

| Family | What it finds | The right response |
|---|---|---|
| **Real grid event** | Outage, sustained undervoltage, transformer overload | Act on the grid |
| **Equipment failure** | Battery charge or discharge failure, shaded solar panels | Tell the customer |
| **Data problem** | Frozen meter, missing data, biased, drifting or noisy sensor | Protect the data |
| **Falsified reading** | Under-reported consumption, replayed old data | A person checks, without accusing |

Telling a *real event* from a *data problem* is where the agent comes in. One simple idea does a lot of work: each house has
a **second meter**. A real event moves both; a faulty meter moves alone.

### Goal 2 · Confidence and explainability

<p align="center"><img src="docs/images/case.jpg" alt="A case explained in plain words" width="90%"><br>
<em>The detector was 99.7 % sure. The checks could not confirm it, so the agent said so, and a person decided.</em></p>

Every case states **what raised the alarm, what is not normal, what was checked, what it could be, and what happens now**.

<p align="center"><img src="docs/images/investigation.jpg" alt="The AI agent investigating a house step by step" width="90%"><br>
<em>Nothing is hidden: follow the agent's reasoning, live, as causes are supported or ruled out.</em></p>

Every step goes into a **hash-chained audit log**: what was detected, concluded and done, and why. Any change to it shows.

### Goal 3 · Human-AI escalation and governance

A versioned policy decides, **never the AI model**. It is deny-by-default: what is not allowed is refused.

| The AI may do alone | A person must approve |
|---|---|
| Flag a suspicious reading (the original is always kept) | Send a repair crew |
| Set aside a bad channel, if confidence is high enough | Notify customers |
| Send a technician to look (can be cancelled) | Restart or recalibrate a meter |
| Ask STEG to check seals or a bill (can be cancelled) | Disconnect a load, or relieve a transformer |

- **Against over-trust:** if the model is over 90 % sure but has a single source of evidence, a person checks any data repair.
- **Against under-trust:** if the same house is flagged three times with low confidence, an inspection is added.

The operator can **approve, reject, propose another cause, or ask the AI to explain itself**, from one panel.

### Goal 4 · Shared learning across the Noosphere

<p align="center"><img src="docs/images/noosphere.jpg" alt="The Noosphere: one site learns, every site knows" width="90%"><br>
<em>One site learns. Every site knows. The readings it came from never leave home.</em></p>

| What travels | What never leaves |
|---|---|
| The confirmed cause | Meter readings, which reveal when people are home |
| The checks that proved it | House identities and addresses |
| A rounded signature of the case | Operator decisions and the audit trail |

Every lesson is **approved by a person**, **made anonymous** (at least 3 houses or sites must match), **signed** (Ed25519) and
**encrypted** for the sites chosen (AES-256-GCM). A tampered lesson is blocked and raises a security alert. The design goes
beyond the brief: the sharing is built and working, with the receiving sites simulated.

## One platform, three spaces

<table>
<tr>
<td width="50%"><img src="docs/images/tunisia.jpg" alt="Operator space"><br><b>STEG operator</b>: from the map of Tunisia down to one house. Cases, decisions, work orders.</td>
<td width="50%"><img src="docs/images/customer.jpg" alt="Customer space"><br><b>Customer</b>: their own home only, alerts in plain words, and control over who sees their data.</td>
</tr>
<tr>
<td><img src="docs/images/customer-arabic.jpg" alt="Customer space in Arabic"><br><b>In three languages</b>: the customer space speaks English, French and Arabic.</td>
<td><img src="docs/images/security.jpg" alt="Technical manager space"><br><b>Technical manager</b>: shared-knowledge security, the ledger and measured results.</td>
</tr>
</table>

## Results, measured

Every figure comes from a script and is stored in [`results/`](results). The detector was tested on **728 house-days it never
trained on**, with normal events deliberately made to look like faults.

| | |
|---|---|
| **193 of 201** | anomaly events found (96 %) |
| **136 of 136** | grid events found: outages, undervoltages and overloads |
| **11 of 11** | falsified-reading events found |
| **79 %** precision, **84 %** recall | of alarms, for every 15-minute step |
| **0** | suspect features in the data-leakage audit |

**What the trust layer adds**

| | Without SYPEN | With SYPEN |
|---|---|---|
| Wrong automatic repairs, 324 simulated cases (rules only) | 24 | **0** |
| Opened cases that are real faults | 42 % | **67 %** |

How it reaches zero: when the evidence is not clear enough, SYPEN does not guess. **A person decides.**

**Where the detector is strongest**

| Anomaly | F1 score | Events found |
|---|---|---|
| Grid outage | **1.00** | 32 of 32 |
| Falsified replay (old data sent again) | **0.99** | 5 of 5 |
| Transformer overload | **0.91** | 52 of 52 |
| Sustained undervoltage | **0.87** | 52 of 52 |

Measured on a simulated Tunisian feeder, as the challenge allows. Scores for all 11 types, with false alarms, are in the
[full benchmark](docs/ml/EnergyMind_model_benchmark_final.pdf). **Next step:** a [12-week pilot](docs/report/pilot-plan.md) on a real feeder.

## Run it in one command

**You need:** Windows, [Python 3.14](https://www.python.org/downloads/), [Docker Desktop](https://www.docker.com/products/docker-desktop/)
(running), git, about 5 GB of disk, and a free [Groq API key](https://console.groq.com/keys) for the AI agent.

```powershell
git clone https://github.com/azert88/SYPEN.git
cd SYPEN
powershell -ExecutionPolicy Bypass -File scripts\up.ps1
```

The script installs everything, unpacks the dataset, asks once for your Groq key, and opens
**http://127.0.0.1:8000/platform**. Use `scripts\demo.ps1` for a faster clock during a demo, or `scripts/up.sh` on Linux and macOS.

**Sign in** with a key generated on your machine, in `agent/.stack.env`:

| Space | Key |
|---|---|
| STEG operator | `OPERATOR_KEY` |
| Technical manager | `TECH_MANAGER_KEY` |
| Customer | `CUSTOMER_KEY_1` (or `_2`, with solar and battery, or `_3`) |

**Try this first**

1. Sign in as the **operator** and watch the neighbourhood live.
2. Open **Test lab** and **break a meter yourself**. Watch the detector and the agent react.
3. Open the case, read the explanation, and **take the decision**.
4. Go to **Noosphere**, then approve and publish the lesson.

<details>
<summary><b>Run the tests</b> (more than 1,600 test functions)</summary>

```powershell
.venv\Scripts\python -m pytest services\tests physics\tests -q
cd agent; ..\.venv\Scripts\python -m pytest tests -q --ignore=tests/test_live_groq.py --ignore=tests/test_groq_live.py
```

</details>

## Inside the project

```mermaid
flowchart TB
    subgraph UI["Platform · Next.js"]
        O["Operator"] ~~~ M["Technical manager"] ~~~ C["Customer"]
    end
    subgraph AG["Agent service · FastAPI + LangGraph"]
        L["AI investigator<br/>(Groq, gpt-oss-120b)"] ~~~ P["Policy, approvals<br/>and audit"] ~~~ N["Noosphere vault"]
    end
    subgraph SV["Services"]
        DET["Detector<br/>XGBoost"] ~~~ PH["Physics laws<br/>and checks"] ~~~ DATA["Meter stream"]
    end
    subgraph DB["Databases · Docker"]
        NEO["Neo4j<br/>grid map"] ~~~ QD["Qdrant<br/>past cases"] ~~~ PG["PostgreSQL<br/>sealed lessons"]
    end
    UI --> AG --> SV --> DB
    AG --> DB
```

| Folder | What is inside | Goal |
|---|---|---|
| [`detector/`](detector) | Trained models, training code, anomaly injection | 1 |
| [`services/`](services) | Live meter stream, detector runtime, checks, approvals, dataset | 1, 2, 3 |
| [`physics/`](physics) | The physical laws of the grid | 2 |
| [`agent/`](agent) | The AI investigator, the policy, the API and the [web platform](agent/platform-web) | 2, 3 |
| [`knowledge/`](knowledge) | Grid map, past cases and the Noosphere vault | 4 |
| [`contracts/`](contracts) | The message formats all parts share | All |
| [`results/`](results) | The measured numbers | All |
| [`prototype/`](prototype/esp32_meter) | ESP32 physical prototype: on-board XGBoost reference meter | 1 |
| [`docs/`](docs), [`paper/`](paper) | Reports and research paper | All |

## Reports

| What the challenge asks for | Where it is |
|---|---|
| Complete workflow and escalation logic | [Workflow and escalation](docs/report/workflow-and-escalation.md) |
| Collective-defense and privacy design | [Privacy and cryptography](docs/report/privacy-and-cryptography.md) |
| How the anomalies were generated | [Injection method (PDF)](docs/ml/EnergyMind_anomaly_injection_method.pdf) · [code](detector/training/scripts/inject_lib.py) |
| Trained models and comparison | [Benchmark (PDF)](docs/ml/EnergyMind_model_benchmark_final.pdf) · [Why XGBoost](docs/report/why-xgboost.md) · [All models (PDF)](docs/ml/EnergyMind_model_benchmark_all_models.pdf) |
| Explainability (SHAP and LIME) | [Explainability study](docs/ml/explainability.md) |
| Business scope: model, deployment and cost | [Business model](docs/report/business-model.md) · [12-week pilot plan](docs/report/pilot-plan.md) · [Actions and their value](docs/report/actions-and-value.md) |
| Demo video | [3-minute demo](docs/video/sypen-4-goals.mp4) |
| Bonus research paper | [Paper (PDF)](paper/main.pdf) |

For engineers: [technical notes](docs/report/technical-notes.md) · [all reports](docs/REPORTS.md)
## Physical prototype

<p align="center"><img src="prototype/esp32_meter/docs/prototype.png" alt="SYPEN physical prototype: a model house with an ESP32, an INA219 meter, a fan motor, an LCD, an OLED, a button, an LED and a buzzer" width="80%"><br>
<em>A 5 V model house. An ESP32 runs three XGBoost models that predict, from the voltage alone, what the meter should read. Press the button and the meter reports three times the real consumption: the alarm fires.</em></p>

Details, training data and results: [`prototype/esp32_meter`](prototype/esp32_meter).

## From prototype to the grid

The software is built from open-source parts and the whole stack runs on one laptop. The proposed path is a **12-week pilot on one STEG feeder**: first
in shadow mode, where the AI only observes, then with its reversible actions switched on.

| Cost driver | What we know |
|---|---|
| Hardware | One small server (about 4 vCPU, 16 GB, estimated); the prototype uses meter data only |
| AI model | About 33,000 tokens per investigation (median of 4); a free key covers about 5 a day |
| Integration | The platform already loads a utility's own meter files ([how](docs/report/bring-your-own-data.md)) |
| Continuous training | Retrain on new data, then pass the leakage audit before release |

**Sustainable Development Goals:** SDG 7 (reliable energy) · SDG 9 (trustworthy infrastructure) · SDG 11 (resilient cities) · SDG 13 (more renewables)

---

<div align="center">

**EnergyMind Tunisia** · IEEE TSYP14 Technical Challenge

*Architects of the Energy Noosphere: a human-AI collective intelligence network for energy resilience*

</div>
