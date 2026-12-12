# SYPEN prototype: XGBoost reference meter on an ESP32

<p align="center"><img src="docs/prototype.png" alt="SYPEN prototype: a model house with an ESP32, an INA219 meter, a fan motor, an LCD, an OLED, a button, an LED and a buzzer" width="80%"></p>

5 V test bench: LM2596 buck → **INA219 (0x40) = the customer's meter** → DC motor 130 driving a small fan (the
household load). The ESP32 reads the INA219 every 100 ms. Three small XGBoost models, running on
the board, act as a **reference meter**: from the voltage alone, they predict the consumption the
meter should show, and the range an honest customer can plausibly reach. The D15 push button tampers with the meter: it then reports **3 times** the real
consumption (over-billing). The detector sees the mismatch and raises the alarm (red LED on D5 +
buzzer on D4).

## Principle

Someone tampering with a meter can change what the meter **reports** (current, billed energy). They
cannot change the **physics**: a motor powered at 5 V draws a given current, and the voltage drop on
the line reveals the current that really flows.

The models therefore **never** take the meter reading as an input. They only look at the bus
voltage measured by the INA219 and at the calibration made at start-up. A falsified reading cannot
"pull" the reference towards itself.

| Model | XGBoost objective | Role |
|---|---|---|
| `ref` | median (`reg:absoluteerror`) | the **reference consumption** shown next to the meter |
| `floor` | 5 % quantile (`reg:quantileerror`) | the **lowest plausible** honest consumption |
| `ceiling` | 95 % quantile (`reg:quantileerror`) | the **highest plausible** honest consumption |

Two alarms, each confirmed by 5 suspect samples in a row (0.5 s) and cleared after 1 s of normal
readings. The 0.5 s following each power-on (inrush current) are ignored.

| Alarm | Condition | Meaning |
|---|---|---|
| **OVER-BILLING** (demo) | meter > 2.0 × highest plausible | the meter inflates the consumption |
| **UNDER-BILLING** | meter < 0.85 × lowest plausible | energy theft |

The two directions are not symmetric, because of physics. A powered motor never draws less than its
no-load current, so the lower bound is a reliable limit. An honest customer, however, can really
draw much more (shaft braked: ×2.5; shaft blocked: up to ×5). The upper bound must therefore leave
room, and only strong over-billing can be detected.

## Training data: public, real and varied

Ground rule: **our bench is never used for training**. It is only used for the final test (see
`ml/eval_bench.py`).

| Source | What it is | Use |
|---|---|---|
| **Real DC motor**, F.A.I.R. open dataset of brushed DC motor faults, [Zenodo 4314249](https://zenodo.org/records/4314249), CC BY 4.0 | a new DC motor in a stress test, 3 V then 5 V, warming from 26 to 71 °C, current and voltage sampled at 51.2 kHz | session A: training (first 80 %) and validation (last 20 %). Session B: **test**, never seen |
| **Simulated motors** (`ml/sim.py`) | 300 different motors (80 to 300 mA no-load, inrush, line resistance, shaft braking, brush noise, buck drift, unplugging) | bring the variety a single real motor cannot provide |
| **SGCC**, State Grid Corporation of China ([Zheng et al., IEEE TII 2018](https://ieeexplore.ieee.org/document/8233155/)) | daily consumption of 42,372 real customers over 1,035 days, including 3,615 identified electricity thieves | validate fraud detection on a real grid (`ml/sgcc.py`) |

The Zenodo recordings are brought to what the ESP32 sees: one value every 100 ms, averaged over
68 ms like the INA219.

## ESP32 model results

Commands: `python ml/train.py` (and `--ablation` for the comparison). Details in
`results/metrics.json` and `results/ablation.json`.

### Which training source? (tested on real motor session B, never seen)

Comparison made on the under-billing alarm, before the `ceiling` model was added
(`results/ablation.json`).

| Trained on | False alarms, 45 simulated test sessions (4.8 h) | False alarms, real motor B (122 snapshots) | Meter at 40 % detected on the real motor |
|---|---|---|---|
| Simulation only | 0 | 0 | 30 % |
| Real motor only | **540** (it only learned one motor) | 0 | 100 % |
| **Both (selected)** | **0** | **0** | **100 %** |

No single source is enough. The weight of the real samples (5, 20 or 60) is chosen automatically
**on validation**; the selected value is 60.

Transparency: the session B test result was looked at with weights 20 and 60 before this choice was
automated. Validation selects the same weight, but session B is therefore not a perfectly blind
test. The truly blind test is our physical bench.

### Selected model

Meter reporting **more** than reality (over-billing, the demo):

| Meter reports | 110 % | 130 % | 150 % | 200 % | 250 % | **300 % (demo)** |
|---|---|---|---|---|---|---|
| Detected, simulation (135 frauds of 10 s) | 1 % | 2 % | 4 % | 15 % | 78 % | **90 %** |
| Detected, real motor B (122 snapshots) | 0 % | 0 % | 1 % | 70 % | 70 % | **100 %** |

Meter reporting **less** than reality (theft):

| Meter reports | 90 % | 80 % | 70 % | 60 % | 40 % | 0 % |
|---|---|---|---|---|---|---|
| Detected, simulation | 0 % | 21 % | 99 % | 100 % | 100 % | 100 % |
| Detected, real motor B | 0 % | 1 % | 30 % | 98 % | 100 % | 100 % |

- **Real motor B: 0 false alarms.**
- **Simulation: 2 false alarms in 4.8 h**, both over-billing. They come from simulated shaft
  blockages (current ×3 to ×5). A fully blocked shaft is a real overload, so the alarm still
  points to an abnormal situation, even though it is not fraud.
- On real motor B, the reference is off by 25.9 % on average; a constant calibration current would
  be off by 42.6 %.
- One real snapshot shows a **motor fault**: the current drops by 92 % while the voltage is still
  applied. It is counted separately: raising an alarm there is legitimate, not a false alarm.

Limits, with a single sensor:
- under-reporting by less than 30 % stays within the normal fluctuations of a real motor (heating,
  wear, load);
- over-billing below ×2 looks like a customer braking their motor.

The demo uses ×3, detected every time on the real motor. The **reference meter** is the value
predicted by the model from the voltage alone: no extra hardware is needed. Feeding it one more
independent physical signal, such as the feeder current measured at the transformer, would narrow
the plausible range and catch smaller frauds.

## Results on a real grid (SGCC)

Command: `python ml/sgcc.py`. Details in `results/sgcc/metrics.json`. 70 / 15 / 15 split by
customer; every number comes from test customers, never seen.

| Method | Real thieves (ROC AUC) |
|---|---|
| **Supervised XGBoost, trained on the real labels** | **0.78** (6,356 test customers) |
| Our "reference + floor" detector, learned from the meter history, no labels | 0.49 (chance) |

The second result is expected, and it is instructive. On SGCC the only available input is **the
meter's own history**. When fraud lasts, the history becomes fraudulent too and the reference drops
with it. The model then only catches irregular fraud:

| Injected fraud | AUC |
|---|---|
| meter at 0 on some days | 0.98 |
| random reduction every day | 0.91 |
| meter at 40 %, constantly | 0.69 |
| meter at 70 %, constantly | 0.52 |

This is exactly why the ESP32 model **never** looks at the meter reading but at the **voltage**, a
physical quantity the fraudster cannot rewrite. For grid-scale detection, with no independent
physical quantity, the right tool is the supervised classifier.

## How to use

### 1. Setup (once)

```powershell
cd prototype\esp32_meter
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

### 2. Train, export, verify

First download the public data into `data/public/` (excluded from Git):
- `zenodo_dc/`: `open_DC_motor.zip` from [Zenodo 4314249](https://zenodo.org/records/4314249), extracted into `zenodo_dc/x/`;
- `sgcc/`: the three parts from [henryRDlab/ElectricityTheftDetection](https://github.com/henryRDlab/ElectricityTheftDetection), joined and extracted to `sgcc/x/data.csv`.

```powershell
.venv\Scripts\python ml\train.py
.venv\Scripts\python ml\verify_c.py
.venv\Scripts\python ml\sgcc.py
```

- `train.py` rewrites `firmware/sypen_meter/sypen_model.h` (models and alarm thresholds).
- `verify_c.py` compiles the ESP32 C++ code on the PC and replays test sessions. It checks that
  calibration, predictions and alarms are **identical** to Python's. Current state: 13,947
  samples, zero difference, identical alarms.

### 3. Final test on the physical bench (never used for training)

1. Flash `firmware/logger/logger.ino`.
2. Close the Arduino IDE serial monitor.
3. Start the capture:

   ```powershell
   .venv\Scripts\python ml\capture_serial.py COM5 data\real\run01.csv
   ```

For each 5 to 10 min recording:

1. Start with the **+5 V → VIN+ wire unplugged**.
2. Plug it in, then let the motor run freely for **5 s**: this is the calibration.
3. Then replay the demo scenario: unplug and replug, lightly brake the shaft, let it run.

Do not tamper with anything during these captures: frauds are injected by the script.

```powershell
.venv\Scripts\python ml\eval_bench.py data\real
```

The script reports false alarms and detected frauds **on the bench's real motor** and saves them
to `results/bench_test.json`.

### 4. Flash the demo

Open `firmware/sypen_meter/sypen_meter.ino` in the Arduino IDE. The three files of the folder must
stay together.

- Board: **ESP32 Dev Module**.
- Libraries: *Adafruit INA219*, *Adafruit GFX*, *LiquidCrystal_PCF8574*, and *Adafruit SSD1306*
  (0.96″ OLED) or *Adafruit SH110X* (1.3″ OLED).
- OLED: `#define OLED_SSD1306 1` for a 0.96″ (SSD1306), `0` for a 1.3″ (SH1106).

The three models take about 400 KB of flash, which fits in the default partition.

### Demo procedure

1. At start-up, plug in the motor and do not touch the shaft for 3 s: the screen shows
   "Calibration 30/30".
2. The OLED and the LCD show the meter reading, the AI reference and the plausible range (min-max).
3. **Short press** on D15: the meter reports 3 times the real current, and the "OVER-BILLING!"
   alarm fires within about 0.5 s (LED and buzzer).
4. **Short press** again: back to normal.
5. **Long press (2 s)**: recalibration.

The serial port (115200 baud) sends one CSV line per sample (`real_mA`, `meter_mA`, `ref_mA`,
`floor_mA`, `ceil_mA`, `alarm`). It can be plotted with the Arduino IDE serial plotter.

## Files

| File | Role |
|---|---|
| `ml/zenodo_dc.py` | loads the real DC motor (Zenodo), brought to 10 Hz like the INA219 |
| `ml/sim.py` | physics simulator of varied motors |
| `ml/sgcc.py` | validation on 42,372 real customers (SGCC) |
| `ml/eval_bench.py` | final test on the bench recordings |
| `ml/features.py` | the 6 features (voltage relative to calibration, time since power-on) and the calibration |
| `ml/train.py` | trains the 3 models, picks the thresholds on validation, evaluates on test, exports |
| `ml/export_c.py` | converts the XGBoost trees into C arrays (stored in flash) |
| `ml/verify_c.py`, `firmware/host_test/` | Python ↔ C++ equivalence test |
| `firmware/sypen_meter/` | demo sketch, detector (`sypen_detector.h`), generated model (`sypen_model.h`) |
| `firmware/logger/` | sketch that records real bench data |
| `docs/prototype.png` | photo of the prototype |
