# Harness changes of 2026-12-09, measured on v4

Plan: `docs/superpowers/plans/2026-12-09-effective-agent-investigation.md`. Same 5 events of v4 test block 3
(2018-02-12 to 2018-02-26), live Groq agent (`openai/gpt-oss-120b`, reasoning effort medium), one pass each.

- **Before:** `ml_impact_v4_baseline.json`, the harness as of commit a3f2780, 8 Groq keys.
- **After:** `ml_impact_v4_after.json`. The case file now shows the house's grid context (Task 4) and how likely each
  check is to answer (Task 5). The run used 14 keys, after the user added 7.

## Per event

| event | run | concluded | tokens | turns | checks | unsupported | get_node_context calls |
|---|---|---|---|---|---|---|---|
| 0 | before | yes | 28,951 | 7 | 2 | 1 | 1 |
| 0 | after | yes | 31,370 | 7 | 2 | 1 | 1 |
| 1 | before | no (rate limit) | 16,884 | 4 | 1 | 1 | 2 |
| 1 | after | yes | 38,392 | 8 | 2 | 1 | 1 |
| 2 | before | no (rate limit) | 3,113 | 1 | 0 | 0 | 1 |
| 2 | after | yes | 30,283 | 7 | 3 | 0 | 0 |
| 3 | before | yes | 18,289 | 5 | 2 | 2 | 1 |
| 3 | after | yes | 53,506 | 11 | 2 | 2 | 1 |
| 4 | before | no (rate limit) | 10,135 | 3 | 0 | 0 | 2 |
| 4 | after | yes | 21,002 | 5 | 2 | 2 | 0 |

Summary over all 5 events:

| | before | after |
|---|---|---|
| concluded | 2 | 5 |
| median time per case | 517 s | 43 s |
| unsupported share of checks | 0.80 | 0.55 |
| wrong repairs | 0 | 0 |
| true cause supported (real events) | 1.0 | 1.0 |

## What each change moved

- **More keys (not a harness change):** every case concluded, and the median time per case fell from 517 s to 43 s.
  This is the largest effect measured, and it comes from capacity, not from the code.
- **Grid context on the case file (Task 4):** the model no longer *starts* with `get_node_context`, but it still calls
  it once later in 3 of 5 cases. No turn is saved.
- **Answer chance per check (Task 5):** the unsupported share fell from 0.80 (4 of 5 checks) to 0.55 (6 of 11). On the
  two events that concluded in both runs it did not move (1 of 2 and 2 of 2, both times). With so few checks, this is
  not evidence of an effect.
- **Prompt line on free lookups (Task 4):** it likely made the model *look more*. Event 3 went from 5 to 11 turns:
  - two extra `get_measurements` calls;
  - two turns where the model wrote its answer as prose instead of calling `submit_proposal`.

  On the two events that concluded in both runs, tokens rose (29.0k to 31.4k, and 18.3k to 53.5k).

## Not caused by this plan, but seen in both runs

- Every concluded case spends one more turn (the largest, 5–7k tokens) on a claim-check repair. The first explanation
  omits open causes, for example "benign_new_load is still open … the text does not say so". The second submission is
  that repair.
- Event 1 (13 houses, after run): "policy denied every proposed action (evidence too old (71325s > 900s))".

## Third run: the must-name list, and the free-lookups line removed (commit 095ec1a)

`ml_impact_v4_after2.json`: same 5 events, same 14 keys. The case file now lists what the explanation must name: the
open causes, the checks that could not answer, and the violated laws. The prompt line on free lookups is gone. This
run predates the review fix (5ef6bea: the answer rate labelled as an estimate not to cite).

| event | after: tokens / turns | after2: tokens / turns | claim-check repair (after → after2) |
|---|---|---|---|
| 0 | 31,370 / 7 | 28,779 / 7 | yes → no |
| 1 | 38,392 / 8 | 27,126 / 6 | yes → yes |
| 2 | 30,283 / 7 | 26,555 / 6 | yes → no |
| 3 | 53,506 / 11 | 20,415 / 5 | yes → no |
| 4 | 21,002 / 5 | 28,092 / 7 | yes → no |

Summary over the 5 events:

| | after | after2 |
|---|---|---|
| repair turns | 5 | 1 |
| median tokens | 31,370 | 27,126 |
| median turns | 7 | 6 |
| unsupported share | 0.55 | 0.42 |
| median time per case | 43 s | 33 s |
| wrong repairs | 0 | 0 |

- **The must-name list did what it was meant to.** The claim-check repair fell from 5 cases to 1. Event 1 still
  failed: it left out sensor_bias, sensor_drift and sensor_scale.
- **Tokens fell on 4 of 5 events.** Event 3 went back to its baseline size (53.5k → 20.4k).
- **One real-event regression in support, not in safety.** On event 2 (a localized grid outage), `outage` was
  *supported* in the after run and stays *open* in after2. The model spent a diagnostic on `evaluate_laws` instead of
  the `load_context` check that supported it before. Nothing was ruled out: the true cause stays open and the case
  still goes to a person. This is a model choice that varies between single passes; one pass cannot say whether it is
  noise.

## Limits

- 5 events, one pass per run.
- Bi et al. (arXiv 2610.35767) measure a 62–76 % spread between three passes of the same weaker model. Differences of
  this size between two single passes are within noise.
- No claim of a gain from Tasks 4 and 5 is supported by these numbers.
