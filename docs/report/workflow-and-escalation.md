# The complete workflow and the escalation logic

Report section (TSYP14 Phase 2: "complete workflow, escalation logic"). Updated 9 December 2026 (first written 30 November).
The parts added since are written up in
`actions-and-value.md` (what a person can do, what it is worth, work orders), `vault-roles-and-demo-reset.md` (sealed cards,
database roles) and `bring-your-own-data.md` (your own readings).

## The principle

*The model proposes, the evidence confirms, people decide what matters.* The detector's answer is neither ignored
(under-trust) nor believed alone (over-trust): it is the first thing the agent tests.

## The workflow, one alarm from start to finish

1. **Readings.** The feeder service serves a dataset of 13 houses: 15-minute raw meter and transformer readings, a second
   meter on every house and a roof sensor on the PV houses; simulated faults and hard negatives (normal events made to
   look like faults), injected and labelled by the ML teammate. Two datasets run on the same code: **v4**, and the **jury
   testbed**, easy, medium and hard houses stored in the PostgreSQL of the Docker stack (its answer key is behind a
   database role no service but the inspection service holds). Your own readings can be loaded too (`bring-your-own-data.md`;
   there is no answer key then). The stream runs on a clock: fast while nothing is investigated, at the agent's measured
   pace while a case runs. On v4 each run starts at a random step of a test block the detector never trained on; on the
   testbed it starts a few steps before a scenario that the operator picks on the live screen ("Demo scenarios"), and runs to
   the end of that data block. Times on screen are the wall clock; the data time is on hover.
2. **Detection.** At every step our XGBoost detector (148 leakage-audited causal features, 15 classes, frozen weights,
   per-type thresholds and a review band near them) scores every house. The platform reports **11 anomaly types**; **meter
   fault** is the type for a meter whose reading is off (drift, noise, current bias, voltage-sensor fault). Its verdict for every house is shown on the feeder.
   A flagged house becomes an incident, with the model's probability, its suspected fault and the SHAP reasons; a late
   SHAP/LIME record attaches to it.
3. **Investigation.** An LLM agent (Groq `openai/gpt-oss-120b`) investigates at "now". Its case file names the model's
   suspect and the check that tests it (frozen or dropout → `frozen_run`, delay or replay → `replay_match`, noise →
   `noise_level`, phase imbalance → `phase_balance`); every house's second meter is compared with its main meter by
   `check_meter_agreement`; `maintenance_window` reads the site's planned-work calendar (an operational record kept apart
   from the labels) and says whether work was planned on the house's link: it supports no fault and eliminates nothing. It chooses its tools turn by turn: the grid graph (Neo4j), the
   readings, the feeder's physical laws, the checks, reviewed past cases (Qdrant). Causes move only through rules
   measured on the dataset's labelled events; the label and the agent's text never move one. If it submits while a
   check it has could still rule out an open cause, it is sent back once.
4. **Proposal.** The agent's explanation must pass the claim checker (every number and identifier from the evidence).
   The proposal carries the causes kept and ruled out, with their evidence, and the actions. Beside the safe actions it
   proposes **field actions**, ranked, each with a **value computed from the evidence the agent already gathered** (for
   example "3 customers without supply for 15 minutes: 45 customer-minutes"), its assumptions named (a tariff, a truck-roll
   cost) and what is not claimed. A value whose evidence is missing says "not computable" and why.
5. **Policy.** A versioned, deny-by-default policy (policy-1.5) decides each action (section below).
6. **Person.** What the policy sends to review waits for an operator: approve, reject (with a reason), override, or ask
   the agent a question. **Approving a field action opens one work order** (who, what, where, due, a checklist). A person
   moves it open → in progress → done or cancelled; the agent never marks one done. An approval that arrives after the
   action expired, or after the case changed, runs nothing: the case is superseded.
7. **Inspection (simulated).** An approved inspection is answered after a delay by the inspection service, which plays
   the inspector with the truth (the visitor's injection for Try it, else the dataset's label; on an uploaded dataset there
   is no truth, so nothing is reported). The finding closes the case, closes the work order that asked for the visit, and
   says whether it confirms what the agent kept. The truth is read only by that service; the agent never calls it; its
   conclusion is in the audit before the ticket opens.
8. **Learning, shared safely.** A case confirmed by a check, or by an inspection, becomes a candidate card (no house, no
   time) marked with its origin. **A card exists only after a client or the STEG operator approves it**; a detector verdict
   alone never makes one. Before it is shared its numerical signature is generalised until **at least 3 houses or sites could
   match** (k-anonymity): a lesson that points at one house is refused, and a refused candidate stays refused. The approved
   card is **signed** (Ed25519) and **encrypted** (AES-256-GCM, the key wrapped for each recipient site), stored in
   PostgreSQL, and every publish and read is a line in an append-only, hash-chained ledger. A reader that is not a
   recipient, or a card that was changed, raises an alert for the **technical manager** and the card is never shown to the
   agent. Cards that verify are retrieved by later investigations as hints, never as evidence.
9. **Audit.** Every step above is a line in a hash-chained audit log; the scorecard is computed from it, including the
   value delivered by the actions people approved (each value counted once per case).

## The escalation logic

| Situation | What happens | Who decides |
|---|---|---|
| One family of meter/data causes left, **confirmed by the check that tests the model's suspect** | The reversible flag (raw value kept) runs; the case closes; a candidate card is made | The agent, within the policy |
| The check **contradicts** the model's suspect | Flag + inspection request, reason `model_disagrees` | A person |
| A physical cause remains (outage, overload, grid voltage event, equipment) | Flag + inspection request, and the field actions that answer it (crew, customers, relief plan), each with its value | A person |
| Falsified reporting suspected | Flag + inspection request, and a security check of seals and links (worded without accusation) | A person |
| A meter or reporting cause still open, and the evidence shows a kWh gap (zone balance, second meter or feeder balance) | A billing review, with the kWh gap and its value | A person |
| Recalibrating a meter (changes the asset) | Proposed with a quarantine; recalibration needs approval | A person |
| Restarting a meter remotely (changes an asset) | Only when the single cause left is frozen, dropout or replay; refused while several causes are open; runs in the sandbox with a rollback description | A person |
| Several families still open after the checks available | Flag + inspection request, reason `ambiguous_hypotheses` | A person |
| Over-trust guard: very confident on a single source | Any data repair beyond the flag goes to review | A person |
| Novel or unknown regime | Any data repair beyond the flag goes to review | A person |
| Under-trust guard: repeated low-confidence detections of a house | An inspection is added | A person |
| No model, quota spent, deadline | The safe minimum: flag + inspection request, the reason shown | A person |
| An approval comes late (the action expired or the case changed during the pause) | Nothing runs; the case is superseded | The system refuses |
| A card candidate that fewer than 3 houses could match | Refused, with the reason | The k-anonymity rule |
| A card is read by a site that is not a recipient, or its content or the ledger was changed | The read fails; an alert goes to the technical manager; a changed card is quarantined | The cryptography, then a person |

All six field actions (`dispatch_crew`, `notify_customers`, `billing_review`, `security_check`, `relief_plan`,
`remote_meter_restart`) have human authority: none is automatic, and the policy answers `review` for each.

The thresholds (confidence gates, evidence sources, repeat count, expiry of each action) live in
`agent/configs/policy.yaml`; the policy version is pinned per case, so a case paused before a policy change is
superseded on resume.

## Measured on a live run (28 November, before the move to v4)

Live platform, 28 November 2026, 06:15-06:25 UTC, after the fixes of that morning (free Groq tier, test block 3 of
the v3 dataset, random start; recorded before the platform moved to v4 on 30 November). Kept as a record: the later
changes (field actions, sealed cards) are not in these numbers.

| Measure | Value |
|---|---|
| Cases settled | 5 |
| Median time from alarm to the agent's decision | 30 s |
| Closed by the agent alone | 0 |
| Sent to a person | 5: 3 several families still open (`ambiguous_hypotheses`), 2 diagnostics budget spent with a check refused |
| Checks the agent ran | 12: 1 with an outcome, 9 "cannot tell on this data", 2 refused (budget) |
| Hypothesis updates that ruled a cause out | 1 of 16 |

Earlier the same morning, case `INC-FDR-1.run-e689a14653-8-0127`: the detector suspected a frozen meter, the agent ran
`frozen_run`, and it **confirmed** it; the case still went to a person, because a confirmed frozen register does not
rule out a genuinely flat, normal house (measured on the v3 study), so a benign family stayed open beside the meter
fault.

**What this says.** The agent investigates for real and fast, and it never acts beyond the evidence: on this data the
checks' measured limits ("cannot tell": natural variability hides a sensor fault of the design size, the house's own
deviation is below what the neighbour check can see) mean most cases end with a person, flagged and explained. Three
defects found on this walk were fixed before these numbers: checks asked over a single 15-minute step (157 of 165
"could not be evaluated"), the detector's own evidence reported as a tool failure on every case, and a scorecard that
counted refused cases as handled.

## One live walk on the testbed (9 December 2026)

One case followed by hand through the running platform on the jury testbed, scenario S1 (houses on one branch of the feeder
lose their supply together for about an hour and a half; the case I followed listed three houses). It shows that the chain works end to end; it is **one case, on a simulated feeder, not a
measurement of performance**.

| Step | What happened |
|---|---|
| Proposal | `dispatch_crew` ranked with its value: 3 customers without supply for 15 minutes, 45 customer-minutes, two evidence ids cited, one assumption named (the customer-minute weight) |
| Approval | The operator approved it; **work order WO-59eb31347bc6** opened for house_04 (a field crew) |
| Work order | Moved to "in progress"; moving it back to "open" was refused with the sentence "it cannot become open" |
| Scorecard | Counted the 45 customer-minutes once |
| Card | The recorded cause made a candidate; approving it sealed a card with k = 5 |
| Security | A read as a site that is not a recipient raised a **high** alert; tampering with the stored card raised a **critical** `TAMPERED` alert; restoring the demo edit left the ledger chain intact |

Two things went wrong on the way, and are fixed. Approvals on two older cases ran nothing: both cases had been superseded
("actions changed during the pause"), which is the rule above working. And the first card approval was refused with "0
houses could match": the k-anonymity count rejected every stored incident and hid the error, so it could never reach 3 on a
live stack. It now reads the incidents the store really holds and counts every house with a detector verdict in an incident.
Early in a stream, with fewer than 3 houses seen, a card is still refused; that is the privacy rule, not a fault.
