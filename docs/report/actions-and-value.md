# Actions and value

EnergyMind does not only say what is wrong. For each case it proposes what a person could **do**, says what each action is
worth, and turns an approval into a **work order** someone carries out. This page says what each action is, how every
value is computed, which numbers are assumptions, and what is **not** claimed.

Files: `agent/configs/policy.yaml` (policy-1.6: authority, expiry, `auto_dispatch`), `agent/configs/actions.yaml` (what answers what, the
evidence required, the value model, the work order), `agent/configs/value.yaml` (the parameters),
`agent/configs/locales/*.yaml` (texts, en / fr / ar), `agent/energymind_agent/coordination/value.py` (the formulas),
`agent/energymind_agent/case/field_actions.py` (selection, ranking, claim check), contract 2.7.0
(`ActionValue`, `RankedAction`, `WorkOrder`).

## What the agent does alone (policy-1.6, 10 Dec 2026)

The agent may **send a technician** (`request_inspection`) or **ask STEG to check something** (`security_check`: the
metering team checks seals and links; `billing_review`: the billing office reviews the accounts) **without waiting for a
person**. These three are listed in `auto_dispatch`. Each one:

- opens a work order at once (*Work orders* shows "sent by the AI agent alone"), which a person can cancel;
- writes a message to STEG's inbox (*Client requests*, filter "From the AI agent"): the work order, who goes where, the
  due time, and why (the causes the investigation supports, or "the checks did not settle the cause"). A client never
  sees these internal messages;
- changes no data and no asset. Evidence that is too old is still refused (`deny`).

Repairs (`dispatch_crew`), customer notices, relief plans, the meter restart, recalibration and isolation still wait for a
person. In the action table every action keeps `authority: human`: `auto_dispatch` alone grants the exception, so removing
a name from that list puts the action back behind an approval. Tests: `test_policy.py`
(`test_the_agent_may_send_a_technician_or_ask_steg_for_a_check_alone`,
`test_repairs_notices_and_asset_changes_stay_with_a_person`), `test_value_delivery.py`
(`test_the_agent_sends_a_technician_alone_and_tells_steg_why`). The approval-machinery tests run with the list empty
(`tests/conftest.py`), because they exercise approvals on `request_inspection`.

## The rules that did not change

- Nothing text says moves a cause or a number. Values are deterministic code on evidence the agent already gathered; the
  model's recommendation never sets one.
- Every action below is `authority: human` in the table; only the three in `auto_dispatch` (above) may run alone. The
  invariant "only reversible actions are automatic" stays: a work order can be cancelled, none of these changes data, and only `remote_meter_restart` changes an asset (`mutates_asset: true`),
  so it is refused while several causes are open and runs in the sandbox with a rollback description.
- A person approves each of the other actions; the first decision wins; an approval opens at most one work order. The
  policy answers `review` for them, and `deny` if its table does not know the action or the evidence is too old.
- The detector's label and confidence are copied, never changed. Nothing here reads a label of the truth.

## The actions

Expiry is how long an approval stays possible (policy-1.6, provisional, to be confirmed by governance).

| Action | What it is | Answers | Needs on file (evidence ids cited) | Expiry |
|---|---|---|---|---|
| `dispatch_crew` | send a field crew | outage, service connection fault, transformer overload (supported) | outage: the feeder footprint, or law L6 violated; connection fault: L6 or L7 violated; overload: L12 violated | 240 min |
| `notify_customers` | tell the affected customers | outage (supported) | the feeder footprint (how many houses alarm) | 120 min |
| `billing_review` | the billing office reviews the accounts | a meter or reporting cause still open | L4 (zone balance) violated, or the second-meter check disagreeing, or the feeder balance broken | 10080 min |
| `security_check` | check seals, enclosure, registers and link on site | falsified reporting still open | the second-meter check disagreeing, the feeder balance broken, or L4 violated | 1440 min |
| `relief_plan` | hold houses with PV and a battery on their battery, advise load shifting | transformer overload (supported) | L12 violated | 120 min |
| `remote_meter_restart` | restart a meter remotely | frozen or dropout, delay or replay, as the only cause left | frozen run confirmed, or L18 violated, or replay confirmed | 480 min |

The security check is worded without any accusation: it asks for a check of seals and links, it asserts no cause.
`request_inspection`, `recalibrate_meter` and `isolate_load` keep their rules and gain a work-order template (and, for
the recalibration, a value).

Selection is by file order and by evidence only. An action is **never** proposed on a cause alone: the observations it
needs are named in `actions.yaml` and must be on file. When the cause matches but a value cannot be computed, the action is
still proposed and says so; it is never given a made-up figure.

## Ranking

Each proposal carries up to four ranked actions (`ranked_actions`, each one of `proposed_actions`). Order: the computable
dinar equivalent of the value, largest first; then reversibility (automatic before human, human before asset-changing);
then the action's name, so the order is deterministic. Each entry has the action, its authority, a title, why (with the
evidence ids), the case's own confidence, the value and the work-order draft.

The confidence of an action is the case's own weighed probability of the causes the action answers (the estimate from
measured checks), or none when the evidence was not weighed. It is never the detector's confidence under another name.

## Values

Every value carries its `drivers` (each number with where it came from: an evidence record, the case's own window, or a
`value.yaml` parameter) and its `assumptions` (the `value.yaml` keys it used). If the evidence a model needs is missing, the
value is `{computable: false, reason}` with no number. Units are never added to one another: customer-minutes, kWh,
TND, avoided truck rolls. The dinar equivalent exists only to rank actions and says which assumptions it rests on.

Time observed = the steps the incident spans (earliest alarm start to latest alarm end, rounded up to whole data steps,
at least one) times the data step (15 minutes). A fault that goes on is **not** extrapolated.

| Model | Used by | Formula | Evidence it reads |
|---|---|---|---|
| `outage_customer_minutes` | dispatch, notice | customers x minutes observed (customer-minutes); dinar equivalent = x `customer_minute_weight_tnd` | outage supported; the feeder footprint record gives the houses of the zone alarming in this incident |
| `billing_gap_tnd` | billing review, security check | kWh = gap in W x hours observed / 1000; TND = kWh x `tariff_tnd_per_kwh` | the zone balance law L4 (boundary meter against the sum of the zone's meters, read from the law's own note), else the second-meter check's relative gap times the load context's level |
| `meter_misbilling_kwh` | recalibration, remote restart | the same kWh gap, in kWh (dinar equivalent for ranking) | as above |
| `overload_exposure` | crew, relief plan | the peak loading, in percent of the rating, and the window | the thermal law L12, violated |
| `avoided_truck_roll` | the case itself | one dispatch avoided; cost = `truck_roll_cost_tnd` + `crew_hours_per_truck_roll` x `crew_hour_cost_tnd`, labelled "avoided cost (assumption)" | a benign cause alone is supported, after a detector alarm |

Every number in a value's wording is claim-checked against the evidence, like the explanation: each driver read from
evidence must be a number that record holds, each window driver must equal the case's own window, each parameter must
equal `value.yaml` and be declared among the assumptions, each evidence id must be a record of the case, and every number in
the text must be the amount, a figure or a driver. A value that fails is dropped (it becomes `computable: false`, with the
failure as its reason, `claim_check: failed`) and the failure is written to the audit (`value_claim_check`).

## Assumptions

All of these are in `agent/configs/value.yaml`, each with `assumption: true` and a `source` text. They are round
placeholders, **not** STEG figures.

| Key | Placeholder | Note |
|---|---|---|
| `tariff_tnd_per_kwh` | 0.30 TND/kWh | NOT the official tariff. STEG's residential price depends on the consumption tranche; STEG must confirm it before any dinar figure is shown as more than an order of magnitude |
| `truck_roll_cost_tnd` | 150 TND per dispatch | to be confirmed by the distribution operator |
| `crew_hour_cost_tnd` | 40 TND per crew-hour | to be confirmed by STEG |
| `crew_hours_per_truck_roll` | 2 crew-hours | a guess, travel included |
| `customer_minute_weight_tnd` | 0.05 TND per customer-minute | a ranking weight, not a tariff; the figure stays in customer-minutes |

## Work orders

Approving (or overriding to) an action that has a template opens exactly one work order, with the approver's id as the
approval service recorded it (never taken from a request body): `who` (a role), `what`, `where` (the node), `due` (the
approval plus the template's minutes) and a checklist. Statuses: `open`, `in_progress`, `done`, `cancelled`; done and
cancelled are final; asking for the status it already has changes nothing.

- `GET /v1/workorders`, `GET /v1/workorders/{id}` (operator, client, ops, tech_manager, inspector)
- `POST /v1/workorders/{id}/status` (operator, client): 404 unknown, 409 when leaving a final status
- the inspection report on the visit a work order asked for closes it, with the finding as its outcome note
- the platform reads: `GET /v1/platform/actions/{investigation_id}`, `GET /v1/platform/workorders`,
  `GET /v1/platform/workorders/pending` (every action with a work-order template still waiting for a decision, across
  the open cases: the *Work orders* page lists them with Approve and Reject, through the same approval service),
  `GET /v1/platform/pipeline`; `GET /v1/platform/scorecard` gains `value_delivered`

Every proposal-time value (`value_computed`), decision (`action_approved`, `action_overridden`, `action_rejected`), work
order opening (`workorder_opened`) and status change (`workorder_status`) is an entry of the hash-chained audit. Entries
hold numbers and ids only, no series; the privacy lint applies.

## value_delivered (scorecard)

Computed from the audit alone over the approved actions: for each approved action, the value the agent wrote when it
proposed it, summed per unit; the avoided dispatch of a case that told a benign event from a fault with nobody asked to
decide; counts of approved, rejected and overridden actions; and the number of values that were not computable. A
rejected, overridden or undecided action delivers nothing; an overridden action's replacement has no recorded value.

One quantity is delivered once. Each priced action carries a `value_key` in its `value_computed` entry (from `value_keys` in
`actions.yaml`: the crew and the customer notice of one outage both price `outage_customer_minutes`; a billing review and
a security check, or a meter recalibration, price the same `billing_gap`). Each (case, value_key) is counted once, however
many of those actions are approved and across incident versions (the latest version, a computable value before one that is
not); `same_value_folded` says how many approved values were folded into another. Audit rows from before the key existed
are counted as they always were.

## What is NOT claimed

- A value is what is at stake in what was approved, under the assumptions above. It is **not** a saving measured on a bill,
  and the dinar figures are only as good as the placeholders.
- Customers counted in an outage are the houses that alarmed in the incident (a lower bound). No restoration time is
  estimated: there is no evidence of a restoration forecast.
- A billing or meter gap is an estimate of energy metered differently in two places over the time observed. It asserts no
  cause (not a fault, not a person's act) and is not a bill.
- The overload value gives the peak loading only. Hours above the rating are not computed (the law reports the peak, not the
  loading series) and no ageing estimate is given (no measured ageing rule exists).
- The second-meter path of the energy gap multiplies a relative gap by a load level from the load context: an
  approximation, used only when the zone balance is not available.
- The agent changes nothing by itself: a work order is a request to a person; the remote restart runs in the sandbox.
- The recorded demo store (26 November) was made under policy-1.4: its paused cases are superseded on resume, as any
  change of a pinned version does.
