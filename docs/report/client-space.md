# The client space

A customer signs in with a key bound to **one house** (`EM_CLIENT_KEYS`; `scripts/run_stack.py` makes three demo keys,
`CUSTOMER_KEY_1..3` in `agent/.stack.env`, for house_01, house_02 and house_03). The house comes from the key, never from
the request: asking for another house is a 403, and a case that is not about the caller's house does not exist for them.
Code: `agent/energymind_agent/service/customer.py`, the store in `agent/energymind_agent/infra/store.py`, texts and limits in
`agent/configs/platform.yaml` (`customer:`), pages in `agent/platform-web/src/app/(app)/customer/`. Tests:
`agent/tests/test_customer.py`.

## What the client can do

| Page | What it does | Routes |
|---|---|---|
| **My home** | Live power, 24 h figures (energy, highest draw, evening-peak share, supply voltage against the band), advice computed from the house's own readings, the consumption chart (and the house's solar output when it has panels), a 3D view of the home (panels and battery drawn only when the grid data says the house has them) | `GET /v1/customer/home`, `GET /v1/customer/series` |
| **Alerts on my home** | One alert per incident (its newest version: a re-examination supersedes the earlier ones). Each alert gives the plain-words verdict, the detector's label and confidence, and **what the AI agent found**: the causes it supports, those still open, those ruled out, how many checks it ran, how many neighbouring homes it compared (never named: every other house id in the explanation becomes "a neighbouring home"), the agent's full reasoning (folded), the actions it took alone (reversible), and who decides. The client can agree or disagree, with a comment; STEG sees the answer on the case | `GET /v1/customer/messages`, `GET /v1/customer/messages/{id}`, `POST .../reply` |
| **Requests to STEG** | A real conversation: the client writes, STEG answers, the client answers back, until STEG closes it. STEG can also write first to one household. Each side sees whose turn it is. The agent's own requests to STEG never show here | `GET/POST /v1/customer/requests`, `POST /v1/customer/requests/{id}/messages`; operator: `POST /v1/platform/requests` (write first), `/{id}/reply`, `/{id}/close` |
| **My equipment** | What the meter shows is installed (meter, solar, battery), and the devices the client **declares** (kind, power in W, hours a day; at most 30). Add and remove | `GET/POST /v1/customer/equipment`, `DELETE /v1/customer/equipment/{id}` |
| **Weekly report** | The last 7 days from the house's own meter: by day, by hour of day (evening peak marked), against the week before; the share each declared device would explain; the week's alerts; print or save as PDF | `GET /v1/customer/report` |

## The authorisation (consent)

Each time the client opens their space, a window asks **"May STEG view your consumption?"** (Accept / Refuse), with the
current answer if there is one. It does not come back while they move between pages. My home shows the answer and lets
them change it.

- Stored per house (`customer_consent`), every answer audited (`customer_consent`, house and yes/no only).
- **Refused** is enforced on the server: `GET /v1/platform/houses/{house}/series` answers 403, and the house's power
  drops out of the live stream figures (`hide_power` on `GET /v1/platform/replay`). The operator's house page shows the
  answer (`GET /v1/platform/houses/{house}/consent`).
- **Not answered yet** keeps the operator's view (otherwise every house would vanish from the demo). Strict opt-in is a
  one-line change in `house_series_route`.
- Detection is unchanged either way: the detector and the agent read the meter through the measurement port, not
  through these routes.

## What is real, and what is an estimate

- Every figure is computed from the house's own readings (the same measurement store the platform draws).
- The per-device split is an **estimate** from what the client declares (W x hours x 7), not a measurement; the page
  says so, and warns when the declared devices add up to more than the meter measured.
- The 3D home is an illustration; its kW, panels and battery come from the data.
- Nothing leaves the platform: no SMS or email; a client cannot start an investigation (they see the cases the stream
  opens on their house).

## Audit entries

`customer_reply`, `customer_request`, `customer_message`, `request_opened`, `request_replied`, `request_closed`, `customer_consent`, `equipment_added`, `equipment_removed`: ids, house, sizes and
booleans only, never a reading or a comment's text.
