# Privacy and cryptography

Report section (TSYP14 Phase 2: "privacy, security, sharing"). 9 December 2026.
Related: `vault-roles-and-demo-reset.md` (database roles, key mismatch, resetting the demo), `workflow-and-escalation.md`
(where a card comes from), the architecture report chapter 8 (figure 5, the life of a card).

## The rule

*What leaves a site is a lesson, never a reading.* Smart-meter readings reveal when people are home and what they run, so
EnergyMind shares **verified lessons** between sites (a cause, the checks that confirmed it, a coarse signature) and keeps
readings, house identities, operator decisions and the agent's audit trail on the site that produced them. A lesson is
shared only after a person approves it, only after it is made too coarse to point at one house, and only sealed.

## What is protected, how, and where it is checked

| Protection | Mechanism | Where |
|---|---|---|
| A card is made only on a person's approval | `POST /v1/security/candidates/{id}/approve` accepts only the client and STEG operator keys; the technical manager and admin can read and revoke, not approve; a detector verdict alone never creates a card | `service/security.py`, tests in `agent/tests/test_security.py` |
| Minimum data | A card holds: equipment class, verified cause, the checks that ruled out a rival, a generalised numerical signature, a scope (`epoch:2026-Q4`, `equipment:<class>`), an expiry, its k and generalisation level, its origin kind. It never holds a house id, an operator, a precise timestamp or a raw series; a validator refuses a card that carries one | `knowledge/energymind_knowledge/vault.py`, `contracts/` |
| k-anonymity (k = 3) | The signature is coarsened step by step (residuals to 0.1, to whole units, to sign and size class, none, the detector verdict only) until at least 3 distinct houses or sites in the site's catalogue could match it; if even the coarsest level matches fewer, the card is **refused** with the reason, and a refused candidate stays refused | `knowledge/.../kanon.py` |
| Signed | Ed25519 signature over the canonical JSON of the card, by the origin site | `knowledge/.../cardvault.py` |
| Encrypted | AES-256-GCM under a fresh 256-bit key per card (card id and version are authenticated data); the key is wrapped once per recipient site with an ephemeral X25519 exchange, HKDF-SHA256 and AES-GCM; the origin can always read its own cards | `cardvault.py` |
| Tamper-evident record | A hash-chained, append-only ledger in PostgreSQL (each entry's hash covers the previous one) records publish, read, denied, revoke and tamper events: who (a role or a site), which card, when, never what the card says. A trigger refuses UPDATE, DELETE and TRUNCATE; the newest `(index, hash)` is also kept outside the database so rows deleted from the end are noticed | `noosphere.ledger`, `ledger_head.json` |
| Verified reading | `open_card` returns a card only if the reader is a recipient, it decrypts, the signature holds and its hash is the one the ledger recorded; anything else returns **no card**, writes a ledger event and raises an alert for the technical manager | `vault.py` |
| Alerts to the technical manager | Outcomes `UNAUTHORIZED`, `TAMPERED` (the card is quarantined and blocked), `LEDGER_BROKEN`, and `KEY_MISMATCH` (other keys held here: not quarantined, medium severity); live on the security stream and listed at `/v1/security/alerts` | `service/security.py`, the Security page |
| The truth cannot leak to the agent | The answer key lives in a database schema only the inspection service's role can read (`em_inspector`); the agent's role cannot even see it; the agent never calls the inspection service; a test guards it | `scripts/db/testbed.sql`, `agent/tests/test_truth_never_reaches_the_agent.py` |
| A customer sees only their own house | Customer keys are bound to one house; the server answers 403 on any other house whatever the page asks | `agent/energymind_agent/service/customer.py` |
| The vault's database role is narrow | `em_vault` can SELECT/INSERT on the vault tables and UPDATE only the columns the vault changes; no UPDATE/DELETE/TRUNCATE on the ledger, no access to the truth schema, owns nothing, cannot create or alter a schema | `scripts/db/vault_setup.py`, `scripts/db/noosphere.sql` |
| Keys | Private keys sit in a git-ignored folder (`agent/keys/`, made by `scripts/keys.py`); nothing logs one; passwords and access keys are generated into git-ignored files | `.gitignore` |

## What the technical manager sees

A live alert for every refused read, every changed card and every broken chain, with the card id, the reader and the time,
never the card's content. `GET /v1/security/ledger/verify` re-walks the whole chain on demand. Three admin-only, audited
controls tamper for real (change a stored card, read as a site that is not a recipient, edit one ledger row) so the alerts
are produced by the same code a reader uses and not drawn. `POST /v1/security/demo/restore-ledger` puts the demo edits back.

## What travels between sites, and what never leaves

**Travels:** sealed case cards, calibration insights (law tolerances and check thresholds per equipment class, with how
they were learned) and detector bundles (with their leakage audit and held-out scores).
**Never leaves a site:** raw readings, house identities and addresses, operator decisions and approvals, the agent's
audit trail.

## One live check (9 December 2026, jury testbed)

A card approved by the operator sealed with k = 5 and the ledger recorded the publish. A read as a site that is not a
recipient raised a high alert; a change to the stored card raised a critical `TAMPERED` alert and the card was
quarantined; after the demo restore the chain verified again. This is one run on a simulated feeder, not a security audit.

## Limits, stated plainly

- k = 3 is counted over the houses and sites **this site knows** (13 houses here). It means a card could belong to at
  least three of them, not that it is anonymous in the world.
- The scheme is tamper-**evident**, not tamper-proof. The database owner can disable a trigger; someone who can write both
  the database and the agent's data folder can rewrite both the ledger and its outside copy. The vault role may call the
  three demo functions, so a compromised agent could tamper the way the demo does; `python scripts/db/vault_setup.py
  --no-demo` drops them for a deployment without demo controls.
- The peer sites' keys (Sfax, Djerba, a second Tunis district) are generated on one machine for the demonstration: a card
  can be sealed for them and a read as one of them shown, but **no card has crossed a network**.
- The agent process and the database owner share one operating-system user and one `.env` on the demo machine.
- The agent's reasoning is done by a hosted language model (Groq): the case file the agent sends it holds the readings
  and evidence of that case. A deployment that cannot send them outside must run a model on its own site.
- No external security review has been done.
