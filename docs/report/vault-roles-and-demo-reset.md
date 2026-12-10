# The Noosphere vault: database roles, key mismatch, resetting the demo

## Who connects as whom

| Who | Role | Can do |
|---|---|---|
| `scripts/db/vault_setup.py`, `load_testbed.py` | the compose owner (`POSTGRES_DSN`, `.env`) | install schemas and roles; used by the up scripts and `run_stack.py`, never handed to a service |
| the agent's vault | `em_vault` (`EM_NOOSPHERE_DSN`, password `EM_VAULT_DB_PASSWORD` generated into `.env`, never printed) | SELECT/INSERT on `cards`, `candidates`, `alerts`, `ledger`; UPDATE only of the columns the vault changes (card status, candidate decision, alert count/ack); **no** UPDATE/DELETE/TRUNCATE on the ledger, **no** access to `testbed_truth`, owns nothing, cannot create or alter anything |
| the services | `em_app` / `em_inspector` | as before (`testbed.sql`) |

The agent no longer creates the schema: at start it only checks that it exists. The ledger refuses UPDATE, DELETE and
TRUNCATE by trigger as well; the demo's edit passes only through the owner's `SECURITY DEFINER` functions
(`noosphere.demo_tamper_ledger`, `demo_set_sealed`, `demo_restore`), because the bypass needs `current_user <> session_user`:
a session that merely sets the flag is refused. Residual: the vault role may call those three functions, so a compromised
agent could tamper the demo way; `python scripts/db/vault_setup.py --no-demo` drops them for a deployment without demo controls.
The owner can still disable a trigger (the accepted owner limit). The agent process and the owner share one OS user and `.env`.

## Another key set is not tampering

Each publish entry records the fingerprints of the keys the card was sealed by and for. If a card does not open and the
keys held here have other fingerprints, the outcome is `KEY_MISMATCH` (alert kind `key_mismatch`, severity medium: "this
site's keys differ from the ones the card was sealed for"): the card is **not** quarantined and opens again once the right
keys are back. A failure with matching keys is still `TAMPERED` (quarantine, critical alert). `run_stack.py` creates site
keys only for a vault with no sealed cards; otherwise it stops and says to copy `agent/keys` from the checkout that sealed them.

## Resetting the demo without wiping the vault

The admin demo controls (tamper card, tamper ledger) record what they changed. To undo it:

    POST /v1/security/demo/restore-ledger     (admin key; restore-card is the same call)

It puts back every edited ledger entry and card envelope, lifts the quarantine the failed check caused, checks the chain,
and writes a `demo_restore` entry to the ledger and the audit log. The alerts the demo raised stay (acknowledge them in the
console). A real tamper is not recorded here, so it is not undone.

## The ledger head kept outside the database

Each ledger append also writes the newest `(index, hash)` to `agent/data/stack/agent/ledger_head.json` (the agent's data
folder, not the database). The chain check compares the ledger with it, so rows deleted from the **end** of the ledger
(which leave a chain that still verifies on its own) are reported as `LEDGER_BROKEN` at the first missing index. Residual:
someone who can write both the database and the agent's data folder can still rewrite both. If you start a **fresh vault
database**, delete `ledger_head.json` too, or the first check reports the old head as missing.
