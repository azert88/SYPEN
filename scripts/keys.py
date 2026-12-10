"""Create the Noosphere site keys, once. Idempotent: a site that already has keys keeps them.

    python scripts/keys.py [--dir agent/keys] [site ...]

Each site gets an Ed25519 signing key and an X25519 key pair. The private halves are written to `agent/keys/`
(git-ignored) and are never printed; the public halves go to `agent/keys/public/<site>.json`, with the signing key's
fingerprint, which is what the console shows as "signed by". On a real deployment each site keeps only its own private
files; here the three peers' are made too so the demo can read a card as a peer.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "knowledge"))
sys.path.insert(0, str(ROOT / "contracts"))


def main(argv: list[str] | None = None) -> int:
    from energymind_knowledge.cardvault import ALL_SITES, KeyStore
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=str(ROOT / "agent" / "keys"))
    ap.add_argument("sites", nargs="*", default=list(ALL_SITES))
    args = ap.parse_args(argv)
    store = KeyStore(args.dir)
    made = store.generate(args.sites)
    for site in args.sites:
        state = "created" if site in made else "kept"
        print(f"{site}: {state}  signing key {store.public(site).fingerprint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
