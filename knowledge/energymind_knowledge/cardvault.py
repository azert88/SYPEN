"""Sealed Noosphere cards: signed by the site that made them, encrypted for the sites that may read them.

A card (the reduced lesson of one approved anomaly) travels between sites only as a sealed envelope:

    canonical JSON  ->  Ed25519 signature by the origin site
                    ->  AES-256-GCM under a fresh 256-bit data key (AAD = card id + version)
                    ->  the data key wrapped once per recipient (ephemeral X25519 + HKDF-SHA256 + AES-GCM)

`open_card` is the one reading path. It never returns a card it could not fully verify, and it says why it did not:

    OK             the reader is a recipient, the card decrypts, the origin's signature holds and the content hash is
                   the one the ledger recorded when the card was published
    UNAUTHORIZED   the reader is not among the card's recipients (the ledger's list decides)
    TAMPERED       any byte of the envelope changed: wrapped key, nonce, ciphertext, signature, hash, origin, id
    LEDGER_BROKEN  the hash chain that vouches for the publish entry no longer verifies, so nothing it says is trusted
    KEY_MISMATCH   the card does not open, but the ledger says it was sealed for / by keys other than this site's current
                   ones (another checkout's key directory, a rotated key): NOT tampering, so nothing is quarantined and the
                   card opens again once the right keys are back

Private keys live only in a key directory (git-ignored `agent/keys/`); nothing here logs or prints one.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Protocol

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from energymind_contracts.canonical import canonical_json

THIS_SITE = "tunis-feeder"
PEER_SITES = ("sfax-factory", "djerba-microgrid", "tunis-2")
ALL_SITES = (THIS_SITE, *PEER_SITES)
ALG = "ed25519+aes256gcm+x25519-hkdf-sha256"
GENESIS = "0" * 64
WRAP_INFO = b"energymind-noosphere-wrap-v1"
FORBIDDEN_KEYS = {"raw", "series", "samples", "trace", "values"}      # the audit log's privacy lint, same rules
MAX_NUMERIC_LIST = 16


class Outcome(str, Enum):
    OK = "OK"
    UNAUTHORIZED = "UNAUTHORIZED"
    TAMPERED = "TAMPERED"
    LEDGER_BROKEN = "LEDGER_BROKEN"
    KEY_MISMATCH = "KEY_MISMATCH"


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode("ascii")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s.encode("ascii"))


def _raw_pub(key) -> bytes:
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


# ---------------------------------------------------------------- keys


@dataclass(frozen=True)
class PublicKeys:
    site: str
    sign: bytes          # Ed25519 public key (raw, 32 bytes)
    kx: bytes            # X25519 public key (raw, 32 bytes)

    @property
    def fingerprint(self) -> str:
        """Short, stable name of the signing key: what the console shows as 'signed by'."""
        return hashlib.sha256(self.sign).hexdigest()[:16]

    @property
    def kx_fingerprint(self) -> str:
        """Short, stable name of the key-exchange key a card's data key is wrapped to."""
        return hashlib.sha256(self.kx).hexdigest()[:16]

    def as_json(self) -> dict:
        return {"site": self.site, "sign": _b64(self.sign), "kx": _b64(self.kx), "fingerprint": self.fingerprint,
                "kx_fingerprint": self.kx_fingerprint}


@dataclass(frozen=True)
class SiteKeys:
    """A site's two key pairs. The private halves never appear in repr()."""
    site: str
    sign_private: Ed25519PrivateKey = field(repr=False)
    kx_private: X25519PrivateKey = field(repr=False)

    @property
    def public(self) -> PublicKeys:
        return PublicKeys(self.site, _raw_pub(self.sign_private.public_key()), _raw_pub(self.kx_private.public_key()))


def new_site_keys(site: str) -> SiteKeys:
    return SiteKeys(site, Ed25519PrivateKey.generate(), X25519PrivateKey.generate())


class KeyStore:
    """`<dir>/<site>.sign.pem` and `<dir>/<site>.kx.pem` (private), `<dir>/public/<site>.json` (public).

    `generate` is idempotent: a site that has keys keeps them. In a real deployment every site holds only its own
    private files; on one workstation the peers' files are there so the demo can read as a peer."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)

    def _sign_path(self, site: str) -> Path:
        return self.dir / f"{site}.sign.pem"

    def _kx_path(self, site: str) -> Path:
        return self.dir / f"{site}.kx.pem"

    def _pub_path(self, site: str) -> Path:
        return self.dir / "public" / f"{site}.json"

    def has_private(self, site: str) -> bool:
        return self._sign_path(site).exists() and self._kx_path(site).exists()

    def generate(self, sites=ALL_SITES) -> list[str]:
        """Create what is missing; returns the sites whose keys were created now."""
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "public").mkdir(exist_ok=True)
        made = []
        for site in sites:
            fresh = not self.has_private(site)
            if fresh:
                k = new_site_keys(site)
                for path, key in ((self._sign_path(site), k.sign_private), (self._kx_path(site), k.kx_private)):
                    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                       serialization.NoEncryption()))
                    try:
                        os.chmod(path, 0o600)
                    except OSError:
                        pass
                made.append(site)
            if fresh or not self._pub_path(site).exists():
                self._pub_path(site).write_text(json.dumps(self.private(site).public.as_json(), indent=2),
                                                encoding="utf-8")
        return made

    def private(self, site: str) -> SiteKeys:
        try:
            sign = serialization.load_pem_private_key(self._sign_path(site).read_bytes(), password=None)
            kx = serialization.load_pem_private_key(self._kx_path(site).read_bytes(), password=None)
        except FileNotFoundError:
            raise KeyError(f"no private keys for site {site!r} in {self.dir} (run scripts/keys.py)") from None
        if not isinstance(sign, Ed25519PrivateKey) or not isinstance(kx, X25519PrivateKey):
            raise ValueError(f"the key files of {site!r} are not an Ed25519 and an X25519 key")
        return SiteKeys(site, sign, kx)

    def public(self, site: str) -> PublicKeys:
        p = self._pub_path(site)
        if not p.exists():
            raise KeyError(f"no public keys for site {site!r} in {self.dir}")
        d = json.loads(p.read_text(encoding="utf-8"))
        return PublicKeys(d["site"], _unb64(d["sign"]), _unb64(d["kx"]))

    def sites(self) -> list[str]:
        pub = self.dir / "public"
        return sorted(p.stem for p in pub.glob("*.json")) if pub.exists() else []


class MemoryKeys:
    """Keys held in memory (tests): the same two calls the vault needs from a KeyStore."""

    def __init__(self, sites=ALL_SITES):
        self._keys = {s: new_site_keys(s) for s in sites}

    def private(self, site: str) -> SiteKeys:
        try:
            return self._keys[site]
        except KeyError:
            raise KeyError(f"no private keys for site {site!r}") from None

    def public(self, site: str) -> PublicKeys:
        return self.private(site).public

    def sites(self) -> list[str]:
        return sorted(self._keys)


# ---------------------------------------------------------------- seal / open


def content_hash_of(plaintext: bytes) -> str:
    return "sha256:" + hashlib.sha256(plaintext).hexdigest()


def _aad(card_id: str, version: int) -> bytes:
    return f"{card_id}|{int(version)}".encode("utf-8")


def _wrap_aad(card_id: str, site: str) -> bytes:
    return f"{card_id}|wrap|{site}".encode("utf-8")


def _kek(shared: bytes, card_id: str, site: str) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                info=WRAP_INFO + b"|" + card_id.encode() + b"|" + site.encode()).derive(shared)


def _wrap(data_key: bytes, recipient: PublicKeys, card_id: str) -> dict:
    eph = X25519PrivateKey.generate()
    shared = eph.exchange(X25519PublicKey.from_public_bytes(recipient.kx))
    nonce = os.urandom(12)
    wrapped = AESGCM(_kek(shared, card_id, recipient.site)).encrypt(nonce, data_key, _wrap_aad(card_id, recipient.site))
    return {"eph": _b64(_raw_pub(eph.public_key())), "nonce": _b64(nonce), "wrapped": _b64(wrapped)}


def _unwrap(entry: dict, reader: SiteKeys, card_id: str) -> bytes:
    shared = reader.kx_private.exchange(X25519PublicKey.from_public_bytes(_unb64(entry["eph"])))
    return AESGCM(_kek(shared, card_id, reader.site)).decrypt(
        _unb64(entry["nonce"]), _unb64(entry["wrapped"]), _wrap_aad(card_id, reader.site))


def seal(card: dict, origin: str, recipients: dict[str, PublicKeys] | list[PublicKeys], *, origin_keys: SiteKeys,
         version: int = 1) -> dict:
    """The sealed envelope of `card` (which names its own `card_id`). `recipients` are the sites that may read it."""
    if origin_keys.site != origin:
        raise ValueError("the origin signs with its own key")
    card_id = str(card["card_id"])
    recips = list(recipients.values()) if isinstance(recipients, dict) else list(recipients)
    if not recips:
        raise ValueError("a sealed card needs at least one recipient")
    plaintext = canonical_json(card).encode("utf-8")
    data_key, nonce = AESGCM.generate_key(256), os.urandom(12)
    ciphertext = AESGCM(data_key).encrypt(nonce, plaintext, _aad(card_id, version))
    return {"card_id": card_id, "version": int(version), "origin": origin, "alg": ALG,
            "ciphertext": _b64(ciphertext), "nonce": _b64(nonce),
            "signature": _b64(origin_keys.sign_private.sign(plaintext)),
            "wrapped_keys": {r.site: _wrap(data_key, r, card_id) for r in recips},
            # who it was sealed by and for, as fingerprints: what lets a reader tell "my keys changed" from "the card was
            # edited". Informational here; only the ledger's copy (published on the chain) is ever trusted to decide.
            "origin_fingerprint": origin_keys.public.fingerprint,
            "recipient_fingerprints": {r.site: r.kx_fingerprint for r in recips},
            "content_hash": content_hash_of(plaintext)}


@dataclass
class Opened:
    outcome: Outcome
    card: dict | None = None
    reason: str = ""
    sealed_by: str | None = None
    fingerprint: str | None = None
    content_hash: str | None = None

    @property
    def ok(self) -> bool:
        return self.outcome is Outcome.OK


class LedgerView(Protocol):
    def first_broken(self) -> int | None: ...
    def publish_entry(self, card_id: str) -> dict | None: ...


def open_card(sealed: dict, reader_site: str, reader_keys: SiteKeys | None, ledger: LedgerView,
              public_keys: Callable[[str], PublicKeys]) -> Opened:
    """Verify and open `sealed` for `reader_site`. `reader_keys` is None for a site with no keys here (never a
    recipient). `ledger` vouches for the publish entry (content hash, origin, recipients); `public_keys(site)` gives
    the origin's public keys."""
    broken = ledger.first_broken()
    if broken is not None:
        return Opened(Outcome.LEDGER_BROKEN, reason=f"the ledger chain breaks at entry {broken}")
    entry: dict = {}
    try:
        card_id = str(sealed["card_id"])
        entry = ledger.publish_entry(card_id)
        if entry is None:
            return Opened(Outcome.TAMPERED, reason="no publish entry in the ledger for this card")
        if reader_site not in (entry.get("recipients") or []):
            return Opened(Outcome.UNAUTHORIZED, reason=f"{reader_site} is not a recipient of this card")
        if reader_keys is None or reader_keys.site != reader_site:
            return Opened(Outcome.UNAUTHORIZED, reason=f"{reader_site} holds no keys here")
        wrapped = (sealed.get("wrapped_keys") or {}).get(reader_site)
        if wrapped is None:
            return Opened(Outcome.TAMPERED, reason="the ledger lists this reader but its wrapped key is gone")
        version = int(sealed["version"])
        origin = str(sealed["origin"])
        data_key = _unwrap(wrapped, reader_keys, card_id)
        plaintext = AESGCM(data_key).decrypt(_unb64(sealed["nonce"]), _unb64(sealed["ciphertext"]),
                                             _aad(card_id, version))
        if origin != entry.get("origin"):
            return Opened(Outcome.TAMPERED, reason="the origin differs from the one the ledger recorded")
        pub = public_keys(origin)
        Ed25519PublicKey.from_public_bytes(pub.sign).verify(_unb64(sealed["signature"]), plaintext)
        chash = content_hash_of(plaintext)
        if chash != sealed["content_hash"]:
            return Opened(Outcome.TAMPERED, reason="the content hash does not match the content")
        if chash != entry.get("content_hash"):
            return Opened(Outcome.TAMPERED, reason="the content differs from what the ledger recorded at publication")
        card = json.loads(plaintext.decode("utf-8"))
        if card.get("card_id") != card_id:
            return Opened(Outcome.TAMPERED, reason="the card inside names a different id")
    except (InvalidTag, InvalidSignature) as exc:
        why = _key_mismatch(entry, reader_keys, public_keys)
        if why:
            return Opened(Outcome.KEY_MISMATCH, reason=why)
        if isinstance(exc, InvalidTag):
            return Opened(Outcome.TAMPERED, reason="authenticated decryption failed (a wrapped key, the nonce or the "
                                                    "ciphertext changed)")
        return Opened(Outcome.TAMPERED, reason="the origin's signature does not verify")
    except Exception as exc:  # noqa: BLE001 - a malformed envelope is a damaged one
        return Opened(Outcome.TAMPERED, reason=f"the envelope is malformed ({type(exc).__name__})")
    return Opened(Outcome.OK, card=card, sealed_by=origin, fingerprint=pub.fingerprint, content_hash=chash)


def _key_mismatch(entry: dict, reader_keys: SiteKeys | None, public_keys: Callable[[str], PublicKeys]) -> str:
    """Why the card failed because of THIS SITE's keys, not because of the card: the publish entry (on the hash chain, so
    trusted) names the key-exchange key the card was wrapped to and the key that signed it; when the keys held here have
    other fingerprints, the failure says so. '' when they match (or the entry predates the fingerprints): a real failure."""
    wanted = (entry.get("recipient_fingerprints") or {}).get(reader_keys.site) if reader_keys else None
    if wanted and reader_keys.public.kx_fingerprint != wanted:
        return ("this site's keys differ from the ones the card was sealed for (key-exchange key "
                f"{reader_keys.public.kx_fingerprint}, sealed for {wanted})")
    signer = entry.get("fingerprint")
    try:
        have = public_keys(str(entry.get("origin"))).fingerprint if signer else None
    except Exception:  # noqa: BLE001 - no public key for the origin here is itself a mismatch of keys
        have = "none"
    if signer and have != signer:
        return f"this site's keys differ from the ones the card was sealed by (signing key {have}, sealed by {signer})"
    return ""


# ---------------------------------------------------------------- the hash chain (shared by the ledger and its stores)


def chain_hash(prev_hash: str, body: dict) -> str:
    """sha256(prev_hash + canonical body): the same chaining the audit log uses."""
    return hashlib.sha256((prev_hash + canonical_json(body)).encode("utf-8")).hexdigest()


def verify_chain(rows: list[dict]) -> int | None:
    """Index (position in `rows`) of the first entry that was edited, removed or reordered; None if intact."""
    prev = GENESIS
    for i, r in enumerate(rows):
        try:
            if r["prev_hash"] != prev or r["hash"] != chain_hash(prev, r["body"]) or r["body"].get("idx") != i:
                return i
        except (KeyError, TypeError, ValueError):
            return i
        prev = r["hash"]
    return None


def lint_body(obj: Any, path: str = "") -> None:
    """A ledger body names events and sites, never data: no raw/series/samples/values keys, no long numeric lists."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                raise ValueError(f"a ledger entry must not carry {k!r} ({path or 'root'})")
            lint_body(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        if len(obj) > MAX_NUMERIC_LIST and all(isinstance(x, (int, float)) for x in obj):
            raise ValueError(f"a ledger entry must not carry a numeric series ({path})")
        for x in obj:
            lint_body(x, path)


__all__ = ["ALG", "ALL_SITES", "GENESIS", "KeyStore", "LedgerView", "MemoryKeys", "Opened", "Outcome", "PEER_SITES",
           "PublicKeys", "SiteKeys", "THIS_SITE", "chain_hash", "content_hash_of", "lint_body", "new_site_keys",
           "open_card", "seal", "verify_chain"]
