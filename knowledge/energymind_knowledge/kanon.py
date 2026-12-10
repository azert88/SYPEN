"""k-anonymity of a card's numerical signature: generalise until at least k distinct houses or sites could match.

A signature of tens of residuals is nearly a fingerprint of one incident. Before a card may be shared its signature is
coarsened step by step (the ladder below) until, in the catalogue of reference signatures (one entry per house or
site), at least `k` DISTINCT houses or sites fall in the same cell. The card keeps the finest level that reaches k. If
even the coarsest level (only what the detector's verdict says) matches fewer than k houses, the card is refused with
the reason: a lesson that points at one house is not shared.

The catalogue entries may be partial (a house known only from its detector verdicts has no check residuals): an entry
can match a generalised card only if it has every feature the card kept at that level.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

DEFAULT_K = 3
RES_EDGES = (1.0, 3.0, 6.0)          # |normalised residual| bucket edges of level 2
LEVELS = ("residuals to 0.1", "residuals to whole units", "residuals to sign and size class",
          "no residuals", "the detector verdict only")

Catalogue = Callable[[], Iterable[tuple[str, dict]]]      # () -> [(house or site id, signature)]


def generalise(sig: dict[str, float], level: int) -> dict[str, float]:
    """`sig` coarsened to ladder `level` (0 = the signature as built, 4 = only the verdict-derived features)."""
    out: dict[str, float] = {}
    for k, v in sig.items():
        if k.startswith("res_"):
            if level >= 3:
                continue
            if level == 0:
                out[k] = round(float(v), 1)
            elif level == 1:
                out[k] = float(round(float(v)))
            else:
                size = sum(1 for e in RES_EDGES if abs(float(v)) >= e)
                out[k] = float(size if float(v) >= 0 else -size)
        elif k.startswith("out_"):
            if level >= 4:
                continue
            out[k] = float(v)
        else:
            out[k] = float(v)
    return out


@dataclass
class KAnon:
    ok: bool
    k_required: int
    k_found: int
    level: int
    signature: dict[str, float]
    reason: str = ""


def anonymise(sig: dict[str, float], catalogue: Catalogue, k: int = DEFAULT_K) -> KAnon:
    """The finest generalisation of `sig` that at least `k` distinct catalogue houses or sites match, or a refusal."""
    entries = list(catalogue())
    best = 0
    for level in range(len(LEVELS)):
        g = generalise(sig, level)
        if not g:
            continue
        match = set()
        for house, other in entries:
            og = generalise(other, level)
            if all(key in og and og[key] == val for key, val in g.items()):
                match.add(house)
        best = max(best, len(match))
        if len(match) >= k:
            return KAnon(True, k, len(match), level, g)
    coarsest = generalise(sig, len(LEVELS) - 1)
    return KAnon(False, k, best, len(LEVELS) - 1, coarsest,
                 f"k-anonymity: at most {best} distinct houses or sites could match this card even when it is reduced "
                 f"to {LEVELS[-1]}; at least {k} are needed before it may be shared")
