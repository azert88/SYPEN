"""'Not finished yet' (design 2026-11-27, 5.3): which checks the agent has not run could still RULE OUT an open cause.
A submission while such checks remain is returned to the agent once, within its budget; never on its last turn."""
from __future__ import annotations

from typing import Iterable

import energymind_contracts as c

from .catalog import CHECKS
from .hypotheses import open_hypotheses
from .planner import _separable


def checks_that_could_rule_out(hyps: list[c.Hypothesis], supported_checks: Iterable[str], used: set[str], *,
                               channels: Iterable[str], prior_outcomes: Iterable[str] = ()) -> list[str]:
    live = open_hypotheses(hyps)
    open_kinds = {h.kind for h in live}
    eliminated = {h.kind for h in hyps if h.status == "eliminated"}
    prior = set(prior_outcomes)
    chans = list(channels)
    return sorted(cid for cid in set(supported_checks) if cid in CHECKS and cid not in used and
                  _separable(CHECKS[cid], open_kinds, eliminated, chans, prior, live=live, eliminations_only=True))


def unfinished_checks(hyps: list[c.Hypothesis], supported_checks: Iterable[str], *, used: set[str],
                      channels: Iterable[str], checks_left: int, nudges_used: int, nudges_allowed: int,
                      last_turn: bool, prior_outcomes: Iterable[str] = ()) -> list[str]:
    """The checks to name when returning a submission, or [] to accept it."""
    if last_turn or checks_left <= 0 or nudges_used >= nudges_allowed:
        return []
    return checks_that_could_rule_out(hyps, supported_checks, used, channels=channels, prior_outcomes=prior_outcomes)


__all__ = ["checks_that_could_rule_out", "unfinished_checks"]
