"""PolicyPort backed by the versioned policy file (report Table 8: "policy file now, OPA later").

This is the production evaluator until the governance owner's OPA gateway is reachable over HTTP; both answer the same
`PolicyRequest -> PolicyDecision` contract, so swapping one for the other is a configuration change.
"""
from __future__ import annotations

import energymind_contracts as c

from ..infra.clock import Clock
from ..coordination.policy import evaluate_action


class PolicyFilePort:
    def __init__(self, policy: dict, clock: Clock):
        self.policy, self.clock = policy, clock

    def evaluate(self, req: c.PolicyRequest) -> c.PolicyDecision:
        return evaluate_action(req, self.policy, self.clock.now())
