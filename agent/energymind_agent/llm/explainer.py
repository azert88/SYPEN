"""LLM explainer: its text is published only if every number, identifier and claim passes the claim checker."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

import energymind_contracts as c

from ..case.claim_checker import check_draft
from ..case.inquiry import Inquiry
from .client import LLMResult
from .packet import Packet
from .prompts import load_prompt


@dataclass
class ExplainOutcome:
    explanation: c.Explanation | None
    result: LLMResult | None
    reasons: list[str] = field(default_factory=list)
    calls: int = 1                      # LLM calls made (a rejected draft is repaired once)


def _de_alias(text: str, aliases: dict[str, str]) -> str:
    for alias, real in aliases.items():
        text = re.sub(rf"\b{re.escape(alias)}\b", real, text)
    return text


PROMPT = "explain_v3"   # v3 (2026-11-10): physical laws in the packet, violated laws must be named


def must_mention(inq: Inquiry) -> list[str]:
    """What a truthful explanation cannot leave out: causes still open and checks that could not be evaluated."""
    open_kinds = [h.kind for h in inq.hyps if h.status != "eliminated"]
    unsupported = [r.request_check_id for r in inq.results if not r.check.supported]
    unsupported += [ch.check_id for ch in inq.primary.physics_checks if not ch.supported]
    violated = [x.law_id for x in inq.law_results if x.status == "violated"]
    return list(dict.fromkeys([*open_kinds, *unsupported, *violated]))


def _check(inq: Inquiry, packet: Packet, d, rel_tol) -> list[str]:
    return check_draft(d.text, d.claims, allowed_numbers=packet.numbers, evidence_ids=set(inq.evidence_ids),
                       evidence_values=packet.evidence_values, aliases=set(packet.aliases), case_ids=packet.case_ids,
                       must_mention=must_mention(inq), rel_tol=rel_tol)




def draft_explanation(llm, inq: Inquiry, packet: Packet, language: str, *, deadline: datetime,
                      rel_tol: float | None = None) -> ExplainOutcome:
    """Raises LLMUnavailable if the call fails. A draft the claim checker rejects is repaired ONCE: the model is shown
    its own text and exactly what failed, and asked for a corrected draft; a second failure is final (the template
    takes over). The checker, never the model, decides what is published."""
    prompt = load_prompt(PROMPT)
    user = f"language={language}\n<evidence_packet>{packet.text}</evidence_packet>"
    res = llm.structured(c.ExplanationDraft, prompt.text, user, purpose="explain", deadline=deadline)
    d, calls = res.obj, 1
    reasons = _check(inq, packet, d, rel_tol)
    if reasons:
        failures = "\n".join(f"- {r}" for r in reasons[:12])
        repair = (f"{user}\n<rejected_draft>{d.text}</rejected_draft>\n<failures>\n{failures}\n</failures>\n"
                  "Your draft was rejected for the failures above. Write a corrected draft: keep it grounded in the "
                  "evidence packet only, use only numbers from it, and name every cause and check it requires.")
        res = llm.structured(c.ExplanationDraft, prompt.text, repair, purpose="explain", deadline=deadline)
        d, calls = res.obj, 2
        reasons = _check(inq, packet, d, rel_tol)
    text = _de_alias(d.text, packet.aliases)
    if not reasons and not 0 < len(text) <= 2000:
        reasons.append("text length out of range")
    if reasons:
        return ExplainOutcome(None, res, reasons, calls)
    claims = [c.Claim(claim=cl.claim[:300], evidence_id=cl.evidence_id,
                      values=[c.CitedValue(name="value", value=n, unit="") for n in cl.cited_numbers])
              for cl in d.claims]
    return ExplainOutcome(c.Explanation(text=text, language=language, claims=claims, generator="llm",
                                        claim_check="passed", llm_model=res.model, prompt_version=prompt.version),
                          res, [], calls)
