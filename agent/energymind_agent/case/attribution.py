"""The ML owner's attribution of a verdict (SHAP, LIME, ...): shown as MODEL BEHAVIOUR, never used as evidence.

Phase 1 report Table 12 and section 7.3: physics first; an attribution says which inputs moved the model, not what
happened on the grid. Nothing here touches hypotheses, sources or actions: the result only feeds the explanation, the
LLM packet (labelled) and the operator page.
"""
from __future__ import annotations

import energymind_contracts as c


def _strongest(pairs, top: int) -> list[tuple[str, float]]:
    return sorted(((f, float(x)) for f, x in pairs), key=lambda fx: -abs(fx[1]))[:top]


def pick_attribution(v: c.VerdictV1, *, late: c.ExplanationArtifact | dict | None, top: int) -> dict | None:
    """Best available attribution for this verdict: embedded (contract 2.3.0) > posted later > `top_features`
    (method not stated). A posted artifact for another node or incident is ignored. None = nothing to show."""
    if late is not None and not isinstance(late, c.ExplanationArtifact):
        late = c.ExplanationArtifact.model_validate(late)
    if late is not None and (late.node_id != v.node_id or late.incident_id != v.incident_id):
        late = None
    for art, source in ((v.attribution, "verdict"), (late, "posted")):
        if art is not None and art.attributions:
            return {"source": source, "method": art.method, "method_version": art.method_version,
                    "target": art.target, "background": art.background, "fidelity": art.fidelity,
                    "stability": art.stability, "limits": list(art.limits), "artifact_id": art.artifact_id,
                    "items": _strongest(((a.feature, a.contribution) for a in art.attributions), top)}
    if v.top_features:
        return {"source": "top_features", "method": None, "method_version": None, "target": v.label,
                "background": None, "fidelity": None, "stability": None, "limits": [], "artifact_id": None,
                "items": _strongest(((t.feature, t.contribution) for t in v.top_features), top)}
    return None


__all__ = ["pick_attribution"]
