"""Guard: the production package contains nothing scripted and nothing hardcoded (FINISH_PLAN.md section 1).

Scripted = an output written in advance instead of computed from live input. Hardcoded = a deployment value, threshold,
identifier or knowledge table written in code. Test doubles live in tests/ only. If one of these tests fails, move the
value to configs/ (or learn it from data); do not widen the allowlist without a written reason.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "energymind_agent"
FILES = sorted(p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts)

# Identifiers of the demo world: they belong in test data and scenario files, never in code.
DEMO_IDS = {"H11", "H12", "H13", "F1", "G44", "W44", "W0", "TR1-M", "E-none", "E92", "I17", "detector-sim",
            "scripted-model"}

# Numbers allowed in code: counters/flags, plus implementation bounds that are not deployment choices.
NEUTRAL_NUMBERS = {0, 1, -1}
ALLOWED_CONSTANTS = {
    ("infra/audit.py", "MAX_NUMERIC_LIST"): "log formatting bound, not a decision value",
    ("llm/packet.py", "SUMMARY_MAX"): "privacy bound on untrusted text sent to the LLM, not a decision value",
    ("harness/case_file.py", "_CHARS_PER_TOKEN"): "token estimate for sizing text, not a decision value",
    ("harness/summaries.py", "_MAX_LIST"): "privacy/format bound: longer number lists reach the LLM as statistics",
    ("harness/ratelimit.py", "_RESET_PAD_S"): "Groq rounds its reset durations: wait past them (implementation bound)",
    ("harness/ratelimit.py", "poll_s"): "how often a queued waiter rechecks its turn (implementation bound)",
    ("harness/ratelimit.py", "_WINDOW_S"): "definition: a tokens-per-minute limit refills within one minute",
}


def _rel(p: Path) -> str:
    return p.relative_to(PKG).as_posix()


def _trees():
    for p in FILES:
        yield _rel(p), ast.parse(p.read_text(encoding="utf-8"), filename=str(p))


def _is_number(node) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)


def _num(node) -> float | None:
    if _is_number(node):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and _is_number(node.operand):
        return -node.operand.value
    return None


def test_production_never_imports_a_double():
    bad = []
    for rel, tree in _trees():
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                names = [n.module or ""] + [a.name for a in n.names]
            bad += [f"{rel}: {x}" for x in names if re.search(r"(^|\.)(fakes|doubles|tests?)($|\.)", x)]
    assert bad == [], bad


def test_production_has_no_ground_truth_access():
    bad = []
    for rel, tree in _trees():
        for n in ast.walk(tree):
            # `label` is the detector's verdict field and `.labels()` is the Prometheus API: both legitimate.
            # A variable or argument holding injected labels or ground truth is not.
            var = n.id if isinstance(n, ast.Name) else n.arg if isinstance(n, ast.arg) else None
            attr = n.attr if isinstance(n, ast.Attribute) else None
            if (var and re.search(r"truth|^labels$|injected", var, re.I)) or (attr and re.search(r"truth|injected",
                                                                                                     attr, re.I)):
                bad.append(f"{rel}:{n.lineno} name {var or attr}")
            # curation.py names the simulated source only to REFUSE it outside the benchmark
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.search(
                    r"ground_truth|simulated_ground_truth|labels\.jsonl", n.value) and not (
                    rel == "coordination/curation.py" and n.value == "simulated_ground_truth"):
                bad.append(f"{rel}:{n.lineno} string {n.value[:40]!r}")
    assert bad == [], bad


def test_no_demo_identifiers_in_code():
    bad = [f"{rel}:{n.lineno} {n.value!r}" for rel, tree in _trees() for n in ast.walk(tree)
           if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in DEMO_IDS]
    assert bad == [], bad


def test_no_fixed_hash_literals():
    bad = []
    for rel, tree in _trees():
        for n in ast.walk(tree):
            # "sha256:" + "2" * 64 is a made-up hash; a chain genesis ("0" * 64) or base64 padding is not
            if (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add) and isinstance(n.left, ast.Constant)
                    and n.left.value == "sha256:" and isinstance(n.right, ast.BinOp)
                    and isinstance(n.right.op, ast.Mult)):
                bad.append(f"{rel}:{n.lineno} made-up hash")
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.search(r"sha256:(.)\1{15,}", n.value):
                bad.append(f"{rel}:{n.lineno} fixed hash")
    assert bad == [], bad


def _numeric_assignments(rel: str, tree: ast.Module):
    """Module- and class-level numeric constants, and numeric default arguments."""
    def scan_body(body, where):
        for st in body:
            targets, value = [], None
            if isinstance(st, ast.Assign):
                targets, value = [t.id for t in st.targets if isinstance(t, ast.Name)], st.value
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                targets, value = [st.target.id], st.value
            v = _num(value) if value is not None else None
            if v is not None and v not in NEUTRAL_NUMBERS:
                for t in targets:
                    yield where, t, v, st.lineno
            if isinstance(st, ast.ClassDef):
                yield from scan_body(st.body, f"class {st.name}")
    yield from scan_body(tree.body, "module")
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = n.args
            for arg, d in [*zip(a.args[len(a.args) - len(a.defaults):], a.defaults),
                           *[(k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]]:
                v = _num(d)
                if v is not None and v not in NEUTRAL_NUMBERS:
                    yield f"def {n.name}", arg.arg, v, n.lineno


def test_module_constants_are_not_numeric():
    bad = []
    for rel, tree in _trees():
        if rel == "infra/config.py":       # Settings: every default is overridable from the environment
            continue
        for where, name, value, line in _numeric_assignments(rel, tree):
            if (rel, name) not in ALLOWED_CONSTANTS:
                bad.append(f"{rel}:{line} {where} {name}={value}")
    assert bad == [], "move these to configs/ (RuntimeConfig):\n" + "\n".join(bad)


def test_service_import_graph_is_clean():
    code = ("import sys, energymind_agent.service.app; "
            "print([m for m in sys.modules if any(k in m for k in ('fakes', 'doubles', 'tests'))])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=PKG.parent).stdout.strip()
    assert out == "[]", out


# numbers in comparisons that are facts, not tunables (each with why); anything else belongs in configs/
ALLOWED_COMPARISONS = {
    ("adapters/http.py", 400): "HTTP: an error status", ("adapters/http.py", 404): "HTTP: not found",
    ("service/operator.py", 400): "HTTP: an error status", ("service/platform.py", 400): "HTTP: an error status", ("service/platform.py", 404): "HTTP: not found", ("coordination/coordinator.py", 500): "HTTP: a server error",
    ("coordination/coordinator.py", 3): "contract: three class probabilities", ("coordination/coordinator.py", 0.001): "contract: probs sum tolerance",
    ("engine/investigation.py", 2): "definition: causes of at least two families are open",
    ("llm/explainer.py", 2000): "contract: Explanation.text max length",
    ("llm/packet.py", 5): "privacy: clock time sent to the LLM as a coarse band", ("llm/packet.py", 22): "privacy band",
    ("llm/packet.py", 12): "privacy band", ("llm/packet.py", 17): "privacy band",
}


def test_no_behaviour_threshold_is_a_literal_in_a_comparison():
    """Review 2026-11-11: `sources >= 2` duplicated the policy's min_evidence_sources; a module constant test cannot see
    a number written inside a comparison. Every threshold comes from configs/ (0 and 1 are not thresholds)."""
    bad = []
    for rel, tree in _trees():
        if rel == "infra/config.py":
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Compare):
                for side in [n.left, *n.comparators]:
                    v = _num(side)
                    if v is not None and v not in NEUTRAL_NUMBERS and (rel, v) not in ALLOWED_COMPARISONS:
                        bad.append(f"{rel}:{n.lineno} compares with {v}")
    assert bad == [], "thresholds belong in configs/:\n" + "\n".join(bad)
