"""Static checks of main.tex when no TeX engine is available: citations, labels, figures, stray tabs, length."""
import re
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
s = (D / "main.tex").read_text(encoding="utf-8")
bib = (D / "refs.bib").read_text(encoding="utf-8")

cited = {k.strip() for m in re.findall(r"\\cite\{([^}]*)\}", s) for k in m.split(",")}
keys = set(re.findall(r"@\w+\{([^,]+),", bib))
labels = set(re.findall(r"\\label\{([^}]*)\}", s))
refs = set(re.findall(r"\\ref\{([^}]*)\}", s))
figs = set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", s))
problems = []
if cited - keys:
    problems.append(f"cited but not in refs.bib: {sorted(cited - keys)}")
if keys - cited:
    problems.append(f"in refs.bib but never cited: {sorted(keys - cited)}")
if refs - labels:
    problems.append(f"\\ref without \\label: {sorted(refs - labels)}")
if labels - refs:
    problems.append(f"\\label never referenced: {sorted(labels - refs)}")
for f in figs:
    if not (D / "figures" / f).exists():
        problems.append(f"missing figure {f}")
if "\t" in s:
    problems.append("tab character in main.tex (a lost backslash escape?)")
if re.search(r"\[(Author|Team|Affiliation|e-mail)", s):
    print("note: author placeholders are still in place (the team fills them in)")
begin = len(re.findall(r"\\begin\{", s))
end = len(re.findall(r"\\end\{", s))
if begin != end:
    problems.append(f"\\begin {begin} vs \\end {end}")
body = s.split("\\begin{abstract}")[1]
words = len(re.sub(r"\\[a-zA-Z]+|[{}$&%~]", " ", body).split())
print(f"citations {len(cited)}, labels {len(labels)}, figures {len(figs)}, about {words} words")
if problems:
    print("PROBLEMS:\n  " + "\n  ".join(problems))
    sys.exit(1)
print("OK")
