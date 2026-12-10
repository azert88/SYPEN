# EnergyMind paper (TSYP14 bonus)

IEEE conference format (`IEEEtran`), two columns, PDF. Deadline: Saturday 12 December 2026.

## Compile on Overleaf (overleaf.tn)

1. New project, upload this folder (`main.tex`, `refs.bib`, `figures/`).
2. Menu, compiler: pdfLaTeX. `IEEEtran` is on Overleaf already; nothing else to install.
3. Fill the author block at the top of `main.tex` and the acknowledgment, then compile.
4. Check the page count (target 7 to 8) and download `main.pdf` for the submission form.

## What is here

| File | What it is |
|---|---|
| `main.tex`, `refs.bib` | The paper and its 12 references (each one confirmed to exist) |
| `figures/*.pdf` | Five figures drawn from `results/` by `make_figures.py` |
| `NUMBERS.md` | Every number in the paper, its value and its source file (generated) |
| `check_numbers.py` | Re-reads the source files and fails if a number in `NUMBERS.md` no longer matches |
| `check_tex.py` | Static checks of `main.tex` (citations, labels, figures) when no TeX engine is installed |

From the repository root:

```powershell
python paper\check_numbers.py
python paper\make_figures.py
python paper\check_tex.py
```

## Before submitting

- Author names, affiliations, e-mails and the acknowledgment are placeholders.
- No template guidance text is left, but check once in the compiled PDF.
- If you change a number in the text, add it to `check_numbers.py` first.
