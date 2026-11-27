Numerical verification of the critical-coupling energy crossover for axially symmetric Abelian–Higgs vortices

Reproducibility archive for the manuscript (`manuscript.tex` / `manuscript.pdf`).

Layout

- `manuscript.tex`, `manuscript.pdf` — the paper.
- `cover_letter.md` — journal cover letter draft.
- `code/` — solver, scan, figure-generation, and validation scripts.
- `data/` — generated CSV output (`energies.csv`, `convergence.csv`,
  `bps_independent.csv`, `data/profiles/beta_*_n*.csv`).
- `figures/` — generated PDF figures used in the manuscript.
- `CITATION.cff` — citation metadata.
- `FINAL_STATUS.md` — scope notes and pre-submission checklist.
- `SHA256SUMS.txt` — checksums of every file in this archive, for
  integrity verification after download/transfer.

Reproducing the results

From the repository root, with Python >= 3.10:

```bash
python -m pip install -r code/requirements.txt
python code/run_all.py          # regenerates data/*.csv
python code/make_figures.py     # regenerates figures/*.pdf
python code/validate_results.py # checks the numbers against the claims
pdflatex manuscript.tex
pdflatex manuscript.tex
```

On Windows, `reproduce_windows.bat` runs the same sequence.

Scope

This is a static-energy verification study only. It does not compute a
fluctuation (Hessian) spectrum, a dynamical growth rate, or a claim of
instability — see `FINAL_STATUS.md` for the exact scope and the explicit
list of non-claims.

DOI
10.5281/zenodo.22838285