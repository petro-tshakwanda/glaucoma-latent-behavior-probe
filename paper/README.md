# Manuscript source (MDPI Diagnostics template)

* `manuscript.tex` – LaTeX source; `figures/` – Study 1 figures; `Definitions/` – MDPI class files.
* `generated/` – **Study 2** numbers (`results_macros.tex`), tables (`tab_*.tex`) and figures (`fig_*.png`).
  Written automatically by `scripts/12_aggregate_study2.py` from your runs. Until then they show a red
  `[pending run]` marker. After the Study 2 run, replace this folder with `MyDrive/glaucoma-probe/paper_generated/` (Colab)
  or the repository's `paper/generated/` (Windows/WSL) and recompile.
* Red `[to be finalized from the Study 2 results: …]` text in the Discussion marks the interpretation that must be
  written once the Study 2 numbers exist.
* Build: `pdflatex manuscript.tex` twice, or upload this folder to Overleaf (New project → Upload project).
* `manuscript.pdf` – compiled preview (with Study 2 pending). It was built without the `soul` package and the EPS
  converter, so the MDPI header logo is a placeholder; Overleaf/TeX Live shows the real logo.
* Still to complete (marked `% AUTHORS:` in the source): confirm affiliations 1 and 4 and add the postcode for 3,
  ORCID iDs, CRediT roles, funding, and the Zenodo DOI.
