# Manuscript source (MDPI Diagnostics template)

* `manuscript.tex` – LaTeX source; `figures/` – Study 1 figures; `Definitions/` – MDPI class files.
* `generated/` – **Study 2** numbers (`results_macros.tex`), tables (`tab_*.tex`) and figures (`fig_*.png`).
  Written by `scripts/12_aggregate_study2.py` from the Study 2 run archived in `reference_results/study2_colab/`
  (regenerate: `python scripts/12_aggregate_study2.py --study-root reference_results/study2_colab`).
* Build: `pdflatex manuscript.tex` twice, or upload this folder to Overleaf (New project → Upload project).
* `manuscript.pdf` – compiled preview. It was built without the `soul` package and the EPS
  converter, so the MDPI header logo is a placeholder; Overleaf/TeX Live shows the real logo.
* Still to complete (marked `% AUTHORS:` in the source): confirm affiliations 1 and 4 and add the postcode for 3,
  ORCID iDs, CRediT roles, funding, and the Zenodo DOI.
