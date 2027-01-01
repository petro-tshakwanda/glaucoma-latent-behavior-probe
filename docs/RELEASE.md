# Updating GitHub and creating an archived release (Zenodo DOI)

🪟 = Windows 11 PowerShell, ☁️ = Google Colab, 🌐 = browser. Replace `C:\glaucoma-latent-behavior-probe` by the folder of your local clone.

## 1. Put the new code on GitHub  🪟

The Colab notebook downloads the code from GitHub, so this comes first.

```powershell
cd C:\glaucoma-latent-behavior-probe
git pull                                            # bring in anything already on GitHub
git status                                          # commit or back up local changes first
Remove-Item $HOME\Downloads\gp_new -Recurse -Force -ErrorAction SilentlyContinue
Expand-Archive $HOME\Downloads\glaucoma-latent-behavior-probe.zip -DestinationPath $HOME\Downloads\gp_new -Force
robocopy $HOME\Downloads\gp_new\glaucoma-latent-behavior-probe . /MIR /XD .git .venv data runs
git add -A
git status                                          # review
git commit -m "v1.3.0: revision analyses requested by the reviewers (scripts 18-22), revised manuscript"
git push origin main
```

`robocopy /MIR` deletes files that are not in the zip (except `.git`, `.venv`, `data`, `runs`); exit codes 0–7 mean success.

## 2. Run the new analyses  ☁️

Open `notebooks/colab_run_pipeline.ipynb` from GitHub in Colab, keep the options of cell 1 (`RUN_REVIEW_ANALYSES = True`) and **Runtime → Run all**. Finished runs are reused; cell 10 adds `review/` to every run folder in Drive and writes the review tables and figures. Download `MyDrive/glaucoma-probe/comprehensive_results.zip` and the folder `MyDrive/glaucoma-probe/paper_generated`.

## 3. Archive the results in the repository  🪟

```powershell
cd C:\glaucoma-latent-behavior-probe
Remove-Item $HOME\Downloads\cr -Recurse -Force -ErrorAction SilentlyContinue
Expand-Archive $HOME\Downloads\comprehensive_results.zip -DestinationPath $HOME\Downloads\cr -Force
robocopy $HOME\Downloads\cr\runs\study1_reference\review reference_results\study1_colab\review /E
Get-ChildItem $HOME\Downloads\cr\runs\study2 -Directory | ForEach-Object {
  if (Test-Path "$($_.FullName)\review") { robocopy "$($_.FullName)\review" "reference_results\study2_colab\$($_.Name)\review" /E }
}
Expand-Archive $HOME\Downloads\paper_generated*.zip -DestinationPath $HOME\Downloads\pg -Force
Copy-Item $HOME\Downloads\pg\paper_generated\* paper\generated\ -Force
git add -A
git commit -m "Review-analysis results (Study 1 and Study 2)"
git push origin main
```

If the extracted Drive folder has no `paper_generated` subfolder, use `$HOME\Downloads\pg\*`.

## 4. Zenodo (one time)  🌐

Sign in at <https://zenodo.org> with **Log in with GitHub**, open <https://zenodo.org/account/settings/github/> and check that `petro-tshakwanda/glaucoma-latent-behavior-probe` is switched **On** (it already is if v1.1.0 was archived).

## 5. Create the release  🪟

```powershell
git tag -a v1.3.0 -m "Revised manuscript (peer review round 1)"
git push origin v1.3.0
gh release create v1.3.0 --title "v1.3.0 - revision analyses" --notes "Adds scripts 18-22 (paired comparisons with simpler detectors, calibration reliability, early-warning evidence, alert attribution, progression with repeat noise and parameter sensitivity, site recalibration, overhead, perturbation figure, aggregation) and the revised manuscript."
```

Zenodo adds the release as a **new version** of the existing record and mints a new **version DOI**; the **concept DOI** (all versions) stays the same. Both are shown on the record page (<https://doi.org/10.5281/zenodo.24913141> → "Versions").

## 6. Cite the new version  🪟

The paper should cite the version that contains the reported analyses (v1.3.0):

```powershell
$old = '10.5281/zenodo.25077644'
$new = '10.5281/zenodo.NNNNNNNN'                     # the v1.3.0 version DOI from Zenodo
foreach ($f in 'paper\manuscript.tex','CITATION.cff','README.md') {
  (Get-Content $f -Raw) -replace [regex]::Escape($old), $new | Set-Content $f -NoNewline
}
Select-String -Path paper\manuscript.tex,CITATION.cff,README.md -Pattern 'zenodo'
git commit -am "Cite Zenodo v1.3.0"
git push origin main
```

In `README.md`, keep the v1.1.0 DOI on its own line if you want both listed. Recompile the manuscript on Overleaf (zip `paper\`, **New project → Upload project**).
