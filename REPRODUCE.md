# Reproducing the experiments on Google Colab or Windows 11

This guide reproduces every number, table and figure in

> *Latent-Space Behavioral Integrity Monitoring of an OCT-Based Glaucoma Classifier: An Unsupervised, Non-Intrusive Probe for Preventive Safety*
> F. Mpiana, P. M. Tshakwanda, H. Kumar, N. Kasoro. Submitted to *Diagnostics* (MDPI).

Repository: <https://github.com/petro-tshakwanda/glaucoma-latent-behavior-probe>

| Part | What it is | Data needed | Compute |
|---|---|---|---|
| **Study 1** | single-seed reference experiment (paper Sections 3.1–3.7) | Harvard-GDP (public) | ≈ 30 min, one GPU |
| **Study 2** | 5 ResNet-50 + 3 DenseNet-121 seeds + age-shift run; 12 families; progression; weights; repeat variability; subgroup audit; ensemble (Section 3.8) | Harvard-GDP | ≈ 4–6 h Colab T4, ≈ 1.5–2.5 h A100 |
| **Sex re-audit** | reads sex and redoes the subgroup audit of existing runs, no retraining | Harvard-GDP | ≈ 2 min, CPU |
| **Study 3** | real-data validation: site recalibration from real repeat scans, true longitudinal / external evaluation (device changes, confirmed progression), blinded clinician review for shadow deployment (Section 4.5) | **your own** OCT RNFLT maps (manifest) | minutes |

Every stage writes a `.done_<stage>` marker, so **re-running a command resumes where it stopped**, and runs already finished (e.g. your Study 2 runs in Drive) are reused.

Where each step runs:

| Tag | Where |
|---|---|
| 🌐 **BROWSER** | a web page |
| ☁️ **COLAB** | a code cell of the Colab notebook |
| 🪟 **POWERSHELL** | Windows 11 PowerShell |
| 🐧 **UBUNTU (WSL)** | the Ubuntu terminal inside Windows 11 (WSL2) |

---

## 0. Before you start

🌐 **BROWSER**

1. Read the Harvard-GDP licence at <https://huggingface.co/datasets/harvardairobotics/Harvard-GDP> (CC BY-NC-ND 4.0: non-commercial research, no redistribution).
2. Create a Hugging Face **read** token at <https://huggingface.co/settings/tokens> (optional; it speeds up the 9.5 GB download).
3. Free space: ≈ 2 GB in Google Drive (Colab) or ≈ 25 GB on disk (Windows).

---

## Route A – Google Colab (recommended)

### A1. Open the notebook  🌐 BROWSER

1. <https://colab.research.google.com> → **File → Open notebook → GitHub** → paste the repository URL → open **`notebooks/colab_run_pipeline.ipynb`**.
2. **Runtime → Change runtime type → T4 GPU** (A100/L4 with Colab Pro) → **Save**.
3. (Optional) 🔑 **Secrets** → add `HF_TOKEN` → enable notebook access.

### A2. Options  ☁️ COLAB – cell 1

```python
ACCEPT_LICENSE = True          # after reading the licence
RUN_STUDY_1 = True             # reference run
STUDY_2_PROFILE = 'full'       # 'full', 'quick' or 'none' (finished runs are reused)
REAUDIT_SEX = True             # adds sex to the subgroup audit of all runs
RUN_REVIEW_ANALYSES = True     # Sections 2.10/3.9 (CPU, re-uses saved latents, no retraining)
RUN_REVISION_ANALYSES = True   # reviewer-requested analyses, v1.3.0 (GPU ~30-40 min, no retraining)
STUDY_3_REHEARSAL = True       # rehearses Study 3 on SIMULATED example data (workflow test only)
STUDY_3_REPEATS_CSV = ''       # your real repeat-scan manifest (see Section C)
STUDY_3_LONGITUDINAL_CSV = ''  # your real longitudinal / external manifest (see Section C)
STUDY_3_SITE = 'siteA'
STUDY_3_RUN = 'resnet50_seed2026'
```

### A3. Run  ☁️ COLAB – Runtime → Run all

| Cell | Action | Expected output |
|---|---|---|
| 2 | mount Google Drive | `Mounted at /content/drive` |
| 3 | clone / update the repository | latest commit printed |
| 4 | TensorFlow 2.20.0 (restart once if asked: Runtime → Restart session → Run all) | GPU listed |
| 5 | unit tests | `17 passed` (or more) |
| 6 | Harvard-GDP maps (downloaded once, cached in Drive) | `RNFLT maps available: 1000` |
| 7 | Study 1 | run summary + comparison with the paper's values |
| 8 | Study 2 (skips finished runs) | `Aggregated 9 runs` |
| 9 | sex re-audit | raw sex values, `sex counts: {'female': …, 'male': …}`, updated fairness table |
| 10 | review analyses: PCA dimension, observability, alert policy with CIs, timing, entropy recalibration, architecture profile, aggregation (2–5 min per run, CPU) | a table per run, then the content of `review_macros.tex` |
| 11 | revision analyses (v1.3.0): steps 18 (all runs, CPU), 19 (Study 2 ResNet-50 runs, GPU), 20 (timing), 21 (figure) and 22 (aggregation) | tables per run, then `Revision assets written …; macros still pending: none` |
| 12 | Study 3: rehearsal and/or your real manifests | `site_calibration.json`, `study3_results.json`, review queue |
| 13 | paper assets + **`MyDrive/glaucoma-probe/comprehensive_results.zip`** | `Wrote …` |

Disconnected? Reconnect and **Run all** again with the same options.

### A4. Update the manuscript  🌐 BROWSER (Overleaf)

Replace the repository's `paper/generated/` with `MyDrive/glaucoma-probe/paper_generated/`, zip `paper/`, upload it to Overleaf (**New project → Upload project**) and recompile. Send `comprehensive_results.zip` to the corresponding author for the text update (e.g. the sex results enter the paper automatically through `\SiiSexNote`, the review analyses through `generated/review_macros.tex` and the `tab_rv_*`/`fig_rv_*` files, and the revision analyses through `generated/revision_macros.tex` and the `tab_s1_*`, `tab_rv2_*`, `fig_s1_*` and `fig_rv2_*` files).

---

## Route B – Windows 11

* **B-1 Native Windows (CPU):** tests, sex re-audit, Study 3, Study 1 (several hours). Not practical for Study 2.
* **B-2 WSL2 + NVIDIA GPU:** everything, including Study 2.

### B-1. Native Windows 11  🪟 POWERSHELL

```powershell
winget install -e --id Python.Python.3.12
winget install -e --id Git.Git
# reopen PowerShell
cd $HOME\Documents
git clone https://github.com/petro-tshakwanda/glaucoma-latent-behavior-probe.git
cd glaucoma-latent-behavior-probe
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\Activate.ps1
pip install -r requirements-windows.txt
python -m pytest -q -m "not slow"                                   # 17 passed
huggingface-cli login                                               # optional
python scripts\01_download_data.py --data-dir data\harvard_gdp --accept-license
python scripts\run_study.py --study 1 --data-dir data\harvard_gdp --out runs --accept-license
```

Copy your Study 2 runs from Google Drive (`MyDrive/glaucoma-probe/runs/study2`) to `runs\study2` to run the sex re-audit and Study 3 locally:

```powershell
python scripts\13_refresh_demographics.py --study-root runs\study2 --data-dir data\harvard_gdp --show-sex-values
python scripts\13_refresh_demographics.py --study-root runs\study2 --data-dir data\harvard_gdp
python scripts\13_refresh_demographics.py --study-root runs --data-dir data\harvard_gdp --no-aggregate   # Study 1 run
```

Revision analyses (v1.3.0). Step 18 needs only the run folders; steps 19-20 also need the maps in `data\harvard_gdp` and the model checkpoints in each run folder (`checkpoints\`):

```powershell
python scripts\18_revision_analyses.py --run-dir runs\study1_reference
Get-ChildItem runs\study2 -Directory | Where-Object { Test-Path "$($_.FullName)\config.json" } | ForEach-Object { python scripts\18_revision_analyses.py --run-dir $_.FullName }
Get-ChildItem runs\study2 -Directory -Filter "resnet50_seed20??" | ForEach-Object { python scripts\19_revision_inference.py --run-dir $_.FullName }
python scripts\20_overhead_benchmark.py --run-dir runs\study2\resnet50_seed2026
python scripts\20_overhead_benchmark.py --run-dir runs\study2\densenet121_seed2026
python scripts\21_figure_perturbations.py
python scripts\22_aggregate_revision.py --study1 runs\study1_reference --study2-root runs\study2
```

Review analyses (CPU only, no data needed: they re-use the latents saved in each run folder):

```powershell
python scripts\16_review_analyses.py --run-dir runs\study1_reference
Get-ChildItem runs\study2 -Directory | Where-Object { Test-Path "$($_.FullName)\latents\stress_latents.npz" } | ForEach-Object { python scripts\16_review_analyses.py --run-dir $_.FullName }
python scripts\17_aggregate_review.py --study1 runs\study1_reference --study2-root runs\study2
```

Runs analysed with an earlier version only need the new quality-rule analysis: add `--only quality_rule` to the `16_review_analyses.py` commands (about 1 min per run).

### B-2. WSL2 + NVIDIA GPU  🪟 POWERSHELL (Administrator), then 🐧 UBUNTU (WSL)

```powershell
wsl --install -d Ubuntu-24.04          # restart Windows when asked; install the Windows NVIDIA driver
```

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip git
git clone https://github.com/petro-tshakwanda/glaucoma-latent-behavior-probe.git && cd glaucoma-latent-behavior-probe
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-gpu.txt
nvidia-smi && python -m pytest -q -m "not slow"
python scripts/run_study.py --study 1 --data-dir data/harvard_gdp --out runs --accept-license
python scripts/run_study.py --study 2 --profile full --data-dir data/harvard_gdp --out runs --accept-license
python scripts/13_refresh_demographics.py --study-root runs/study2 --data-dir data/harvard_gdp
for rd in runs/study1_reference runs/study2/*/; do python scripts/16_review_analyses.py --run-dir "$rd"; done
python scripts/17_aggregate_review.py --study1 runs/study1_reference --study2-root runs/study2
```

Results: `\\wsl$\Ubuntu-24.04\home\<user>\glaucoma-latent-behavior-probe\runs` in File Explorer.

---

## C. Study 3 with your own data (closing the remaining gaps)

Study 3 needs data that no public dataset provides (Section 4.5 of the paper): real repeat scans, true follow-up series with device changes and confirmed progression, scans from another institution or device, and clinician review. The code is ready; **the data must come from a clinical partner, under that site's ethics approval and data-use agreement, de-identified before use.**

### C1. Prepare the maps and manifests  (at the clinical site)

1. Export each scan's **RNFL thickness map** (peripapillary 6 × 6 mm cube) from the device review software as `.npy`/`.npz` (micrometres) or as an image whose pixel values convert to micrometres (`--um-scale`, `--um-offset`). Maps are resized to 225 × 225.
2. Pseudonymise identifiers. Write two CSV files:

**`repeats.csv`** – real test–retest scans (≥ 2 scans of the same eye in one session, ≥ 10 patients, ideally ≥ 50):

| patient_id | eye_id | session_id | visit_time | image_path |
|---|---|---|---|---|
| P001 | P001_OD | S001 | 2027-02-01 | maps/P001_OD_s1_a.npy |
| P001 | P001_OD | S001 | 2027-02-01 | maps/P001_OD_s1_b.npy |

**`longitudinal.csv`** – follow-up series (≥ 3 visits per eye) and/or external scans:

| patient_id | eye_id | visit_time | image_path | device | glaucoma | progression | quality_flag | signal_strength |
|---|---|---|---|---|---|---|---|---|
| P001 | P001_OD | 2024-03-01 | maps/P001_OD_v1.npy | Cirrus5000 | 1 | 0 | 0 | 8 |

`device` (a change within an eye marks a device-change visit), `glaucoma` (reference diagnosis), `progression` (confirmed eye-level progression), `quality_flag` and `signal_strength` are optional; include what the site has.

### C2. Run  ☁️ COLAB (cell 11, set the CSV paths in cell 1) or 🪟 POWERSHELL / 🐧 UBUNTU

```bash
RUN=runs/study2/resnet50_seed2026
python scripts/14_study3_real_data.py recalibrate    --run-dir $RUN --manifest site/repeats.csv      --out runs/study3/siteA
python scripts/14_study3_real_data.py evaluate       --run-dir $RUN --manifest site/longitudinal.csv --out runs/study3/siteA --use-site-calibration
python scripts/14_study3_real_data.py review-queue   --out runs/study3/siteA
```

Rehearse first on simulated examples: `python scripts/15_make_example_manifests.py --run-dir $RUN --out data/example_site` (never report these numbers).

Outputs in `runs/study3/siteA/`:
* `site_calibration.json`, `recalibration_crossfit.csv` – site thresholds from real repeats; false-alert rate of development vs site thresholds on held-out patients (**site-specific recalibration**).
* `study3_results.json` – external clinical AUROC with CI, BIS shift versus the development data, device-change detection, poor-quality detection, alert rates in progressing vs stable eyes (**true longitudinal and external validation**).
* `review_queue_for_clinicians.csv` (to reviewers) and `review_key_DO_NOT_SHARE.csv` (study team).

### C3. Shadow deployment and clinician review

1. Run `evaluate` + `review-queue` on each month's scans while the model runs in **shadow mode** (alerts are logged, never shown in clinical care).
2. Two clinicians independently fill the blank columns of `review_queue_for_clinicians.csv` (they see the scans, not the alert level; flagged and randomly sampled normal scans are mixed). Stack both reviewers' rows into one CSV with a `reviewer_id` column.
3. Analyse:

```bash
python scripts/14_study3_real_data.py analyze-reviews --out runs/study3/siteA --reviews completed_reviews.csv
```

→ `review_analysis.json`: PPV of alerts for a confirmed technical problem, NPV of "normal", sampling-weighted sensitivity, Cohen's κ between reviewers (**prospective shadow deployment**).

---

## D. Publish the code and get the archived release DOI

See [docs/RELEASE.md](docs/RELEASE.md).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `… re-run with --accept-license` | Read the licence, add `--accept-license` / `ACCEPT_LICENSE = True`. |
| Slow download / HTTP 429 | Add `HF_TOKEN` (Colab) or `huggingface-cli login`; or download `Dataset/dataset.zip` in the browser and pass `--archive`. |
| Sex counts all unknown | Cell 9 needs internet for the metadata table; run `--show-sex-values` and check the field names it prints. |
| Colab disconnected | Reconnect, **Run all** with the same options. |
| Cell 10: `skip (no saved latents)` | That run folder lacks `latents/` (e.g. copied without it); re-run the run with `run_study.py`, or copy the full folder from Drive. |
| Cell 10: out of memory | Use a High-RAM runtime, or run `16_review_analyses.py` with `--dims 16,48,128,none`. |
| PowerShell: scripts disabled | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| WSL: no GPU | Update the Windows NVIDIA driver, `wsl --update`, reopen Ubuntu. |
| Study 3: `Need repeat scans from at least 10 patients` | Add more repeat sessions; recalibration needs ≥ 10 patients (≥ 50 recommended). |
| Study 3: map orientation differs | Use `--flip-left-eyes` if left eyes are stored unmirrored; check a few maps visually against Harvard-GDP examples. |
