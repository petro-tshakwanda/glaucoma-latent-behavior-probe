# Reproducing the experiments on Google Colab or Windows 11

This guide reproduces every number, table and figure in

> *Latent-Space Behavioral Integrity Monitoring of an OCT-Based Glaucoma Classifier: An Unsupervised, Non-Intrusive Probe for Preventive Safety*
> F. Mpiana, P. M. Tshakwanda, H. Kumar, N. Kasoro. Submitted to *Diagnostics* (MDPI).

Repository: <https://github.com/petro-tshakwanda/glaucoma-latent-behavior-probe>

The paper has two studies, and both are run by one command, `scripts/run_study.py`:

| Study | What it is | Runs | Compute (one GPU) |
|---|---|---|---|
| **Study 1** (reference) | the single-seed experiment reported in Section 3 | 1 run, ResNet-50 | ≈ 30 min |
| **Study 2** (extended validation) | 5 ResNet-50 seeds + 3 DenseNet-121 seeds + 1 age-shift run; 12 perturbation families; balanced nominal/perturbed design; structural-progression trajectories; weight tuning with held-out families; repeat-variability sensitivity; subgroup audit; deep ensemble | 9 runs + aggregation | ≈ 4–6 h on a Colab T4, ≈ 1.5–2.5 h on an A100 |

Every stage writes a `.done_<stage>` marker, so **re-running the same command resumes where it stopped** (useful when Colab disconnects).

Each step is tagged with **where** it runs:

| Tag | Where |
|---|---|
| 🌐 **BROWSER** | a web page |
| ☁️ **COLAB** | a code cell in the Google Colab notebook |
| 🪟 **POWERSHELL** | Windows 11 PowerShell (Start → type *PowerShell* → Windows PowerShell) |
| 🐧 **UBUNTU (WSL)** | the Ubuntu terminal that runs inside Windows 11 (WSL2) |

---

## 0. Before you start (both routes)

🌐 **BROWSER**

1. Read the Harvard-GDP dataset card and licence: <https://huggingface.co/datasets/harvardairobotics/Harvard-GDP>. The licence is **CC BY-NC-ND 4.0**: non-commercial research only, no redistribution. You will confirm acceptance with `--accept-license` (Windows) or `ACCEPT_LICENSE = True` (Colab).
2. Create a free Hugging Face account and a **read** token at <https://huggingface.co/settings/tokens>. It is optional, but anonymous downloads of the 9.5 GB archive are slow and rate-limited.
3. Have ≈ 25 GB of free disk (Windows) or ≈ 2 GB of free Google Drive space (Colab; only the extracted maps and results are kept in Drive).

---

## Route A – Google Colab (recommended)

### A1. Open the notebook  🌐 BROWSER

1. Go to <https://colab.research.google.com> → **File → Open notebook → GitHub**.
2. Paste `https://github.com/petro-tshakwanda/glaucoma-latent-behavior-probe` and open **`notebooks/colab_run_pipeline.ipynb`**.
3. **Runtime → Change runtime type → T4 GPU** (or A100/L4 with Colab Pro) → **Save**.
4. (Optional) Left sidebar 🔑 **Secrets** → **Add new secret**: name `HF_TOKEN`, value = your token → switch on **Notebook access**.

### A2. Set the options  ☁️ COLAB – cell 1

Edit the first cell, then run it (Shift+Enter):

```python
ACCEPT_LICENSE = True     # only after reading the Harvard-GDP licence (step 0.1)
RUN_STUDY_1    = True     # reproduce the reference run (~30 min)
STUDY_2_PROFILE = "full"  # "full" (paper), "quick" (2+1 seeds + age shift, ~1/2 the time) or "none"
```

### A3. Run everything  ☁️ COLAB – Runtime → Run all

The notebook then does the following, one cell per step:

| Cell | What it does | Expected output |
|---|---|---|
| 2 | Mounts Google Drive (approve the pop-up) and creates `MyDrive/glaucoma-probe/` | `Mounted at /content/drive` |
| 3 | Clones (or updates) the repository into `/content/glaucoma-latent-behavior-probe` | `HEAD is now at …` |
| 4 | Installs the pinned packages; if Colab's TensorFlow is not 2.20.0 it installs it and **asks you to restart** | `TensorFlow 2.20.0` and a GPU listed |
| 5 | Runs the 13 unit tests | `13 passed` |
| 6 | Gets the data: re-uses `MyDrive/glaucoma-probe/data` if present; otherwise downloads the archive to the Colab disk, extracts the 1,000 RNFLT maps, copies them to Drive and deletes the archive | `RNFLT maps available: 1000` |
| 7 | **Study 1** (if `RUN_STUDY_1`) – results in `MyDrive/glaucoma-probe/runs/study1_reference` | prints the reproduction check (see A5) |
| 8 | **Study 2** (profile) – runs in `MyDrive/glaucoma-probe/runs/study2/…`, then aggregates | `Aggregated 9 runs` and the list of Study 2 values |
| 9 | Copies the paper assets (`paper/generated/`) to Drive and writes **`MyDrive/glaucoma-probe/study2_results.zip`** (tables, figures, metrics; no model weights) | `Wrote …/study2_results.zip` |

> **If Colab disconnects** (common on the free tier after a few hours): reconnect, keep the same options, choose **Runtime → Run all** again. Completed stages are skipped; the run continues from the last unfinished stage.
> **If cell 4 asks for a restart:** choose **Runtime → Restart session**, then **Run all** again.

### A4. Optional: run one Study 2 run at a time  ☁️ COLAB

To spread the work over several sessions, add a cell:

```python
!python scripts/run_study.py --study 2 --profile full --data-dir /content/data/harvard_gdp \
        --out /content/drive/MyDrive/glaucoma-probe/runs --only resnet50_seed2027 --accept-license
```

Run names: `resnet50_seed2026` … `resnet50_seed2030`, `densenet121_seed2026` … `densenet121_seed2028`, `resnet50_seed2026_ageshift`. The aggregation step (cell 8 or 9) can be run at any time and uses every finished run.

### A5. Check the results  ☁️ COLAB or 🌐 Google Drive

* **Study 1**: `runs/study1_reference/reports/run_summary.md` and `comparison_with_reference.csv`. Each headline metric is compared with the paper's values (`reference_results/june2026_colab_gpu.json`). The tolerance is ±0.05 for clinical metrics, ±0.03 for probe AUROC and ±0.08 for sensitivities, because GPU kernels are not bit-identical across hardware. Expected reference values: clinical test AUROC 0.881; BIS AUROC 0.868; BIS sensitivity at 5 % FPR 0.654; predictive-entropy AUROC 0.367.
* **Study 2**: `runs/study2/aggregate/` (`per_run_metrics.csv`, `macro_values.json`, `ensemble_metrics.json`, `fairness_resnet_mean.csv`, …) and the paper assets in `paper_generated/`.

### A6. Rebuild the manuscript with your Study 2 numbers  🌐 BROWSER (Overleaf)

1. Download the repository's `paper/` folder (or the ZIP from GitHub) and replace `paper/generated/` with `MyDrive/glaucoma-probe/paper_generated/`.
2. Overleaf → **New project → Upload project** → upload the `paper` folder as a ZIP → **Recompile**. Every `[pending run]` marker is replaced by your numbers, tables and figures.

---

## Route B – Windows 11

Two options:

* **B-1 Native Windows (CPU only)** – simplest; enough for tests, the smoke runs and Study 1 (several hours). The full Study 2 on a CPU is impractical (expect days).
* **B-2 WSL2 + NVIDIA GPU** – needed for Study 2 on your own PC. TensorFlow has no native-Windows GPU support, so the GPU route runs Ubuntu inside Windows.

### B-1. Native Windows 11 (CPU)

**B-1.1 Install the tools**  🪟 POWERSHELL

```powershell
winget install -e --id Python.Python.3.12
winget install -e --id Git.Git
```

Close and reopen PowerShell, then check: `py -3.12 --version` → `Python 3.12.x`; `git --version`.
Enable long paths once (PowerShell **as Administrator**), then reopen a normal PowerShell:

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
```

**B-1.2 Get the code and create the environment**  🪟 POWERSHELL

```powershell
cd $HOME\Documents
git clone https://github.com/petro-tshakwanda/glaucoma-latent-behavior-probe.git
cd glaucoma-latent-behavior-probe
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned      # answer Y; allows the activation script
.\.venv\Scripts\Activate.ps1                              # prompt now starts with (.venv)
python -m pip install --upgrade pip
pip install -r requirements-windows.txt
python -c "import tensorflow as tf; print(tf.__version__)"   # -> 2.20.0
```

**B-1.3 Verify the code (no data needed)**  🪟 POWERSHELL

```powershell
python -m pytest -q -m "not slow"                                              # 13 passed (~10 s)
python scripts\run_study.py --study 1 --profile smoke --data-dir data\synthetic --out runs   # ~3 min
python scripts\run_study.py --study 2 --profile smoke --data-dir data\synthetic --out runs   # ~10 min
python scripts\12_aggregate_study2.py --placeholders                           # restore 'pending' paper assets
```

The smoke runs use 80 synthetic maps and random weights: their numbers are meaningless, and the Study 1 smoke comparison correctly reports most metrics outside tolerance.

**B-1.4 Download the data**  🪟 POWERSHELL

```powershell
huggingface-cli login                         # optional: paste your read token
python scripts\01_download_data.py --data-dir data\harvard_gdp --accept-license
```

Expected last line: `RNFLT maps available: 1000 under data\harvard_gdp`. If you already have `dataset.zip`, add `--archive C:\path\to\dataset.zip`.

**B-1.5 Run Study 1 (CPU)**  🪟 POWERSHELL

```powershell
python scripts\run_study.py --study 1 --data-dir data\harvard_gdp --out runs --accept-license
type runs\study1_reference\reports\run_summary.md
Import-Csv runs\study1_reference\reports\comparison_with_reference.csv | Format-Table
```

Running stages one at a time is equivalent, e.g. `python scripts\03_train_clinical.py --run-dir runs\study1_reference`. The order is 02 → 03 → 04 → 05 → 06 → 07.

### B-2. Windows 11 + NVIDIA GPU through WSL2 (for Study 2)

**B-2.1 Install WSL2 with Ubuntu**  🪟 POWERSHELL (as Administrator)

```powershell
wsl --install -d Ubuntu-24.04
```

Restart Windows when asked. Ubuntu opens and asks for a Linux user name and password.

**B-2.2 NVIDIA driver**  🌐 BROWSER → Windows

Install the current **Windows** NVIDIA Game Ready/Studio driver from <https://www.nvidia.com/Download/index.aspx>. Do **not** install a Linux driver inside WSL: the Windows driver provides the GPU to WSL2. Check in 🐧 UBUNTU (WSL): `nvidia-smi` lists your GPU.

**B-2.3 Environment**  🐧 UBUNTU (WSL)

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip git
cd ~ && git clone https://github.com/petro-tshakwanda/glaucoma-latent-behavior-probe.git
cd glaucoma-latent-behavior-probe
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements-gpu.txt
python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
python -m pytest -q -m "not slow"
```

Keep the repository and data inside the Linux file system (`~/…`), not under `/mnt/c/…`, which is much slower.

**B-2.4 Run both studies**  🐧 UBUNTU (WSL)

```bash
huggingface-cli login     # optional
python scripts/run_study.py --study 1 --data-dir data/harvard_gdp --out runs --accept-license
python scripts/run_study.py --study 2 --profile full --data-dir data/harvard_gdp --out runs --accept-license
```

If interrupted, run the same command again to resume. Results: `runs/study1_reference/…`, `runs/study2/aggregate/…`, and the paper assets in `paper/generated/`.

**B-2.5 Open the results in Windows**  🪟 File Explorer

Go to `\\wsl$\Ubuntu-24.04\home\<your-linux-user>\glaucoma-latent-behavior-probe\runs`.

---

## What each Study 2 analysis answers (manuscript Section 2.9)

| Script | Question | Main output |
|---|---|---|
| `05_stress_benchmark.py` | detection of 12 perturbation families on all 150 test maps, balanced design | `tables/probe_benchmark_metrics.csv` |
| `06_extended_analyses.py` | k-NN baseline, per-family results, error anticipation, subgroup false alerts and accuracy | `tables/per_family_metrics.csv`, `subgroup_*.csv` |
| `08_progression_vs_drift.py` | can the probe tell simulated structural thinning from technical drift? | `tables/progression_vs_drift_contrasts.csv` |
| `09_weight_lofo.py` | do tuned BIS weights generalise to a perturbation family not used for tuning? | `tables/weight_lofo.csv` |
| `10_repeat_sensitivity.py` | how much do false-alert rates depend on the true repeat-scan variability? | `tables/repeat_sensitivity.csv` |
| `11_population_shift.py` | does BIS flag a natural population shift (trained on younger, tested on older patients)? | `tables/population_shift.csv` |
| `12_aggregate_study2.py` | mean ± SD over seeds and backbones, deep ensemble, paper tables/figures/macros | `runs/study2/aggregate/`, `paper/generated/` |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `RuntimeError: … re-run with --accept-license` | Read the licence (step 0), add `--accept-license` / set `ACCEPT_LICENSE = True`. |
| Hugging Face download slow or HTTP 429 | Add the `HF_TOKEN` secret (Colab) or run `huggingface-cli login`; or download `Dataset/dataset.zip` in the browser and pass `--archive`. |
| Colab: `No GPU` | Runtime → Change runtime type → GPU; re-run. |
| Colab disconnected | Reconnect and **Run all** with the same options; finished stages are skipped. |
| Colab Drive quota full | Only `data/harvard_gdp/rnflt_maps` (< 1 GB) and `runs/` are kept in Drive; delete old `runs/*/checkpoints` and `runs/*/latents` folders if needed. |
| PowerShell: `running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. |
| Windows: path too long errors | Enable long paths (B-1.1) and clone into a short folder such as `C:\gp`. |
| WSL: TensorFlow lists no GPU | Update the Windows NVIDIA driver, run `wsl --update` in PowerShell, reopen Ubuntu. |
| Out-of-memory | Set `batch_size: 8` in `configs/study2.yaml` (Study 2) or `configs/default.yaml` (Study 1), delete the affected run folder and re-run. |
| Study 1 metrics far outside tolerance | Compare `split_summary.json` (700/150/150) and `intensity_stats.json` (−2.0 to 210.0) with the paper; check TensorFlow 2.20.0. |
