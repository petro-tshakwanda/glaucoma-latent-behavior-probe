# Latent-space behavioral integrity monitoring for glaucoma AI

Code and reproducibility package for:

> F. Mpiana Mukinayi, P. M. Tshakwanda, H. Kumar, N. K. Mulenda. *Latent-Space Behavioral Integrity Monitoring of OCT-Based Glaucoma Classifiers: An Unsupervised, Non-Intrusive Probe for Early Warning.* Submitted to *Diagnostics* (MDPI), 2026.

A glaucoma classifier is trained on OCT retinal-nerve-fiber-layer thickness (RNFLT) maps from the public Harvard-GDP dataset and then **frozen**. A passive probe attached to its final latent vector learns the model's normal internal behavior without labels. It scores every new acquisition with a **Behavioral Integrity Score (BIS, 0–100)** and issues graded *watch/alert* warnings at a chosen nominal false-alert rate. The probe never changes the model's weights or outputs.

* **Study 1 (reference run):** ResNet-50, six perturbation families. BIS AUROC 0.868 (95 % CI 0.854–0.880) versus predictive-entropy AUROC 0.367: the perturbed model became *more* confident.
* **Study 2 (extended validation):** 5 ResNet-50 + 3 DenseNet-121 seeds; 12 perturbation families including OCT-specific artifacts; a balanced design on all test maps; structural-progression versus technical-drift trajectories; weight tuning with held-out families; repeat-variability sensitivity; an age-based population shift; a subgroup false-alert audit; a deep ensemble.

* **Revision analyses (v1.3.0, requested by the peer reviewers; no retraining):** paired comparison of the BIS with simpler detectors (full-latent Mahalanobis, PCA residual, deep k-NN, entropy) with patient-bootstrap CIs of the differences; reliability of the alert calibration (composition and size of the calibration set); early-warning evidence (next-visit error risk after an alert; trajectory accounting of the lead-time figure); component attribution of alerts; simulated RNFL thinning with and without repeat-scan noise and its parameter sensitivity; site recalibration under larger repeat variability; computational overhead; subgroup CIs; a perturbation-example figure on a synthetic template (`scripts/18`-`22`). All Study 1 numbers, tables and figures of the revised manuscript are generated from one run of the released code (`scripts/22_aggregate_revision.py`).
* **Review analyses (v1.2.0, CPU only, no retraining):** sensitivity to the PCA dimension, observability of each perturbation along the pipeline, false alerts of the full alert policy with patient-bootstrap CIs, timing against prediction change and error, entropy after isotonic recalibration, architecture operating profiles and a non-compensatory aggregation (`scripts/16_review_analyses.py`, `scripts/17_aggregate_review.py`).
* **Study 3 (real-data toolkit):** site recalibration from real repeat scans, true longitudinal / external evaluation (device changes, confirmed progression) and blinded clinician review for shadow deployment, run on your own OCT thickness maps (`scripts/14_study3_real_data.py`; REPRODUCE.md, Section C).

Archived releases (Zenodo): v1.1.0 https://doi.org/10.5281/zenodo.24913141; v1.2.x https://doi.org/10.5281/zenodo.25077644; the DOI of each new version is listed on that record page (see [docs/RELEASE.md](docs/RELEASE.md)).

> ⚠️ Research use only. Not a medical device. Never use for patient care.

## Reproduce

**Step-by-step instructions for Google Colab and Windows 11: [REPRODUCE.md](REPRODUCE.md).**

```bash
pip install -r requirements.txt            # Windows: requirements-windows.txt
python -m pytest -q -m "not slow"          # 17 unit tests, no data needed
python scripts/run_study.py --study 1 --data-dir data/harvard_gdp --out runs --accept-license
python scripts/run_study.py --study 2 --profile full --data-dir data/harvard_gdp --out runs --accept-license
```

## Layout

```
src/glaucoma_probe/   config, data, preprocess, model, probe (BIS), perturb, evaluate
scripts/              run_study.py (runner); stages 01-12; 13 sex/demographic re-audit; 14 Study 3; 15 example manifests; 16-17 review analyses
configs/              default.yaml (Study 1), study2.yaml, smoke_*.yaml (offline tests)
reference_results/    Study 1 metrics + tolerances; study1_colab/ (reproduction), study2_colab/ (Study 2 results in the paper),
                      study3_rehearsal_simulated/ (workflow test on simulated data)
notebooks/            colab_run_pipeline.ipynb (comprehensive Colab runner); executed Study 1 notebook
paper/                LaTeX source (MDPI); paper/generated/ is written by the Study 2 aggregation
tests/                unit tests and end-to-end synthetic smoke tests (Study 1 and Study 2)
```

## Data

Harvard-GDP (Luo et al., ICCV 2023), <https://huggingface.co/datasets/harvardairobotics/Harvard-GDP>, CC BY-NC-ND 4.0. It is not redistributed here; `scripts/01_download_data.py` fetches it after you accept the licence.

## Citation and licence

See [CITATION.cff](CITATION.cff). Code: MIT ([LICENSE](LICENSE)).
