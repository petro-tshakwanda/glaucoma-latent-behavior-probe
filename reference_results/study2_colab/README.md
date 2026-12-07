# Study 2 results reported in the manuscript

Outputs of the Study 2 run (Google Colab GPU, Python 3.13.16, TensorFlow 2.20.0, code commit 79eb01b,
6 December 2026): 5 ResNet-50 runs, 3 DenseNet-121 runs and 1 age-stratum run. Tables, metrics, reports and
configurations only (no model weights; the large per-visit score files are omitted).

* `aggregate/` – values used in the paper (`macro_values.json`), per-run metrics, deep ensemble, per-family means,
  and the patient-level subgroup audit (`fairness_resnet_patient_level.csv`, `fairness_tests_patient_level.csv`).
* Re-create the paper assets from these files (no GPU): `python scripts/12_aggregate_study2.py --study-root reference_results/study2_colab`

Known issue in this run: the sex field was not extracted (all patients "unknown"). Re-audit without retraining
(needs the data files): `python scripts/13_refresh_demographics.py --study-root <your runs/study2> --data-dir <data> --show-sex-values`.
