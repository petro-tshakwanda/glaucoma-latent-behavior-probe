#!/usr/bin/env python
"""Step 6 - additional analyses (manuscript Section 2.9; not part of the reported run):
  * deep k-NN baseline (k = 10) in the probe's PCA space
  * per-corruption-family detection results
  * error anticipation: does a low BIS flag visits where the classifier is wrong?
  * selective deferral and risk-coverage curves (BIS vs predictive entropy)
  * subgroup false-alert audit on ALL nominal test acquisitions (clean + benign repeat)

  python scripts/06_extended_analyses.py --run-dir runs/main
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tensorflow import keras  # noqa: E402

from glaucoma_probe.cli import base_parser, require, setup  # noqa: E402
from glaucoma_probe import evaluate as E  # noqa: E402
from glaucoma_probe.probe import create_nominal_pairs  # noqa: E402
from glaucoma_probe.utils import load_json, save_json, save_table  # noqa: E402

a = base_parser(__doc__).parse_args()
cfg, d = setup(a)
idx = pd.read_csv(d.root / "index.csv")
stats = load_json(d.root / "intensity_stats.json")
probe = joblib.load(d.probe / "behavioral_integrity_probe.joblib")
scores = pd.read_csv(require(d.tables / "stress_trajectory_scores.csv", "05_stress_benchmark.py"))
stress_lat = np.load(d.latents / "stress_latents.npz")["latents"]
train_lat = np.load(d.latents / "train_pairs.npz")["clean_latents"]

scores["knn_distance"] = E.knn_distance(probe, train_lat, stress_lat, k=10)
save_table(scores, d.tables / "stress_trajectory_scores_extended.csv")
scores = scores[scores.category != "progression"].reset_index(drop=True) if "category" in scores else scores
save_json(E.balanced_summary(scores) if "category" in scores else {}, d.metrics / "balanced_summary.json")
save_table(E.probe_benchmark_table(scores, probe.warning_threshold), d.tables / "probe_benchmark_with_knn.csv")
save_table(E.per_family_table(scores), d.tables / "per_family_metrics.csv")
save_table(E.error_anticipation(scores, probe.warning_threshold), d.tables / "error_anticipation.csv")
save_table(pd.concat([E.risk_coverage_curve(scores, "risk_score"), E.risk_coverage_curve(scores, "uncertainty_entropy")]),
           d.tables / "risk_coverage.csv")

# Subgroup audit on all 150 test maps: clean acquisition + one benign repeat each
model = keras.models.load_model(d.checkpoints / "clinical_final.keras")
te = idx[idx.split == "test"].reset_index(drop=True)
pairs = create_nominal_pairs(te, stats, model, cfg)
c0 = probe.component_risks(pairs["clean_latents"], pairs["clean_quality"])
c1 = probe.component_risks(pairs["repeat_latents"], pairs["repeat_quality"], previous_latents=pairs["clean_latents"])
meta = te.set_index("sample_id").loc[pairs["sample_ids"]].reset_index()
nominal = pd.concat([meta.assign(bis=probe.bis_from_components(c0), acquisition="clean"),
                     meta.assign(bis=probe.bis_from_components(c1), acquisition="repeat")], ignore_index=True)
audit = E.subgroup_false_alert_audit(nominal, probe.warning_threshold)
save_table(audit, d.tables / "subgroup_false_alert_audit.csv")
save_table(nominal[[c for c in ("sample_id", "acquisition", "bis", "age", "male", "race", "hispanic") if c in nominal]],
           d.tables / "nominal_test_acquisitions_bis.csv")
save_table(E.false_alert_disparity_test(nominal, probe.warning_threshold), d.tables / "subgroup_false_alert_tests.csv")
pred = pd.read_csv(d.metrics / "clinical_test_predictions.csv").merge(te[["sample_id", "age", "male", "race", "hispanic"]], on="sample_id", how="left")
save_table(E.subgroup_clinical_performance(pred, load_json(d.root / "calibration.json")["decision_threshold"]),
           d.tables / "subgroup_clinical_performance.csv")
print(E.per_family_table(scores).round(3).to_string())
print(E.error_anticipation(scores, probe.warning_threshold).round(3).to_string())
print(audit.round(3).to_string())
