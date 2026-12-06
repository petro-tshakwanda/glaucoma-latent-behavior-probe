#!/usr/bin/env python
"""Step 5 - build pseudo-longitudinal trajectories from held-out TEST maps
(streamed source by source), score every visit, and compute the canonical
tables: benchmark, clustered-bootstrap CI, ablation, threshold transfer,
robustness and alert lead time. Progression trajectories (Study 2) are scored
here but analysed separately in step 8.

  python scripts/05_stress_benchmark.py --run-dir runs/main
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tensorflow import keras  # noqa: E402

from glaucoma_probe.cli import base_parser, require, setup  # noqa: E402
from glaucoma_probe.data import target_column  # noqa: E402
from glaucoma_probe import evaluate as E  # noqa: E402
from glaucoma_probe.perturb import generate_and_infer, score_from_arrays  # noqa: E402
from glaucoma_probe.utils import load_json, save_json, save_table  # noqa: E402

a = base_parser(__doc__).parse_args()
cfg, d = setup(a)
target = target_column(cfg.clinical_task)
idx = pd.read_csv(require(d.root / "index.csv", "02_prepare_index.py"))
stats = load_json(d.root / "intensity_stats.json")
cal = load_json(d.root / "calibration.json")
model = keras.models.load_model(d.checkpoints / "clinical_final.keras")
probe = joblib.load(require(d.probe / "behavioral_integrity_probe.joblib", "04_fit_probe.py"))
val_bis = np.load(d.probe / "validation_nominal_bis.npy")

meta, latents, logits, quality = generate_and_infer(idx[idx.split == "test"], stats, target, model, cfg,
                                                    seed_offset=100, max_sources=cfg.max_test_trajectories)
scores = score_from_arrays(meta, latents, logits, quality, probe, cal["temperature"], cal["decision_threshold"])
np.savez_compressed(d.latents / "stress_latents.npz", latents=latents)
save_table(scores, d.tables / "stress_trajectory_scores.csv")

main = scores[scores.category != "progression"].reset_index(drop=True)  # nominal + technical only
bench = E.probe_benchmark_table(main, probe.warning_threshold)
lo, hi = E.bootstrap_auc_by_cluster(main, "risk_score", "patient_id", cfg.bootstrap_iterations, cfg.seed)
save_table(bench, d.tables / "probe_benchmark_metrics.csv")
save_json({"bis_risk_auroc_ci95": [lo, hi], "n_followup": int((main.visit > 0).sum()),
           "n_perturbed": int(main.is_anomaly.sum()), "prevalence": float(main[main.visit > 0].is_anomaly.mean())},
          d.metrics / "probe_auroc_ci.json")
save_table(E.ablation_table(main, cfg), d.tables / "probe_ablation.csv")
save_table(E.threshold_sensitivity(main, val_bis), d.tables / "threshold_sensitivity.csv")
save_table(E.clinical_robustness_by_severity(main), d.tables / "clinical_robustness_by_severity.csv")
save_table(E.bis_before_error(main), d.tables / "bis_error_anticipation.csv")
print(bench.round(4).to_string())
print("BIS-risk AUROC 95% CI (source-patient bootstrap):", round(lo, 4), round(hi, 4))
