#!/usr/bin/env python
"""Step 18 - analyses requested by the peer reviewers (CPU only, no retraining, no new images).

Re-uses the latents, scores, nominal pairs, probe and calibration saved by a finished Study 1 or
Study 2 run. Results go to <run-dir>/revision/.

  R1 paired comparison of the BIS with simpler detectors (patient-bootstrap CIs of the differences)
  R2 reliability of the alert calibration (composition and size of the calibration set)
  R3 early-warning evidence (trajectory accounting; risk of a next-visit error after an alert)
  R4 which component drove each alert

  python scripts/18_revision_analyses.py --run-dir runs/study1_reference
  python scripts/18_revision_analyses.py --run-dir runs/study2/resnet50_seed2026
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from glaucoma_probe import revision as V  # noqa: E402
from glaucoma_probe.cli import base_parser, require, setup  # noqa: E402
from glaucoma_probe.utils import load_json, save_json, save_table  # noqa: E402

p = base_parser(__doc__)
p.add_argument("--bootstrap", type=int, default=1000)
p.add_argument("--only", choices=["attribution"], default=None, help="recompute only the alert attribution (v1.3.1)")
a = p.parse_args()
cfg, d = setup(a)
out = d.root / "revision"
out.mkdir(exist_ok=True)
t0 = time.time()

ext = d.tables / "stress_trajectory_scores_extended.csv"
scores = pd.read_csv(ext if ext.exists() else require(d.tables / "stress_trajectory_scores.csv", "05_stress_benchmark.py"))
stress_lat = np.load(require(d.latents / "stress_latents.npz", "05_stress_benchmark.py"))["latents"]
if len(scores) != len(stress_lat):
    raise SystemExit(f"Row mismatch: {len(scores)} scores vs {len(stress_lat)} latents in {d.root}")
train = dict(np.load(require(d.latents / "train_pairs.npz", "04_fit_probe.py"), allow_pickle=True))
val = dict(np.load(require(d.latents / "val_pairs.npz", "04_fit_probe.py"), allow_pickle=True))
probe = joblib.load(d.probe / "behavioral_integrity_probe.joblib")
val_bis = np.load(d.probe / "validation_nominal_bis.npy")
cal = load_json(d.root / "calibration.json")

if a.only == "attribution":
    V.alert_attribution(scores, probe.warning_threshold).pipe(save_table, out / "alert_attribution.csv")
    print("alert attribution rewritten:", out / "alert_attribution.csv"); raise SystemExit(0)

print("R1 paired comparison ...", flush=True)
comps = V.comparator_scores(scores, stress_lat, probe, train, val, cal["temperature"])
check = float(np.max(np.abs((1 - comps["BIS (proposed)"][1]) * 100 - val_bis)))
cmp = V.paired_comparison(scores, comps, a.bootstrap, cfg.seed)
save_table(cmp, out / "paired_comparison.csv")
print(cmp[["score", "auroc", "sens_at_5fpr", "far_at_10", "sens_at_10", "sens_first_visit_at_10"]].round(3).to_string(), flush=True)

print("R2 calibration reliability ...", flush=True)
comp_tab, size_tab = V.calibration_reliability(scores, val_bis, a.bootstrap, cfg.seed)
save_table(comp_tab, out / "calibration_composition.csv")
save_table(size_tab, out / "calibration_size.csv")
print(comp_tab.round(3).to_string()); print(size_tab.round(3).to_string(), flush=True)

print("R3 early warning ...", flush=True)
counts, per_traj, risk = V.early_warning(scores, probe.warning_threshold, a.bootstrap, cfg.seed)
save_table(counts, out / "lead_trajectory_counts.csv")
save_table(per_traj[["family", "status", "baseline_error", "first_alert", "first_error", "lead"]], out / "lead_per_trajectory.csv")
save_table(risk, out / "next_visit_error_risk.csv")
print(counts.to_string()); print(risk.round(3).to_string(), flush=True)

print("R4 alert attribution ...", flush=True)
save_table(V.alert_attribution(scores, probe.warning_threshold), out / "alert_attribution.csv")

save_json({"backbone": getattr(cfg, "backbone", "resnet50"), "seed": cfg.seed, "train_stratum": getattr(cfg, "train_stratum", "all"),
           "max_abs_diff_recomputed_vs_saved_validation_bis": check, "runtime_s": round(time.time() - t0, 1)},
          out / "revision_cpu_info.json")
print(f"Revision analyses written to {out} in {time.time() - t0:.0f} s (validation BIS reproduced within {check:.3g})")
