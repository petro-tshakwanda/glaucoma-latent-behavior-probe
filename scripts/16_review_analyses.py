#!/usr/bin/env python
"""Step 16 - additional analyses requested during internal review (manuscript Section 2.10).

CPU only. Re-uses the latents, scores, nominal pairs, probe and calibration that a
finished Study 1 or Study 2 run saved; nothing is retrained and no image is regenerated.
Results go to <run-dir>/review/.

  python scripts/16_review_analyses.py --run-dir runs/study1_reference
  python scripts/16_review_analyses.py --run-dir runs/study2/resnet50_seed2026
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from glaucoma_probe import review as R  # noqa: E402
from glaucoma_probe.cli import base_parser, require, setup  # noqa: E402
from glaucoma_probe.utils import load_json, save_json, save_table  # noqa: E402

p = base_parser(__doc__)
p.add_argument("--dims", default="8,16,32,48,64,128,256,none", help="PCA dimensions to test ('none' = no PCA)")
p.add_argument("--bootstrap", type=int, default=1000)
p.add_argument("--only", choices=["quality_rule"], default=None, help="run only this analysis (results of the others are kept)")
a = p.parse_args()
cfg, d = setup(a)
out = d.root / "review"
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
vp = d.metrics / "clinical_val_predictions.csv"
val_pred = pd.read_csv(vp) if vp.exists() else None

save_table(R.quality_rule(scores, probe, val, val_bis, target=cfg.warning_nominal_fpr, iters=a.bootstrap, seed=cfg.seed), out / "quality_rule.csv")
print(pd.read_csv(out / "quality_rule.csv").round(3).to_string(), flush=True)
if a.only == "quality_rule":
    print(f"Quality-rule analysis written to {out}"); raise SystemExit(0)

dims = tuple(None if x.strip().lower() == "none" else int(x) for x in a.dims.split(","))
pca_tab, kept = R.pca_dimension_sensitivity(cfg, probe, scores, stress_lat, train, val, dims)
save_table(pca_tab, out / "pca_dimension.csv")
print(pca_tab.round(3).to_string(), flush=True)

save_table(R.observability_by_family(scores, stress_lat, kept, probe), out / "observability_by_family.csv")
far, agree = R.false_alerts_with_ci(scores, probe, val_bis, a.bootstrap, cfg.seed)
save_table(far, out / "false_alerts_ci.csv")
print(far.round(3).to_string(), flush=True)
save_table(R.ablation_by_family(scores), out / "ablation_by_family.csv")
timing, per_traj = R.timing_categories(scores, probe.warning_threshold)
save_table(timing, out / "timing_categories.csv")
save_table(per_traj, out / "timing_per_trajectory.csv")
print(timing.round(3).to_string(), flush=True)
if val_pred is not None and "logit" in val_pred:
    save_table(R.entropy_calibrations(scores, val_pred, cal["temperature"]), out / "entropy_calibration.csv")
else:
    print("clinical_val_predictions.csv (with logits) not found: entropy recalibration skipped")
save_table(R.aggregation_comparison(scores, probe, val, val_bis), out / "aggregation.csv")
profile = R.operating_profile(scores, probe, val_bis, train)
profile.update({"backbone": getattr(cfg, "backbone", "resnet50"), "seed": cfg.seed,
                "train_stratum": getattr(cfg, "train_stratum", "all"), "policy_reproduction_agreement": agree,
                "max_abs_bis_diff_d48_vs_saved": float(pca_tab.loc[pca_tab.d.astype(str) == str(cfg.pca_components), "max_abs_bis_diff_vs_saved"].iloc[0])
                if "max_abs_bis_diff_vs_saved" in pca_tab else None,
                "runtime_s": round(time.time() - t0, 1)})
save_json(profile, out / "operating_profile.json")
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items()})
print(f"Review analyses written to {out}")
