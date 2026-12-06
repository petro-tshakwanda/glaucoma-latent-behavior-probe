#!/usr/bin/env python
"""Step 4 - freeze the clinical model, extract GAP latents, fit the probe on
nominal TRAINING data only and calibrate BIS alert thresholds on nominal
VALIDATION data only.

  python scripts/04_fit_probe.py --run-dir runs/main
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tensorflow import keras  # noqa: E402

from glaucoma_probe.cli import base_parser, require, setup  # noqa: E402
from glaucoma_probe.model import binary_entropy, sigmoid  # noqa: E402
from glaucoma_probe.probe import BehavioralIntegrityProbe, create_nominal_pairs  # noqa: E402
from glaucoma_probe.utils import load_json, save_json  # noqa: E402

a = base_parser(__doc__).parse_args()
cfg, d = setup(a)
idx = pd.read_csv(require(d.root / "index.csv", "02_prepare_index.py"))
stats = load_json(d.root / "intensity_stats.json")
cal = load_json(require(d.root / "calibration.json", "03_train_clinical.py"))
model = keras.models.load_model(d.checkpoints / "clinical_final.keras")
model.trainable = False  # the probe never changes the clinical model

tr, va = idx[idx.split == "train"], idx[idx.split == "val"]
train_pairs = create_nominal_pairs(tr, stats, model, cfg)
val_pairs = create_nominal_pairs(va, stats, model, cfg)
np.savez_compressed(d.latents / "train_pairs.npz", **train_pairs)
np.savez_compressed(d.latents / "val_pairs.npz", **val_pairs)

probe = BehavioralIntegrityProbe(cfg).fit(train_pairs["clean_latents"], train_pairs["repeat_latents"],
                                          train_pairs["clean_quality"], train_pairs["repeat_quality"])
c_clean = probe.component_risks(val_pairs["clean_latents"], val_pairs["clean_quality"])
c_rep = probe.component_risks(val_pairs["repeat_latents"], val_pairs["repeat_quality"],
                              previous_latents=val_pairs["clean_latents"], time_gap=np.ones(len(val_pairs["clean_latents"])))
val_bis = np.concatenate([probe.bis_from_components(c_clean), probe.bis_from_components(c_rep)])
T = cal["temperature"]
val_unc = np.concatenate([binary_entropy(sigmoid(val_pairs["clean_logits"] / T)), binary_entropy(sigmoid(val_pairs["repeat_logits"] / T))])
probe.calibrate_alerts(val_bis, val_unc)
np.save(d.probe / "validation_nominal_bis.npy", val_bis)
joblib.dump(probe, d.probe / "behavioral_integrity_probe.joblib")
summary = {"warning_threshold": probe.warning_threshold, "critical_threshold": probe.critical_threshold,
           "uncertainty_escalation_threshold": probe.uncertainty_escalation_threshold,
           "pca_components": int(probe.pca.n_components_), "pca_explained_variance": float(probe.pca.explained_variance_ratio_.sum())}
save_json(summary, d.probe / "probe_calibration.json")
print(summary)
